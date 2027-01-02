// Strata. src/dsv41/ds4_drives.hpp - the model files' unbuffered reads spread over more than one drive (BM-S4a).
//
// The flagship's official-precision experts (DeepSeek-V4.1-Flash, ~269 GB of MXFP4 experts) do not fit a 192 GB box's RAM: on
// one V100 about 100 GB of them are read from the SSD as the tokens pick them, ~4.5 GB of expert reads a token, and the decode
// is bound by the drive (a Gen3 NVMe: ~3 GB/s).  A second drive holding a copy of the files (or of some of them) doubles what
// can be read: every unbuffered read of the RAM store and of the prompt path's stream (the IoQueue jobs that carry a DriveSet)
// goes to the drive with the fewest bytes in flight among those holding the file, ties to the one that has read the least.
// The bytes read are the same bytes (a copy is checked against the primary at open: same size, sampled blocks equal), so the
// answers do not change - only where they come from.
//
//   DS4_STORE_MIRROR=<path>[;<path>...]   each path a directory holding copies of the model's files under their own names
//                                         (a partial copy is fine: a file only the primary has is read there), or - for a
//                                         one-file model - the copy itself.  ',' separates too (Linux paths have no ';').
//   DS4_STORE_DRIVE_STATS=1               the per-drive counters without a mirror (one drive: the primary), for the log line
//
// Off (no DS4_STORE_MIRROR, no DS4_STORE_DRIVE_STATS): no DriveSet is made, and the IoQueue reads exactly as before.
// Windows: a copy is opened with open_unbuffered (FILE_FLAG_NO_BUFFERING | OVERLAPPED | RANDOM_ACCESS) - no view of it is
// mapped by this process, so its unbuffered reads avoid the slow path a mapped file's take (os::open_unbuffered's note);
// the primary keeps its open_direct handle.  The per-drive lines say how much each drive gave and at what rate, so the box run
// can tell whether the second drive paid.
#pragma once

#include "ds4_os.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace strata::ds4 {

class DriveSet {
public:
    static constexpr int kMax = 8;
    struct Drive {
        std::string root;                    // the primary's model dir, or the mirror path as given
        std::vector<os::fd_t> dfd;           // file -> unbuffered handle on this drive (kBadFd: no copy here)
        bool owned = false;                  // (the primary's handles are the Pack's)
        std::atomic<int64_t> inflight{0};    // bytes of reads under way now
        std::atomic<int64_t> bytes{0}, reads{0}, busy_us{0}, fails{0};
    };

    ~DriveSet() {
        for (int d = 0; d < n_; ++d)
            if (drv_[d].owned)
                for (os::fd_t f : drv_[d].dfd)
                    if (f != os::kBadFd) os::close_fd(f);
    }

    /// Drive 0 is the primary (its handles `dfds`, one a model file at `paths[i]`); `spec` (DS4_STORE_MIRROR) adds the copies.
    /// Returns the number of drives (1: no copy usable).  Messages go to stderr.
    int init(const std::vector<std::string>& paths, const std::vector<os::fd_t>& dfds, const std::string& spec) {
        n_ = 1;
        drv_[0].root = paths.empty() ? std::string() : fstr(fpath(paths[0]).parent_path());
        drv_[0].dfd = dfds;
        drv_[0].owned = false;
        t0_ = std::chrono::steady_clock::now();
        size_t at = 0;
        while (at <= spec.size() && n_ < kMax) {
            size_t e = spec.find_first_of(";,", at);
            if (e == std::string::npos) e = spec.size();
            std::string p = spec.substr(at, e - at);
            at = e + 1;
            while (!p.empty() && (p.back() == ' ' || p.back() == '"')) p.pop_back();
            while (!p.empty() && (p.front() == ' ' || p.front() == '"')) p.erase(p.begin());
            if (p.empty()) continue;
            add_copy(paths, p);
        }
        return n_;
    }
    int n() const { return n_; }

    /// The drive to read file f from (the fewest bytes in flight among the drives holding it; ties: the fewest bytes read), its
    /// in-flight count raised by len.  -1 (and nothing counted) when no drive has an unbuffered handle for f.
    int pick(int f, uint64_t len) {
        int best = -1;
        int64_t bi = 0, bb = 0;
        for (int d = 0; d < n_; ++d) {
            if (f < 0 || (size_t) f >= drv_[d].dfd.size() || drv_[d].dfd[(size_t) f] == os::kBadFd) continue;
            const int64_t inf = drv_[d].inflight.load(std::memory_order_relaxed), by = drv_[d].bytes.load(std::memory_order_relaxed);
            if (best < 0 || inf < bi || (inf == bi && by < bb)) {
                best = d;
                bi = inf;
                bb = by;
            }
        }
        if (best >= 0) drv_[best].inflight.fetch_add((int64_t) len, std::memory_order_relaxed);
        return best;
    }
    os::fd_t dfd(int d, int f) const { return drv_[d].dfd[(size_t) f]; }
    void done(int d, uint64_t len, int64_t us, bool ok) {
        Drive& v = drv_[d];
        v.inflight.fetch_sub((int64_t) len, std::memory_order_relaxed);
        if (ok) {
            v.bytes.fetch_add((int64_t) len, std::memory_order_relaxed);
            v.reads.fetch_add(1, std::memory_order_relaxed);
        } else {
            v.fails.fetch_add(1, std::memory_order_relaxed);
        }
        v.busy_us.fetch_add(us, std::memory_order_relaxed);
    }

    /// Counters at one moment (the log takes two and prints the difference)
    struct Snap {
        double t_s = 0;
        int n = 0;
        int64_t bytes[kMax] = {}, reads[kMax] = {}, busy_us[kMax] = {}, fails[kMax] = {};
    };
    Snap snap() const {
        Snap s;
        s.t_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
        s.n = n_;
        for (int d = 0; d < n_; ++d) {
            s.bytes[d] = drv_[d].bytes.load(std::memory_order_relaxed);
            s.reads[d] = drv_[d].reads.load(std::memory_order_relaxed);
            s.busy_us[d] = drv_[d].busy_us.load(std::memory_order_relaxed);
            s.fails[d] = drv_[d].fails.load(std::memory_order_relaxed);
        }
        return s;
    }
    /// "drives: d0 1234 MB/s (9.9 GB, 512 reads, 6.1 ms a read, 3.9 in flight) | d1 ..." between two snaps
    static std::string line(const Snap& a, const Snap& b) {
        const double dt = std::max(1e-6, b.t_s - a.t_s);
        std::string s = "drives:";
        char buf[192];
        for (int d = 0; d < b.n; ++d) {
            const double by = (double) (b.bytes[d] - a.bytes[d]), rd = (double) (b.reads[d] - a.reads[d]);
            const double us = (double) (b.busy_us[d] - a.busy_us[d]);
            std::snprintf(buf, sizeof buf, "%s d%d %.0f MB/s (%.2f GB, %.0f reads, %.2f ms a read, %.1f in flight%s)", d ? " |" : "", d,
                          by / 1e6 / dt, by / 1e9, rd, rd > 0 ? us / 1e3 / rd : 0.0, us / 1e6 / dt,
                          b.fails[d] > a.fails[d] ? ", FAILED reads" : "");
            s += buf;
        }
        return s;
    }
    const std::string& root(int d) const { return drv_[d].root; }

private:
    // UTF-8 paths both ways (C++20's u8string is std::u8string)
    static std::filesystem::path fpath(const std::string& s) { return std::filesystem::path(reinterpret_cast<const char8_t*>(s.c_str())); }
    static std::string fstr(const std::filesystem::path& p) {
        const std::u8string u = p.u8string();
        return std::string(reinterpret_cast<const char*>(u.c_str()), u.size());
    }
    // the copy at p (a directory of the model's files, or one file for a one-file model): each file whose copy checks out gets
    // an unbuffered handle on the new drive
    void add_copy(const std::vector<std::string>& paths, const std::string& p) {
        std::error_code ec;
        const bool is_dir = std::filesystem::is_directory(fpath(p), ec);
        Drive& v = drv_[n_];
        v.root = p;
        v.owned = true;
        v.dfd.assign(paths.size(), os::kBadFd);
        int got = 0;
        for (size_t i = 0; i < paths.size(); ++i) {
            std::string c;
            const std::string base = fstr(fpath(paths[i]).filename());
            if (is_dir) c = fstr(fpath(p) / fpath(base));
            else if (paths.size() == 1 || fstr(fpath(p).filename()) == base) c = p;
            if (c.empty() || !std::filesystem::is_regular_file(fpath(c), ec)) continue;
            std::string why;
            if (!same_file_bytes(paths[i], c, why)) {
                std::fprintf(stderr, "ds4: DS4_STORE_MIRROR: %s is not a copy of %s (%s): not used\n", c.c_str(), paths[i].c_str(), why.c_str());
                continue;
            }
            os::fd_t f = os::open_unbuffered(c);   // (Windows; elsewhere kBadFd: O_DIRECT below)
            if (f == os::kBadFd) f = os::open_direct(c);
            if (f == os::kBadFd) {
                std::fprintf(stderr, "ds4: DS4_STORE_MIRROR: %s cannot be opened for unbuffered reads: not used\n", c.c_str());
                continue;
            }
            v.dfd[i] = f;
            ++got;
        }
        if (got == 0) {
            std::fprintf(stderr, "ds4: DS4_STORE_MIRROR: no copy of the model's files at %s\n", p.c_str());
            v.dfd.clear();
            return;
        }
        std::fprintf(stderr, "ds4: DS4_STORE_MIRROR: drive d%d = %s (%d of %zu files)\n", n_, p.c_str(), got, paths.size());
        ++n_;
    }
    // the same size, and 5 sampled 4 KB blocks (the start, the end, three between) the same bytes: a wrong or stale copy is
    // caught at open (a copy that differs somewhere else would change answers - the owner copies the files whole)
    static bool same_file_bytes(const std::string& a, const std::string& b, std::string& why) {
        const os::fd_t fa = os::open_ro(a), fb = os::open_ro(b);
        bool ok = fa != os::kBadFd && fb != os::kBadFd;
        if (!ok) why = "cannot open";
        const uint64_t sa = ok ? os::file_size(fa) : 0, sb = ok ? os::file_size(fb) : 0;
        if (ok && sa != sb) {
            ok = false;
            why = "a different size";
        }
        std::vector<uint8_t> ba(4096), bb(4096);
        for (int k = 0; ok && k < 5; ++k) {
            const uint64_t span = sa > 4096 ? sa - 4096 : 0;
            const uint64_t off = k == 4 ? span : (span / 4) * (uint64_t) k;
            const uint64_t n = std::min<uint64_t>(4096, sa - std::min(sa, off));
            if (n == 0) break;
            if (!os::pread_full(fa, ba.data(), n, off) || !os::pread_full(fb, bb.data(), n, off)) {
                ok = false;
                why = "a read failed";
            } else if (std::memcmp(ba.data(), bb.data(), (size_t) n) != 0) {
                ok = false;
                why = "different bytes";
            }
        }
        if (fa != os::kBadFd) os::close_fd(fa);
        if (fb != os::kBadFd) os::close_fd(fb);
        return ok;
    }

    Drive drv_[kMax];
    int n_ = 0;
    std::chrono::steady_clock::time_point t0_{};
};

}  // namespace strata::ds4

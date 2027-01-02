// engine/tests/dsv41/ds4_drives_test.cpp - BM-S4a: the DriveSet (ds4_drives.hpp) and the IoQueue reads it spreads (ds4_pool.hpp).
// No GPU, no model: two small files and their copies in a temporary directory.
//   1. a copy is taken only when it is one (same size, sampled blocks equal): a short file and a file with other bytes are refused
//   2. pick() goes to the drive with the fewest bytes in flight, ties to the one that has read the least
//   3. the IoQueue's unbuffered reads through a DriveSet of two drives give the same bytes as the primary alone, and both drives
//      serve reads (the per-drive counters add up to what was read)
#include "ds4_drives.hpp"
#include "ds4_pool.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace strata::ds4;

static int g_fail = 0;
#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            std::fprintf(stderr, "FAIL [%s:%d] ", __FILE__, __LINE__);         \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)

static void write_file(const std::string& p, const std::vector<uint8_t>& b) {
    std::FILE* f = std::fopen(p.c_str(), "wb");
    if (f == nullptr) return;
    std::fwrite(b.data(), 1, b.size(), f);
    std::fclose(f);
}

int main() {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / ("ds4_drives_test_" + std::to_string((unsigned) std::random_device{}()));
    const fs::path prim = root / "model", mir = root / "mirror", bad = root / "bad";
    fs::create_directories(prim);
    fs::create_directories(mir);
    fs::create_directories(bad);
    std::mt19937 rng(7);
    const size_t n0 = 3u << 20, n1 = (5u << 20) + 12345;   // (the second file's size not a multiple of 4096: the last read is short)
    std::vector<uint8_t> a(n0), b(n1);
    for (auto& v : a) v = (uint8_t) rng();
    for (auto& v : b) v = (uint8_t) rng();
    const std::vector<std::string> paths = {(prim / "m-00001.gguf").string(), (prim / "m-00002.gguf").string()};
    write_file(paths[0], a);
    write_file(paths[1], b);
    write_file((mir / "m-00001.gguf").string(), a);
    write_file((mir / "m-00002.gguf").string(), b);
    std::vector<uint8_t> a2 = a;
    a2[a2.size() / 2] ^= 0x5a;   // a byte in the middle: the check's sampled blocks are the start, the end and 3 between
    a2[0] ^= 1;
    write_file((bad / "m-00001.gguf").string(), a2);
    write_file((bad / "m-00002.gguf").string(), std::vector<uint8_t>(b.begin(), b.end() - 1));

    std::vector<os::fd_t> dfds, pfds;
    for (const auto& p : paths) {
        dfds.push_back(os::open_direct(p));
        pfds.push_back(os::open_par(p));
    }
    const bool direct = dfds[0] != os::kBadFd && dfds[1] != os::kBadFd;
    if (!direct) std::printf("  (no unbuffered handle on this filesystem: the mirror checks only)\n");

    {   // 1. the copies' check
        DriveSet ds;
        const int n = ds.init(paths, dfds, bad.string());
        CHECK(n == 1, "a wrong copy was taken (%d drives)", n);
        DriveSet ds2;
        const int n2 = ds2.init(paths, dfds, mir.string() + ";" + bad.string());
        CHECK(n2 == (direct ? 2 : 1) || n2 == 2, "the good copy was not taken (%d drives)", n2);
        std::printf("  [PASS] copies checked: a wrong copy refused, a true one taken\n");
    }
    if (!direct) {
        for (auto f : dfds) if (f != os::kBadFd) os::close_fd(f);
        for (auto f : pfds) if (f != os::kBadFd) os::close_fd(f);
        fs::remove_all(root);
        std::printf(g_fail ? "FAILED\n" : "ds4_drives_test: ALL PASS\n");
        return g_fail ? 1 : 0;
    }
    DriveSet ds;
    CHECK(ds.init(paths, dfds, mir.string()) == 2, "two drives expected");
    {   // 2. the pick rule
        const int d0 = ds.pick(0, 1000);           // both idle, none read: d0
        const int d1 = ds.pick(0, 1000);           // d0 has 1000 in flight: d1
        CHECK(d0 == 0 && d1 == 1, "pick %d %d", d0, d1);
        ds.done(d0, 1000, 10, true);               // d0 idle again but has read 1000; d1 busy
        CHECK(ds.pick(1, 10) == 0, "the idle drive");
        ds.done(0, 10, 1, true);
        ds.done(d1, 1000, 10, true);               // both idle: d0 read 1010, d1 1000 -> d1
        CHECK(ds.pick(1, 5) == 1, "the tie goes to the drive that read less");
        ds.done(1, 5, 1, true);
        std::printf("  [PASS] the least busy drive, ties to the least read\n");
    }
    {   // 3. reads through the queue: the same bytes, both drives used
        const DriveSet::Snap s0 = ds.snap();
        IoQueue io(8);
        constexpr int kJobs = 96;
        std::vector<uint8_t> arena;
        std::vector<uint64_t> offs(kJobs), lens(kJobs);
        std::vector<int> files(kJobs);
        std::vector<size_t> at(kJobs);
        size_t total = 0;
        for (int i = 0; i < kJobs; ++i) {
            files[i] = i & 1;
            const uint64_t fsz = files[i] ? n1 : n0;
            lens[i] = 1 + rng() % (700u << 10);
            offs[i] = rng() % (fsz - lens[i]);
            if (i == kJobs - 1) offs[i] = fsz - lens[i];   // (the file's end)
            at[i] = total;
            total += (size_t) os::direct_span(offs[i], lens[i]) + 2 * os::kDirectAlign;
        }
        arena.resize(total + os::kDirectAlign);
        uint8_t* base = (uint8_t*) (((uintptr_t) arena.data() + os::kDirectAlign - 1) & ~(uintptr_t) (os::kDirectAlign - 1));
        std::atomic<int> left{kJobs};
        std::atomic<bool> badf{false};
        std::vector<IoQueue::Job> jobs(kJobs);
        for (int i = 0; i < kJobs; ++i) {
            IoQueue::Job& j = jobs[i];
            j.fd = pfds[(size_t) files[i]];
            j.dfd = dfds[(size_t) files[i]];
            j.off = offs[i];
            j.len = lens[i];
            j.dst = base + ((at[i] + os::kDirectAlign - 1) & ~(size_t) (os::kDirectAlign - 1));
            j.left = &left;
            j.bad = &badf;
            j.drives = &ds;
            j.file = files[i];
        }
        io.push(jobs.data(), kJobs);
        while (left.load() > 0) io.wait_any(2000);
        CHECK(!badf.load(), "a read failed");
        int wrong = 0;
        for (int i = 0; i < kJobs; ++i) {
            const uint8_t* src = (files[i] ? b.data() : a.data()) + offs[i];
            const uint8_t* got = jobs[i].dst + offs[i] % os::kDirectAlign;
            wrong += std::memcmp(src, got, (size_t) lens[i]) != 0;
        }
        CHECK(wrong == 0, "%d reads gave other bytes", wrong);
        const DriveSet::Snap s1 = ds.snap();
        const int64_t r0 = s1.reads[0] - s0.reads[0], r1 = s1.reads[1] - s0.reads[1];
        CHECK(r0 + r1 == kJobs, "reads counted %lld + %lld of %d", (long long) r0, (long long) r1, kJobs);
        CHECK(r0 > 0 && r1 > 0, "both drives should serve reads (%lld, %lld)", (long long) r0, (long long) r1);
        std::printf("  [PASS] %d reads through two drives: the same bytes (%lld on d0, %lld on d1); %s\n", kJobs, (long long) r0,
                    (long long) r1, DriveSet::line(s0, s1).c_str());
    }
    for (auto f : dfds) if (f != os::kBadFd) os::close_fd(f);
    for (auto f : pfds) if (f != os::kBadFd) os::close_fd(f);
    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf(g_fail ? "FAILED: %d\n" : "ds4_drives_test: ALL PASS\n", g_fail);
    return g_fail ? 1 : 0;
}

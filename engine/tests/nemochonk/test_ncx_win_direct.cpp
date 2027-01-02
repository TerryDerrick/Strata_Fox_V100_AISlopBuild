// test_ncx_win_direct.cpp - BM-S5e: Pack::pread_direct (NCX_WIN_DIRECT=1, unbuffered overlapped reads on Windows) must return exactly the
// bytes of the buffered Pack::pread_all for any offset / length / destination alignment, including spans that end at the end of the file and
// requests longer than one bounce buffer.  Needs no GPU and no model: it writes its own scratch file (pass a path, or it uses the temp folder).
//
//   ncx_win_direct_test [scratch file]          exit 0 = pass
//
// On POSIX pread_direct is a stub that returns false (Linux reads experts with O_DIRECT in pread_experts_batch); the test then only checks that.
#include "ncx_pack.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <stdlib.h>
static void set_env(const char* k, const char* v) { _putenv_s(k, v); }
#else
static void set_env(const char* k, const char* v) { setenv(k, v, 1); }
#endif

int main(int argc, char** argv) {
    set_env("NCX_WIN_DIRECT", "1");  // read once by a function-local static: must be set before the first pread_direct
    std::string path = argc > 1 ? argv[1] : std::string();
    if (path.empty()) {
        const char* t = std::getenv("TEMP");
        if (!t) t = std::getenv("TMPDIR");
        path = std::string(t ? t : ".") + "/ncx_win_direct_test.bin";
    }
    // 80 MiB + 12345 bytes: longer than one 64 MiB bounce span, and a size that is not a sector multiple
    const size_t N = (80ull << 20) + 12345;
    std::vector<uint8_t> ref(N);
    std::mt19937_64 rng(1234);
    for (size_t i = 0; i < N; i += 8) {
        const uint64_t v = rng();
        std::memcpy(&ref[i], &v, std::min<size_t>(8, N - i));
    }
    {
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f || std::fwrite(ref.data(), 1, N, f) != N) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); return 2; }
        std::fclose(f);
    }
    int fails = 0, direct_ok = 0, cases = 0;
    {
        ncx::Pack p;   // pread_direct / pread_all only need the path (the buffered lease opens it by name)
        p.path = path;
        std::vector<uint8_t> a(N + 8192), b(N + 8192);
        struct Case { uint64_t off, len; int dst_mis; };
        std::vector<Case> cs = {
            {0, 4096, 0}, {0, 4096, 1}, {1, 1, 0}, {4095, 2, 3}, {4096, 8192, 0}, {12345, 3 << 20, 7},
            {N - 1, 1, 0}, {N - 5000, 5000, 0}, {N - 70000, 70000, 5}, {0, N, 0}, {777, N - 777, 0}, {1 << 20, 70u << 20, 4096},
        };
        for (int i = 0; i < 200; ++i) {
            const uint64_t off = rng() % N;
            const uint64_t len = 1 + rng() % std::min<uint64_t>(N - off, (i & 7) ? (4u << 20) : (70u << 20));
            cs.push_back({off, len, (int)(rng() % 4096)});
        }
        for (const Case& c : cs) {
            ++cases;
            uint8_t* da = a.data() + c.dst_mis;
            std::memset(da, 0xA5, c.len);
            const bool okd = p.pread_direct(da, c.off, c.len);
#if defined(_WIN32)
            if (!okd) { std::fprintf(stderr, "FAIL: pread_direct refused off=%llu len=%llu\n", (unsigned long long)c.off, (unsigned long long)c.len); ++fails; continue; }
            ++direct_ok;
            if (std::memcmp(da, ref.data() + c.off, c.len) != 0) {
                std::fprintf(stderr, "FAIL: direct bytes differ off=%llu len=%llu mis=%d\n", (unsigned long long)c.off, (unsigned long long)c.len, c.dst_mis);
                ++fails;
            }
            uint8_t* db = b.data() + c.dst_mis;
            if (!p.pread_all(db, c.off, c.len) || std::memcmp(da, db, c.len) != 0) {
                std::fprintf(stderr, "FAIL: direct != buffered off=%llu len=%llu\n", (unsigned long long)c.off, (unsigned long long)c.len);
                ++fails;
            }
#else
            if (okd) { std::fprintf(stderr, "FAIL: the POSIX stub must return false\n"); ++fails; }
#endif
        }
    }
    std::remove(path.c_str());
    std::printf("ncx_win_direct_test: %d cases, %d unbuffered, %d failures -> %s\n", cases, direct_ok, fails, fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}

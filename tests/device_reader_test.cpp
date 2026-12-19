/*
 * Host-side check of the device BitReader (src/cuda/vmx_device.cuh) against a
 * reference bit writer, over every codeword length VMX1 can produce and at
 * every byte alignment a plane stream can land on.
 *
 * Built and run by tools/check_device_reader.sh, which compiles this file with
 * tests/cuda_stub in place of the CUDA runtime, so the device code under test
 * is the same text the GPU gets. vmx_gpu_tests only ever sees streams the
 * encoder happened to produce; this sees the awkward ones on purpose.
 */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include "vmx_device.cuh"

using namespace vmx::cuda;

static int bits_for_h(int32_t v) { if (v <= 0) return 1; int n = 0; while (v) { v >>= 1; n++; } return n; }
static int32_t to_sm1_h(int32_t i) { return (i < 0) ? ((-i) << 1) : ((i << 1) + 1); }

struct RefWriter {
    std::vector<uint8_t> b;
    int used = 0;                       // bits used in the last byte
    void put(uint64_t code, int len) {
        for (int i = len - 1; i >= 0; --i) {
            int bit = (int)((code >> i) & 1);
            if (used == 0) b.push_back(0);
            b.back() |= (uint8_t)(bit << (7 - used));
            used = (used + 1) & 7;
        }
    }
    void zero_run(uint32_t n) { int bc = bits_for_h((int32_t)n); put(((uint64_t)1 << (2*bc-1)) | n, 2*bc); }
    void value(int32_t v)     { put((uint64_t)v, 2 * bits_for_h(v) - 1); }
    void dc_delta(int32_t d)  { if (!d) { put(3, 2); return; } int32_t c = to_sm1_h(d); put((uint64_t)c, 2*bits_for_h(c)-1); }
    void pad() { used = 0; }            // next plane starts on a byte
};

struct Sym { int run; int32_t coef; };  // run > 0 -> zero run, else coefficient

static int failures = 0;
static void fail(const char* what, long i, long got, long want)
{
    if (++failures < 20) printf("  FAIL %s at %ld: got %ld want %ld\n", what, i, got, want);
}

// Decodes `planes` planes of AC symbols and DC deltas from one stream, at every
// byte misalignment, and compares.
static void check(const std::vector<std::vector<Sym>>& acPlanes,
                  const std::vector<std::vector<int32_t>>& dcPlanes,
                  const char* name)
{
    RefWriter wa, wd;
    for (auto& pl : acPlanes) {
        for (auto& s : pl) { if (s.run) wa.zero_run((uint32_t)s.run); else wa.value(to_sm1_h(s.coef)); }
        wa.pad();
    }
    for (auto& pl : dcPlanes) {
        for (int32_t d : pl) wd.dc_delta(d);
        wd.pad();
    }

    for (int off = 0; off < 4; ++off) {
        // Place the stream at byte offset `off` of a word-aligned buffer and
        // leave nothing readable past it, so an overread would show up.
        for (int which = 0; which < 2; ++which) {
            const std::vector<uint8_t>& src = which ? wd.b : wa.b;
            std::vector<uint8_t> buf(off + src.size() + 16, 0xa5);
            for (size_t i = 0; i < src.size(); ++i) buf[off + i] = src[i];
            BitReader r;
            r.reset(buf.data() + off, src.size());
            long idx = 0;
            if (!which) {
                for (auto& pl : acPlanes) {
                    for (auto& s : pl) {
                        int zeros = -1; int32_t coef = 0;
                        int isCoef = r.get_ac_symbol(&zeros, &coef);
                        if (s.run) {
                            if (isCoef || zeros != s.run) fail(name, idx, isCoef ? -1 : zeros, s.run);
                        } else {
                            if (!isCoef || coef != s.coef) fail(name, idx, isCoef ? coef : -1, s.coef);
                        }
                        ++idx;
                    }
                    r.align_plane();
                }
            } else {
                for (auto& pl : dcPlanes) {
                    for (int32_t d : pl) {
                        int32_t got = r.get_dc_delta();
                        if (got != d) fail(name, idx, got, d);
                        ++idx;
                    }
                    r.align_plane();
                }
            }
            if (r.bad) { printf("  FAIL %s: reader flagged a bad prefix (off %d, %s)\n",
                                name, off, which ? "dc" : "ac"); ++failures; }
        }
    }
}

int main()
{
    std::mt19937 rng(12345);

    // 1. Every codeword length the format can produce, run and value alike.
    {
        std::vector<Sym> ac;
        for (int32_t c = 1; c <= 32767; c = c * 2 + 1) { ac.push_back({0, c}); ac.push_back({0, -c}); }
        ac.push_back({0, -32768});
        ac.push_back({0, 32767});
        for (uint32_t n = 1; n <= 61440u; n = n * 2 + 1) ac.push_back({(int)n, 0});
        ac.push_back({61440, 0});
        std::vector<int32_t> dc;
        for (int32_t d = 0; d <= 65535; d = d * 2 + 1) { dc.push_back(d); dc.push_back(-d); }
        dc.push_back(65535); dc.push_back(-65535);
        check({ac}, {dc}, "extremes");
    }

    // 2. Four planes of random symbols, the shape a real slice has.
    {
        std::vector<std::vector<Sym>> ac(4);
        std::vector<std::vector<int32_t>> dc(4);
        for (int p = 0; p < 4; ++p) {
            int n = 2000 + (int)(rng() % 500);
            for (int i = 0; i < n; ++i) {
                if (rng() % 3 == 0) ac[p].push_back({1 + (int)(rng() % 400), 0});
                else {
                    int32_t c = (int32_t)(rng() % 200) - 100;
                    if (!c) c = 7;
                    ac[p].push_back({0, c});
                }
            }
            int m = 400 + (int)(rng() % 100);
            for (int i = 0; i < m; ++i) dc[p].push_back((int32_t)(rng() % 600) - 300);
        }
        check(ac, dc, "random 4 planes");
    }

    // 3. Short planes, to hit the end of the buffer at every alignment.
    for (int n = 1; n <= 9; ++n) {
        std::vector<Sym> ac;
        std::vector<int32_t> dc;
        for (int i = 0; i < n; ++i) { ac.push_back({0, (int32_t)(i + 1)}); dc.push_back(i & 1 ? -1 : 0); }
        char nm[32]; snprintf(nm, sizeof nm, "short %d", n);
        check({ac}, {dc}, nm);
    }

    // 4. Many one-symbol planes: align_plane on every boundary phase.
    {
        std::vector<std::vector<Sym>> ac;
        std::vector<std::vector<int32_t>> dc;
        for (int p = 0; p < 24; ++p) { ac.push_back({{0, (int32_t)(p + 1)}}); dc.push_back({(int32_t)p}); }
        check(ac, dc, "plane alignment");
    }

    printf(failures ? "reader: %d FAILURES\n" : "reader: OK\n", failures);
    return failures ? 1 : 0;
}

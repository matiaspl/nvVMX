#include "nvvmx.h"
#include "vmx_internal.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static int failures = 0;
#define CHECK(c, msg) do { if (!(c)) { printf("FAIL %s (%s:%d)\n", msg, __FILE__, __LINE__); failures++; } } while (0)

using namespace vmx;

static void test_bitwriter_matches_manual()
{
    uint8_t buf[64];
    BitWriter w;
    w.reset(buf, sizeof(buf));
    w.put_zero_run(1);      // '11'
    w.put_zero_run(2);      // '1010'
    w.put_value(2);         // '010'
    w.put_dc_delta(0);      // '11'
    w.put_dc_delta(5);      // sm1(5) = 11 (4 bits) -> 7 bits
    w.finish();

    BitReader r;
    r.reset(buf, w.bytes());
    BitReader::AcSym s1 = r.get_ac_symbol();
    CHECK(s1.zeros == 1 && !s1.is_value, "run of 1");
    BitReader::AcSym s2 = r.get_ac_symbol();
    CHECK(s2.zeros == 2 && !s2.is_value, "run of 2");
    BitReader::AcSym s3 = r.get_ac_symbol();
    CHECK(s3.is_value && s3.coef == -1, "value -1");
    CHECK(r.get_dc_delta() == 0, "dc delta 0");
    CHECK(r.get_dc_delta() == 5, "dc delta 5");
}

static void test_roundtrip_quality()
{
    const int w = 1920, h = 1080;
    VMXCUDA* enc = vmx_cuda_create(w, h, VMXCUDA_PROFILE_HQ, VMXCUDA_COLORSPACE_BT709);
    VMXCUDA* dec = vmx_cuda_create(w, h, VMXCUDA_PROFILE_HQ, VMXCUDA_COLORSPACE_BT709);
    CHECK(enc && dec, "create");
    vmx_cuda_set_quality(enc, 90);

    // Smooth, natural-ish content: a high quality setting must reproduce it
    // closely. (Pure noise is deliberately not used for the quality check;
    // intra-only codecs cannot compress it and the PSNR says nothing.)
    std::vector<uint8_t> img((size_t)w * 4 * h);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            uint8_t* p = &img[((size_t)y * w + x) * 4];
            p[0] = (uint8_t)(96 + 80 * sin(x * 0.011) * cos(y * 0.013));
            p[1] = (uint8_t)(120 + 60 * sin((x + y) * 0.007));
            p[2] = (uint8_t)(128 + 90 * cos(x * 0.005 + y * 0.009));
            p[3] = 255;
        }

    CHECK(vmx_cuda_encode_bgra(enc, img.data(), w * 4, 0) == VMXCUDA_OK, "encode");
    std::vector<uint8_t> bs((size_t)w * h * 4 + 65536);
    int n = vmx_cuda_save(enc, bs.data(), (int)bs.size());
    CHECK(n > 0, "save");
    bs.resize((size_t)n);
    CHECK(vmx_cuda_load(dec, bs.data(), n) == VMXCUDA_OK, "load");

    std::vector<uint8_t> out((size_t)w * 4 * h);
    CHECK(vmx_cuda_decode_bgra(dec, out.data(), w * 4) == VMXCUDA_OK, "decode");

    long alphaDiff = 0, maxDiff = 0;
    double se = 0;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int c = 0; c < 4; c++) {
                int d = out[((size_t)y * w + x) * 4 + c] - img[((size_t)y * w + x) * 4 + c];
                if (c == 3 && d) alphaDiff++;
                if (d < 0) d = -d;
                if (d > maxDiff) maxDiff = d;
                se += (double)d * d;
            }
    double mse = se / ((double)w * h * 4);
    printf("roundtrip bytes=%d quality=%d alpha_diff=%ld max_diff=%ld psnr=%.2f\n",
           n, vmx_cuda_get_quality(enc), alphaDiff, maxDiff,
           10 * __builtin_log10(255.0 * 255.0 / mse));
    CHECK(alphaDiff == 0, "alpha channel preserved");
    CHECK(mse < 10.0, "quality: psnr above 38 dB for smooth content at q90");
    vmx_cuda_destroy(enc);
    vmx_cuda_destroy(dec);
}

static void test_all_sizes()
{
    const int sizes[][2] = { {16, 16}, {320, 240}, {720, 480}, {1280, 720}, {1920, 1080}, {3840, 2160} };
    for (auto& s : sizes) {
        int w = s[0], h = s[1];
        VMXCUDA* e = vmx_cuda_create(w, h, VMXCUDA_PROFILE_HQ, VMXCUDA_COLORSPACE_BT709);
        VMXCUDA* d = vmx_cuda_create(w, h, VMXCUDA_PROFILE_HQ, VMXCUDA_COLORSPACE_BT709);
        std::vector<uint8_t> img((size_t)w * 4 * h);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                uint8_t* p = &img[((size_t)y * w + x) * 4];
                p[0] = (uint8_t)(x + y); p[1] = (uint8_t)x; p[2] = (uint8_t)y; p[3] = 255;
            }
        int e1 = vmx_cuda_encode_bgra(e, img.data(), w * 4, 0);
        std::vector<uint8_t> bs((size_t)w * h * 4 + 65536);
        int n = e1 == VMXCUDA_OK ? vmx_cuda_save(e, bs.data(), (int)bs.size()) : 0;
        int e2 = (n > 0) ? vmx_cuda_load(d, bs.data(), n) : -1;
        std::vector<uint8_t> out((size_t)w * 4 * h);
        int e3 = e2 == VMXCUDA_OK ? vmx_cuda_decode_bgra(d, out.data(), w * 4) : -1;
        printf("size %dx%d: enc=%d save=%d load=%d dec=%d\n", w, h, e1, n, e2, e3);
        CHECK(e1 == VMXCUDA_OK && n > 0 && e2 == VMXCUDA_OK && e3 == VMXCUDA_OK, "size roundtrip");
        vmx_cuda_destroy(e);
        vmx_cuda_destroy(d);
    }
}

static void test_preview()
{
    const int w = 1920, h = 1080;
    VMXCUDA* e = vmx_cuda_create(w, h, VMXCUDA_PROFILE_HQ, VMXCUDA_COLORSPACE_BT709);
    VMXCUDA* d = vmx_cuda_create(w, h, VMXCUDA_PROFILE_HQ, VMXCUDA_COLORSPACE_BT709);
    std::vector<uint8_t> img((size_t)w * 4 * h);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            uint8_t* p = &img[((size_t)y * w + x) * 4];
            p[0] = p[1] = p[2] = (uint8_t)(x / 8);
            p[3] = 255;
        }
    CHECK(vmx_cuda_encode_bgra(e, img.data(), w * 4, 0) == VMXCUDA_OK, "preview encode");
    std::vector<uint8_t> bs((size_t)w * h * 4);
    int n = vmx_cuda_save(e, bs.data(), (int)bs.size());
    int plen = vmx_cuda_preview_length(e);
    CHECK(plen > 0 && plen < n, "preview shorter than frame");
    bs.resize((size_t)plen);
    CHECK(vmx_cuda_load(d, bs.data(), plen) == VMXCUDA_OK, "preview load");
    std::vector<uint8_t> pv(240 * 4 * 135);
    CHECK(vmx_cuda_decode_preview_bgra(d, pv.data(), 240 * 4) == VMXCUDA_OK, "preview decode");
    int v = -1;
    for (int x = 0; x < 240 && v < 0; x++) if (pv[x * 4] != 0) v = pv[x * 4];
    printf("preview_len=%d luma0=%d\n", plen, pv[0]);
    vmx_cuda_destroy(e);
    vmx_cuda_destroy(d);
}

int main()
{
    VMXCUDA* codec = vmx_cuda_create(64, 64, VMXCUDA_PROFILE_DEFAULT, VMXCUDA_COLORSPACE_BT709);
    CHECK(codec, "create for backend selection");
    if (codec) {
        const int automatic = vmx_cuda_get_backend(codec);
        CHECK(automatic == (vmx_cuda_device_count() ? VMXCUDA_BACKEND_CUDA : VMXCUDA_BACKEND_CPU),
              "automatic backend selection");
        CHECK(vmx_cuda_set_backend(codec, VMXCUDA_BACKEND_CPU) == VMXCUDA_OK, "select CPU");
        CHECK(vmx_cuda_set_backend(codec, 3) == VMXCUDA_ERR_INVALID_PARAMETERS, "reject retired backend ID");
        CHECK(vmx_cuda_get_backend(codec) == VMXCUDA_BACKEND_CPU, "preserve selection on error");
        CHECK(vmx_cuda_set_backend(codec, VMXCUDA_BACKEND_AUTO) == VMXCUDA_OK &&
              vmx_cuda_get_backend(codec) == automatic, "restore automatic selection");
        vmx_cuda_destroy(codec);
    }
    test_bitwriter_matches_manual();
    test_roundtrip_quality();
    test_all_sizes();
    test_preview();
    printf(failures ? "FAILED %d\n" : "ALL PASS\n", failures);
    return failures ? 1 : 0;
}

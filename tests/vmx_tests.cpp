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

// vmx_cuda_encode_from_planes / vmx_cuda_decode_to_planes move the caller's
// widening and narrowing pass onto the backend; they must not change its
// result. Both are compared against the loops they replace, with strides
// wider than the image so the padding is exercised too.
static void test_native_planes(int bytesPerSample, int planes)
{
    char label[64];
    const int w = 128, h = 64, cw = w / 2;
    const int maxv = (bytesPerSample == 1) ? 255 : 1023;
    const int clampTo = (bytesPerSample == 1) ? 0 : 1023;
    const int highDepth = (bytesPerSample == 2);
    const int stride[4] = { (w + 7) * bytesPerSample, (cw + 3) * bytesPerSample,
                            (cw + 3) * bytesPerSample, (w + 5) * bytesPerSample };

    std::vector<uint8_t> src[4], refOut[4], newOut[4];
    for (int p = 0; p < 4; p++) {
        src[p].assign((size_t)stride[p] * h, 0);
        refOut[p].assign((size_t)stride[p] * h, 0xa5);
        newOut[p].assign((size_t)stride[p] * h, 0x5a);
        const int pw = (p == 1 || p == 2) ? cw : w;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < pw; x++) {
                const int v = (x * 7 + y * 13 + p * 29) % (maxv + 1);
                uint8_t* row = src[p].data() + (size_t)y * stride[p];
                if (bytesPerSample == 1) row[x] = (uint8_t)v;
                else ((uint16_t*)row)[x] = (uint16_t)v;
            }
    }
    const uint8_t* in[4] = { src[0].data(), src[1].data(), src[2].data(),
                             planes == 4 ? src[3].data() : nullptr };

    // Reference encode: fill the host planes by hand, as the FFmpeg wrapper did.
    VMXCUDA* a = vmx_cuda_create_ex(w, h, VMXCUDA_PROFILE_HQ, VMXCUDA_COLORSPACE_BT709, planes);
    VMXCUDA* b = vmx_cuda_create_ex(w, h, VMXCUDA_PROFILE_HQ, VMXCUDA_COLORSPACE_BT709, planes);
    snprintf(label, sizeof label, "native planes %d-bit x%d: create",
             bytesPerSample * 8, planes);
    CHECK(a && b, label);
    if (!a || !b) { vmx_cuda_destroy(a); vmx_cuda_destroy(b); return; }

    for (int p = 0; p < planes; p++) {
        uint16_t* dst = vmx_cuda_plane_ptr(a, p);
        const int dstStride = vmx_cuda_plane_stride(a, p);
        const int pw = (p == 1 || p == 2) ? cw : w;
        for (int y = 0; y < h; y++) {
            const uint8_t* row = in[p] + (size_t)y * stride[p];
            uint16_t* d = dst + (size_t)y * dstStride;
            for (int x = 0; x < pw; x++)
                d[x] = (bytesPerSample == 1) ? row[x] : ((const uint16_t*)row)[x];
        }
    }
    snprintf(label, sizeof label, "native planes %d-bit x%d: reference encode",
             bytesPerSample * 8, planes);
    CHECK(vmx_cuda_encode_planar(a, 0) == VMXCUDA_OK, label);
    snprintf(label, sizeof label, "native planes %d-bit x%d: encode", bytesPerSample * 8, planes);
    CHECK(vmx_cuda_encode_from_planes(b, bytesPerSample, in, stride, 0) == VMXCUDA_OK, label);

    std::vector<uint8_t> pktA((size_t)w * h * 4), pktB((size_t)w * h * 4);
    const int na = vmx_cuda_save(a, pktA.data(), (int)pktA.size());
    const int nb = vmx_cuda_save(b, pktB.data(), (int)pktB.size());
    snprintf(label, sizeof label, "native planes %d-bit x%d: same packet",
             bytesPerSample * 8, planes);
    CHECK(na > 0 && na == nb && memcmp(pktA.data(), pktB.data(), (size_t)na) == 0, label);
    vmx_cuda_destroy(a);
    vmx_cuda_destroy(b);
    if (na <= 0 || na != nb) return;

    // Reference decode: download the planes and convert by hand.
    VMXCUDA* c = vmx_cuda_create_ex(w, h, VMXCUDA_PROFILE_HQ, VMXCUDA_COLORSPACE_BT709, planes);
    VMXCUDA* d = vmx_cuda_create_ex(w, h, VMXCUDA_PROFILE_HQ, VMXCUDA_COLORSPACE_BT709, planes);
    snprintf(label, sizeof label, "native planes %d-bit x%d: create decoders",
             bytesPerSample * 8, planes);
    CHECK(c && d, label);
    if (!c || !d) { vmx_cuda_destroy(c); vmx_cuda_destroy(d); return; }
    vmx_cuda_set_high_depth(c, highDepth);
    vmx_cuda_set_high_depth(d, highDepth);

    snprintf(label, sizeof label, "native planes %d-bit x%d: load", bytesPerSample * 8, planes);
    CHECK(vmx_cuda_load(c, pktA.data(), na) == VMXCUDA_OK &&
          vmx_cuda_load(d, pktA.data(), na) == VMXCUDA_OK, label);
    snprintf(label, sizeof label, "native planes %d-bit x%d: reference download",
             bytesPerSample * 8, planes);
    CHECK(vmx_cuda_download_planes(c) == VMXCUDA_OK, label);
    for (int p = 0; p < planes; p++) {
        const uint16_t* srcPlane = vmx_cuda_plane_ptr(c, p);
        const int srcStride = vmx_cuda_plane_stride(c, p);
        const int pw = (p == 1 || p == 2) ? cw : w;
        for (int y = 0; y < h; y++) {
            const uint16_t* s = srcPlane + (size_t)y * srcStride;
            uint8_t* row = refOut[p].data() + (size_t)y * stride[p];
            for (int x = 0; x < pw; x++) {
                int v = s[x];
                if (clampTo > 0 && v > clampTo) v = clampTo;
                if (bytesPerSample == 1) row[x] = (uint8_t)v;
                else ((uint16_t*)row)[x] = (uint16_t)v;
            }
        }
    }

    uint8_t* out[4] = { newOut[0].data(), newOut[1].data(), newOut[2].data(),
                        planes == 4 ? newOut[3].data() : nullptr };
    snprintf(label, sizeof label, "native planes %d-bit x%d: decode to planes",
             bytesPerSample * 8, planes);
    CHECK(vmx_cuda_decode_to_planes(d, bytesPerSample, out, stride, clampTo) == VMXCUDA_OK,
          label);

    int diff = 0;
    for (int p = 0; p < planes; p++) {
        const int pw = (p == 1 || p == 2) ? cw : w;
        for (int y = 0; y < h && !diff; y++) {
            const uint8_t* r = refOut[p].data() + (size_t)y * stride[p];
            const uint8_t* n = newOut[p].data() + (size_t)y * stride[p];
            if (memcmp(r, n, (size_t)pw * bytesPerSample) != 0) diff = 1;
        }
    }
    snprintf(label, sizeof label, "native planes %d-bit x%d: same samples",
             bytesPerSample * 8, planes);
    CHECK(!diff, label);
    vmx_cuda_destroy(c);
    vmx_cuda_destroy(d);
}

static void test_native_planes_rejects_bad_input()
{
    const int w = 64, h = 32;
    VMXCUDA* i = vmx_cuda_create_ex(w, h, VMXCUDA_PROFILE_HQ, VMXCUDA_COLORSPACE_BT709, 3);
    CHECK(i, "native planes: create for validation");
    if (!i) return;
    std::vector<uint8_t> buf((size_t)w * h, 0);
    const uint8_t* ok[4] = { buf.data(), buf.data(), buf.data(), nullptr };
    const int okStride[4] = { w, w / 2, w / 2, 0 };
    const uint8_t* missing[4] = { buf.data(), nullptr, buf.data(), nullptr };
    const int narrow[4] = { w / 2, w / 2, w / 2, 0 };
    CHECK(vmx_cuda_encode_from_planes(i, 3, ok, okStride, 0) == VMXCUDA_ERR_INVALID_PARAMETERS,
          "native planes: reject sample width");
    CHECK(vmx_cuda_encode_from_planes(i, 1, missing, okStride, 0) == VMXCUDA_ERR_INVALID_PARAMETERS,
          "native planes: reject missing plane");
    CHECK(vmx_cuda_encode_from_planes(i, 1, ok, narrow, 0) == VMXCUDA_ERR_INVALID_PARAMETERS,
          "native planes: reject short stride");
    CHECK(vmx_cuda_encode_from_planes(i, 1, nullptr, okStride, 0) == VMXCUDA_ERR_INVALID_PARAMETERS,
          "native planes: reject null table");
    vmx_cuda_destroy(i);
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
    test_native_planes(1, 3);
    test_native_planes(1, 4);
    test_native_planes(2, 3);
    test_native_planes_rejects_bad_input();
    printf(failures ? "FAILED %d\n" : "ALL PASS\n", failures);
    return failures ? 1 : 0;
}

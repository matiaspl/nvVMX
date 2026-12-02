/*
 * vmx_parity -- cross-check this implementation against the reference libvmx.
 *
 * Three checks per configuration:
 *   1. decode parity   : libvmx encodes, both decode, compare pixels
 *   2. encode validity : we encode, libvmx decodes, compare against source
 *   3. rate match      : frame sizes should be in the same ballpark
 *
 * Build with -DVMXCUDA_LIBVMX=<dir with libvmx.dylib and vmxcodec.h>.
 */
#include "nvvmx.h"
#include "vmxcodec.h"   // libvmx public header

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_argc = 0;
char** g_argv = nullptr;

const char* arg(const char* k, const char* d = nullptr)
{
    for (int i = 1; i + 1 < g_argc; i++) if (!strcmp(g_argv[i], k)) return g_argv[i + 1];
    return d;
}

void fill(std::vector<uint8_t>& img, int w, int h, int kind, int frame)
{
    img.resize((size_t)w * 4 * h);
    for (int y = 0; y < h; y++) {
        uint8_t* row = &img[(size_t)y * w * 4];
        for (int x = 0; x < w; x++) {
            int v;
            switch (kind) {
            case 0: v = (x * 255) / (w - 1); break;
            case 1: v = ((x / 16 + y / 16) & 1) ? 235 : 16; break;
            case 3: v = (x * 7 + y * 13 + frame * 5) & 0xFF; break;
            default: v = (int)(128 + 100 * sin((x + frame * 3) * 0.05) * cos(y * 0.07)); break;
            }
            row[x * 4 + 0] = (uint8_t)v;
            row[x * 4 + 1] = (uint8_t)(v / 2);
            row[x * 4 + 2] = (uint8_t)(255 - v);
            row[x * 4 + 3] = (uint8_t)((x + y + frame) & 0xFF);
        }
    }
}

struct Stats { double psnr; int maxDiff; long sampleDiff; };

Stats compare(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int w, int h, int ch)
{
    Stats s{99.0, 0, 0};
    double se = 0;
    size_t n = 0;
    for (int y = 0; y < h; y++) {
        const uint8_t* ra = &a[(size_t)y * w * 4];
        const uint8_t* rb = &b[(size_t)y * w * 4];
        for (int x = 0; x < w * ch; x++) {
            int d = (int)ra[x] - (int)rb[x];
            if (d) s.sampleDiff++;
            if (d < 0) d = -d;
            if (d > s.maxDiff) s.maxDiff = d;
            se += (double)d * d;
            n++;
        }
    }
    double mse = se / (double)n;
    s.psnr = mse == 0 ? 99.0 : 10.0 * log10(255.0 * 255.0 / mse);
    return s;
}

} // namespace

int main(int argc, char** argv)
{
    g_argc = argc; g_argv = argv;
    const int w = atoi(arg("--width", "1920"));
    const int h = atoi(arg("--height", "1080"));
    const int q = atoi(arg("--quality", "80"));
    const int profile = atoi(arg("--profile", "0"));
    const int kind = atoi(arg("--pattern", "2"));
    const int frames = atoi(arg("--frames", "1"));
    const int mode = atoi(arg("--mode", "0")); // 0 bgra, 1 uyvy
    const char* backendName = arg("--backend", "cpu");
    int           backend = VMXCUDA_BACKEND_CPU;
    if (!strcmp(backendName, "cuda")) backend = VMXCUDA_BACKEND_CUDA;
    else if (strcmp(backendName, "cpu")) { fprintf(stderr, "unknown backend %s\n", backendName); return 2; }

    VMX_SIZE sz{ w, h };
    std::vector<uint8_t> img;
    std::vector<uint8_t> refBs, myBs, refPix, myPix, refPixOfMine, myPixOfRef;
    int fails = 0;

    double sumRef = 0, sumMine = 0, minPsnrDec = 99.0, minPsnrEnc = 99.0;
    int worstMaxDec = 0;

    for (int f = 0; f < frames; f++) {
        fill(img, w, h, kind, f);

        // ---- reference encode
        VMX_INSTANCE* refEnc = VMX_Create(sz, (VMX_PROFILE)profile, VMX_COLORSPACE_BT709);
        VMX_SetQuality(refEnc, q);
        VMX_ERR e = mode ? VMX_EncodeUYVY(refEnc, img.data(), w * 4, 0)
                         : VMX_EncodeBGRA(refEnc, img.data(), w * 4, 0);
        if (e) { printf("libvmx encode failed %d\n", e); return 1; }
        refBs.assign((size_t)w * h * 4 + 65536, 0);
        int refLen = VMX_SaveTo(refEnc, refBs.data(), (int)refBs.size());
        refBs.resize((size_t)refLen);

        // ---- our encode
        VMXCUDA* myEnc = vmx_cuda_create(w, h, profile, VMXCUDA_COLORSPACE_BT709);
        vmx_cuda_set_backend(myEnc, backend);
        vmx_cuda_set_quality(myEnc, q);
        e = (VMX_ERR)(mode ? vmx_cuda_encode_uyvy(myEnc, img.data(), w * 4, 0)
                           : vmx_cuda_encode_bgra(myEnc, img.data(), w * 4, 0));
        if (e) { printf("nvvmx encode failed %d\n", e); return 1; }
        myBs.assign((size_t)w * h * 4 + 65536, 0);
        int myLen = vmx_cuda_save(myEnc, myBs.data(), (int)myBs.size());
        myBs.resize((size_t)myLen);

        // ---- decode reference stream both ways
        VMX_INSTANCE* refDec = VMX_Create(sz, (VMX_PROFILE)profile, VMX_COLORSPACE_BT709);
        if (VMX_LoadFrom(refDec, refBs.data(), refLen)) { printf("libvmx load failed\n"); return 1; }
        refPix.assign((size_t)w * 4 * h, 0);
        e = mode ? VMX_DecodeUYVY(refDec, refPix.data(), w * 4) : VMX_DecodeBGRA(refDec, refPix.data(), w * 4);
        if (e) { printf("libvmx decode failed %d\n", e); return 1; }

        VMXCUDA* myDec = vmx_cuda_create(w, h, profile, VMXCUDA_COLORSPACE_BT709);
        vmx_cuda_set_backend(myDec, backend);
        int r = vmx_cuda_load(myDec, refBs.data(), refLen);
        if (r) { printf("nvvmx load of libvmx frame failed %d\n", r); return 1; }
        myPixOfRef.assign((size_t)w * 4 * h, 0);
        r = mode ? vmx_cuda_decode_uyvy(myDec, myPixOfRef.data(), w * 4)
                     : vmx_cuda_decode_bgra(myDec, myPixOfRef.data(), w * 4);
        if (r) { printf("nvvmx decode failed %d\n", r); return 1; }

        Stats dec = compare(refPix, myPixOfRef, w, h, 3);

        // ---- libvmx decodes our stream
        VMX_INSTANCE* refDec2 = VMX_Create(sz, (VMX_PROFILE)profile, VMX_COLORSPACE_BT709);
        e = VMX_LoadFrom(refDec2, myBs.data(), myLen);
        double encPsnr = -1;
        Stats enc{0, 0, 0};
        if (e) {
            printf("frame %d: libvmx REJECTED our stream (%d)\n", f, e);
            fails++;
        } else {
            refPixOfMine.assign((size_t)w * 4 * h, 0);
            e = mode ? VMX_DecodeUYVY(refDec2, refPixOfMine.data(), w * 4)
                                          : VMX_DecodeBGRA(refDec2, refPixOfMine.data(), w * 4);
            if (e) { printf("frame %d: libvmx could not decode ours (%d)\n", f, e); fails++; }
            else {
                enc = compare(img, refPixOfMine, w, h, 3);
                encPsnr = enc.psnr;
            }
        }
        // ---- our encoder vs reference encoder quality
        Stats refVsSrc = compare(img, refPix, w, h, 3);

        // Our decoder runs a mathematically exact float IDCT while libvmx uses
        // a fixed-point one, so a few LSB of difference are expected. Anything
        // larger, a rejection, or a quality gap against libvmx's own decoder
        // indicates a real incompatibility.
        if (dec.maxDiff > 8 || dec.psnr < 45.0) fails++;
        if (encPsnr >= 0 && encPsnr < refVsSrc.psnr - 1.0) fails++;
        double sizeDelta = refLen > 0 ? 100.0 * (myLen - refLen) / (double)refLen : 0;
        if (sizeDelta > 15.0 || sizeDelta < -15.0) fails++;

        printf("frame %2d  ref=%7d ours=%7d (%+5.1f%%)  "
               "dec_parity: psnr=%6.2f max=%3d  "
               "libvmx_of_ours: psnr=%6.2f max=%3d  "
               "libvmx_own: psnr=%6.2f\n",
               f, refLen, myLen, 100.0 * (myLen - refLen) / (double)refLen,
               dec.psnr, dec.maxDiff, encPsnr, enc.maxDiff, refVsSrc.psnr);

        if (dec.psnr < minPsnrDec) minPsnrDec = dec.psnr;
        if (dec.maxDiff > worstMaxDec) worstMaxDec = dec.maxDiff;
        if (encPsnr >= 0 && encPsnr < minPsnrEnc) minPsnrEnc = encPsnr;
        sumRef += refLen; sumMine += myLen;

        VMX_Destroy(refEnc); VMX_Destroy(refDec); VMX_Destroy(refDec2);
        vmx_cuda_destroy(myEnc); vmx_cuda_destroy(myDec);
    }

    printf("---\n%d frames %dx%d q%d profile %d %s backend %s\n", frames, w, h, q, profile,
           mode ? "uyvy" : "bgra", backendName);
    printf("avg ref bytes %.0f, ours %.0f\n", sumRef / frames, sumMine / frames);
    printf("decode parity: min psnr %.2f, worst max diff %d\n", minPsnrDec, worstMaxDec);
    printf("our stream decoded by libvmx: min psnr %.2f\n", minPsnrEnc);
    printf(fails ? "PARITY FAILURES: %d\n" : "PARITY OK\n", fails);
    return fails ? 1 : 0;
}

/*
 * GPU verification and benchmark.
 *
 *   vmx_gpu_tests verify   -- every backend must produce identical bitstreams
 *   vmx_gpu_tests bench    -- upstream libvmx versus full CUDA
 *
 * The reference pipeline is the CPU backend, which tests/vmx_tests.cpp checks
 * against libvmx. Byte identical output from the GPU backends therefore also
 * means libvmx compatible output.
 */
#include "nvvmx.h"
#if defined(VMXCUDA_TESTS_CUDA) || defined(VMXCUDA_BENCH_LIBVMX)
#define VMXCUDA_TESTS_DEVICE 1
#include <cuda_runtime_api.h>
#endif
#ifdef VMXCUDA_BENCH_LIBVMX
#include "vmxcodec.h"
#endif

#include <memory>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>

namespace {

int g_argc = 0;
char** g_argv = nullptr;

const char* arg(const char* k, const char* d = nullptr)
{
    for (int i = 1; i + 1 < g_argc; i++) if (!strcmp(g_argv[i], k)) return g_argv[i + 1];
    return d;
}

struct Config {
    int width, height;
    const char* fmt;
    int quality;
    int profile;
    int planes = 4;
    bool noise = false;
};

void fillBGRA(std::vector<uint8_t>& img, int w, int h, int frame)
{
    img.resize((size_t)w * 4 * h);
    for (int y = 0; y < h; y++) {
        uint8_t* row = &img[(size_t)y * w * 4];
        for (int x = 0; x < w; x++) {
            int v = (int)(128 + 100 * sin((x + frame * 3) * 0.05) * cos(y * 0.07));
            row[x * 4 + 0] = (uint8_t)v;
            row[x * 4 + 1] = (uint8_t)(v / 2);
            row[x * 4 + 2] = (uint8_t)(255 - v);
            row[x * 4 + 3] = (uint8_t)((x * 3 + y * 7) & 0xFF);
        }
    }
}

void fillNoise(std::vector<uint8_t>& bgra)
{
    uint32_t state = 7;
    for (uint8_t& value : bgra) {
        state = 1664525u * state + 1013904223u;
        value = (uint8_t)(state >> 24);
    }
}

// Convert the BGRA test image into the packed format the encoder expects, so
// every format is exercised with plausible content.
void toFormat(const std::vector<uint8_t>& bgra, int w, int h, const std::string& fmt,
              std::vector<uint8_t>& out, int& stride)
{
    if (fmt == "bgra" || fmt == "bgrx") { out = bgra; stride = w * 4; return; }
    if (fmt == "uyvy" || fmt == "uyva") {
        stride = w * 2;
        out.assign((size_t)stride * h * (fmt == "uyva" ? 2 : 1), 0);
        for (int y = 0; y < h; y++) {
            uint8_t* d = &out[(size_t)y * stride];
            for (int x = 0; x < w; x += 2) {
                const uint8_t* p0 = &bgra[((size_t)y * w + x) * 4];
                const uint8_t* p1 = p0 + 4;
                int y0 = (47 * p0[2] + 157 * p0[1] + 16 * p0[0]) >> 8;
                int y1 = (47 * p1[2] + 157 * p1[1] + 16 * p1[0]) >> 8;
                int u = ((-26 * p0[2] - 86 * p0[1] + 112 * p0[0]) >> 8) + 128;
                int v = ((112 * p0[2] - 102 * p0[1] - 10 * p0[0]) >> 8) + 128;
                d[x * 2 + 0] = (uint8_t)(u < 0 ? 0 : u > 255 ? 255 : u);
                d[x * 2 + 1] = (uint8_t)(y0 < 0 ? 0 : y0 > 255 ? 255 : y0);
                d[x * 2 + 2] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
                d[x * 2 + 3] = (uint8_t)(y1 < 0 ? 0 : y1 > 255 ? 255 : y1);
            }
        }
        if (fmt == "uyva") {
            for (int y = 0; y < h; y++) {
                uint8_t* d = &out[(size_t)(h + y) * stride];
                for (int x = 0; x < w; x++) d[x] = bgra[((size_t)y * w + x) * 4 + 3];
            }
        }
        return;
    }
    if (fmt == "yuy2") {
        stride = w * 2;
        out.assign((size_t)stride * h, 0);
        for (int y = 0; y < h; y++) {
            uint8_t* d = &out[(size_t)y * stride];
            for (int x = 0; x < w; x += 2) {
                const uint8_t* p0 = &bgra[((size_t)y * w + x) * 4];
                const uint8_t* p1 = p0 + 4;
                int y0 = (47 * p0[2] + 157 * p0[1] + 16 * p0[0]) >> 8;
                int y1 = (47 * p1[2] + 157 * p1[1] + 16 * p1[0]) >> 8;
                int u = ((-26 * p0[2] - 86 * p0[1] + 112 * p0[0]) >> 8) + 128;
                int v = ((112 * p0[2] - 102 * p0[1] - 10 * p0[0]) >> 8) + 128;
                d[x * 2 + 0] = (uint8_t)y0;
                d[x * 2 + 1] = (uint8_t)u;
                d[x * 2 + 2] = (uint8_t)y1;
                d[x * 2 + 3] = (uint8_t)v;
            }
        }
        return;
    }
    if (fmt == "p216" || fmt == "pa16") {
        stride = w * 2 * 2; // 16 bit samples
        out.assign((size_t)stride * h * (fmt == "pa16" ? 3 : 2), 0);
        for (int y = 0; y < h; y++) {
            uint16_t* dy = (uint16_t*)&out[(size_t)y * stride];
            uint16_t* duv = (uint16_t*)&out[(size_t)(h + y) * stride];
            for (int x = 0; x < w; x++) {
                const uint8_t* p = &bgra[((size_t)y * w + x) * 4];
                int v = (47 * p[2] + 157 * p[1] + 16 * p[0]) >> 8;
                dy[x] = (uint16_t)((v < 0 ? 0 : v > 255 ? 255 : v) << 6);
                if ((x & 1) == 0) {
                    int u = ((-26 * p[2] - 86 * p[1] + 112 * p[0]) >> 8) + 128;
                    int vv = ((112 * p[2] - 102 * p[1] - 10 * p[0]) >> 8) + 128;
                    duv[x] = (uint16_t)((u < 0 ? 0 : u > 255 ? 255 : u) << 6);
                    duv[x + 1] = (uint16_t)((vv < 0 ? 0 : vv > 255 ? 255 : vv) << 6);
                }
            }
        }
        if (fmt == "pa16") {
            for (int y = 0; y < h; y++) {
                uint16_t* da = (uint16_t*)&out[(size_t)(2 * h + y) * stride];
                for (int x = 0; x < w; x++)
                    da[x] = (uint16_t)(bgra[((size_t)y * w + x) * 4 + 3] << 6);
            }
        }
        return;
    }
    out = bgra;
    stride = w * 4;
}

// Stop the profile's rate control from moving quality between frames, so two
// paths over the same frames are comparable byte for byte.
void fixQuality(VMXCUDA* inst)
{
    int lo = 0, hi = 0, minQuality = 0, dcShift = 0;
    vmx_cuda_get_encoding_parameters(inst, &lo, &hi, &minQuality, &dcShift);
    vmx_cuda_set_encoding_parameters(inst, 0, 0, minQuality, dcShift);
}

int formatId(const std::string& fmt)
{
    if (fmt == "bgra") return VMXCUDA_FMT_BGRA;
    if (fmt == "bgrx") return VMXCUDA_FMT_BGRX;
    if (fmt == "uyvy") return VMXCUDA_FMT_UYVY;
    if (fmt == "uyva") return VMXCUDA_FMT_UYVA;
    if (fmt == "yuy2") return VMXCUDA_FMT_YUY2;
    if (fmt == "p216") return VMXCUDA_FMT_P216;
    if (fmt == "pa16") return VMXCUDA_FMT_PA16;
    return -1;
}

int encodeWith(VMXCUDA* inst, int backend, const std::string& fmt, const std::vector<uint8_t>& data,
               int stride, int w, int h)
{
    if (int status = vmx_cuda_set_backend(inst, backend)) return status;
    int e;
    if (fmt == "bgra") e = vmx_cuda_encode_bgra(inst, data.data(), stride, 0);
    else if (fmt == "bgrx") e = vmx_cuda_encode_bgrx(inst, data.data(), stride, 0);
    else if (fmt == "uyvy") e = vmx_cuda_encode_uyvy(inst, data.data(), stride, 0);
    else if (fmt == "uyva") e = vmx_cuda_encode_uyva(inst, data.data(), stride, 0);
    else if (fmt == "yuy2") e = vmx_cuda_encode_yuy2(inst, data.data(), stride, 0);
    else if (fmt == "p216") e = vmx_cuda_encode_p216(inst, data.data(), stride, 0);
    else if (fmt == "pa16") e = vmx_cuda_encode_pa16(inst, data.data(), stride, 0);
    else { (void)w; (void)h; return -1; }
    return e;
}

#ifdef VMXCUDA_BENCH_LIBVMX
struct Timing {
    double encodeMs = 0, decodeMs = 0;
    size_t bytes = 0;
    std::vector<double> encodeSamples;

    void add(double enc, double dec, size_t size) {
        encodeMs += enc;
        decodeMs += dec;
        bytes += size;
        encodeSamples.push_back(enc);
    }

    void report(const char* name) {
        std::sort(encodeSamples.begin(), encodeSamples.end());
        size_t n = encodeSamples.size();
        printf("%s: encode %.1f fps, decode %.1f fps, encode p95 %.2f ms, %.0f bytes/frame\n",
               name, 1000.0 * n / encodeMs, 1000.0 * n / decodeMs,
               encodeSamples[(size_t)ceil(0.95 * n) - 1], (double)bytes / n);
    }
};

int benchmark()
{
    const int w = atoi(arg("--width", "1920")), h = atoi(arg("--height", "1080"));
    const int frames = atoi(arg("--frames", "60")), q = atoi(arg("--quality", "80"));
    const int threads = atoi(arg("--libvmx-threads", "0"));
    std::string fmt = arg("--fmt", "uyvy"), pattern = arg("--pattern", "wave");
    if (w < 16 || w > 7680 || w % 2 || h < 16 || h > 4320 || frames <= 0 ||
        threads < 0 || q < 0 || q > 100 || (pattern != "wave" && pattern != "noise")) return 1;
    struct PackedFormat {
        const char* name;
        int id;
        decltype(&VMX_EncodeUYVY) encode;
    };
    const PackedFormat formats[] = {
        {"uyvy", VMXCUDA_FMT_UYVY, VMX_EncodeUYVY},
        {"bgra", VMXCUDA_FMT_BGRA, VMX_EncodeBGRA},
        {"bgrx", VMXCUDA_FMT_BGRX, VMX_EncodeBGRX},
        {"uyva", VMXCUDA_FMT_UYVA, VMX_EncodeUYVA},
        {"yuy2", VMXCUDA_FMT_YUY2, VMX_EncodeYUY2},
        {"p216", VMXCUDA_FMT_P216, VMX_EncodeP216},
        {"pa16", VMXCUDA_FMT_PA16, VMX_EncodePA16},
    };
    const auto* packed = std::find_if(std::begin(formats), std::end(formats),
                                      [&](const PackedFormat& f) { return fmt == f.name; });
    if (packed == std::end(formats)) return 1;

    using Ref = std::unique_ptr<VMX_INSTANCE, decltype(&VMX_Destroy)>;
    using Gpu = std::unique_ptr<VMXCUDA, decltype(&vmx_cuda_destroy)>;
    Ref refEnc(VMX_Create({w, h}, VMX_PROFILE_DEFAULT, VMX_COLORSPACE_BT709), VMX_Destroy);
    Ref refDec(VMX_Create({w, h}, VMX_PROFILE_DEFAULT, VMX_COLORSPACE_BT709), VMX_Destroy);
    const bool alpha = fmt == "bgra" || fmt == "pa16" || fmt == "uyva";
    int planes = alpha ? 4 : 3;
    Gpu enc(vmx_cuda_create_ex(w, h, 0, VMXCUDA_COLORSPACE_BT709, planes), vmx_cuda_destroy);
    Gpu dec(vmx_cuda_create_ex(w, h, 0, VMXCUDA_COLORSPACE_BT709, planes), vmx_cuda_destroy);
    auto decodeRef = alpha ? VMX_DecodeBGRA : VMX_DecodeBGRX;
    int outputFormat = alpha ? VMXCUDA_FMT_BGRA : VMXCUDA_FMT_BGRX;
    if (!refEnc || !refDec || !enc || !dec ||
        vmx_cuda_set_backend(enc.get(), VMXCUDA_BACKEND_CUDA) ||
        vmx_cuda_set_backend(dec.get(), VMXCUDA_BACKEND_CUDA)) {
        fprintf(stderr, "benchmark requires libvmx and a usable CUDA device\n");
        return 1;
    }
    if (threads) {
        VMX_SetThreads(refEnc.get(), threads);
        VMX_SetThreads(refDec.get(), threads);
    }
    int lo, hi, minQ, shift;
    VMX_GetEncodingParameters(refEnc.get(), &lo, &hi, &minQ, &shift);
    vmx_cuda_set_encoding_parameters(enc.get(), lo, hi, minQ, shift);
    VMX_SetQuality(refEnc.get(), q);
    vmx_cuda_set_quality(enc.get(), q);
    std::vector<uint8_t> bgra, input;
    int stride;
    fillBGRA(bgra, w, h, 0);
    if (pattern == "noise") fillNoise(bgra);
    toFormat(bgra, w, h, fmt, input, stride);
    std::vector<uint8_t> refPacket((size_t)w * h * 8 + 65536), gpuPacket(refPacket.size());
    std::vector<uint8_t> pixels((size_t)w * h * 4), gpuPixels(pixels.size());
    uint8_t* allocation = nullptr;
    if (cudaMalloc((void**)&allocation, gpuPacket.size() + gpuPixels.size()) != cudaSuccess) return 1;
    std::unique_ptr<uint8_t, decltype(&cudaFree)> deviceBuffer(allocation, cudaFree);
    uint8_t* devicePacket = allocation;
    uint8_t* devicePixels = allocation + gpuPacket.size();
    int gpuSize = 0, finalQuality = q;
    printf("%dx%d %s %s, q%d, %d frames, CUDA device outputs, libvmx threads %d\n",
           w, h, fmt.c_str(), pattern.c_str(), q, frames, VMX_GetThreads(refEnc.get()));
    using Clock = std::chrono::steady_clock;
    using Millis = std::chrono::duration<double, std::milli>;
    Timing ref, gpu;
    for (int i = -3; i < frames; ++i) {
        auto start = Clock::now();
        if (packed->encode(refEnc.get(), input.data(), stride, 0)) return 1;
        int refSize = VMX_SaveTo(refEnc.get(), refPacket.data(), (int)refPacket.size());
        auto encoded = Clock::now();
        if (refSize <= 0 || VMX_LoadFrom(refDec.get(), refPacket.data(), refSize) ||
            decodeRef(refDec.get(), pixels.data(), w * 4)) return 1;
        auto decoded = Clock::now();
        if (i >= 0) ref.add(Millis(encoded - start).count(), Millis(decoded - encoded).count(), refSize);

        if (i == frames - 1) finalQuality = vmx_cuda_get_quality(enc.get());
        start = Clock::now();
        if (vmx_cuda_encode_to_device(enc.get(), packed->id, input.data(), stride, devicePacket,
                                      (int)gpuPacket.size(), &gpuSize)) return 1;
        encoded = Clock::now();
        // Both calls finish their output on the codec stream before returning.
        if (vmx_cuda_load(dec.get(), refPacket.data(), refSize) ||
            vmx_cuda_decode_rgb_to_device(dec.get(), outputFormat, devicePixels, w * 4)) return 1;
        decoded = Clock::now();
        if (i >= 0) gpu.add(Millis(encoded - start).count(), Millis(decoded - encoded).count(), gpuSize);
    }
    // Read back just the last frame and packet, outside the benchmark.
    if (cudaMemcpy(gpuPixels.data(), devicePixels, gpuPixels.size(), cudaMemcpyDeviceToHost) ||
        cudaMemcpy(gpuPacket.data(), devicePacket, gpuSize, cudaMemcpyDeviceToHost)) return 1;
    vmx_cuda_set_quality(enc.get(), finalQuality);
    if (encodeWith(enc.get(), VMXCUDA_BACKEND_CUDA, fmt, input, stride, w, h)) return 1;
    int hostSize = vmx_cuda_save(enc.get(), refPacket.data(), (int)refPacket.size());
    if (hostSize != gpuSize || memcmp(refPacket.data(), gpuPacket.data(), gpuSize)) {
        fprintf(stderr, "device packet differs from host serialization\n");
        return 1;
    }
    int maxDiff = 0;
    uint64_t squaredError = 0, overEight = 0;
    for (size_t i = 0; i < pixels.size(); ++i) {
        if (!alpha && i % 4 == 3) continue;
        int diff = std::abs((int)pixels[i] - (int)gpuPixels[i]);
        maxDiff = std::max(maxDiff, diff);
        squaredError += diff * diff;
        overEight += diff > 8;
    }
    auto downloadRGB = alpha ? vmx_cuda_decode_bgra : vmx_cuda_decode_bgrx;
    if (downloadRGB(dec.get(), pixels.data(), w * 4) || pixels != gpuPixels) {
        fprintf(stderr, "device RGB output differs from CUDA host output\n");
        return 1;
    }
    int overflowSize = -1;
    if (vmx_cuda_encode_to_device(enc.get(), packed->id, input.data(), stride, devicePacket,
                                  1, &overflowSize) != VMXCUDA_ERR_BUFFER_OVERFLOW || overflowSize != 0) {
        fprintf(stderr, "undersized device packet buffer was not rejected\n");
        return 1;
    }
    const size_t samples = (size_t)w * h * planes;
    double psnr = 10 * log10(255.0 * 255 * samples / squaredError);
    printf("final upstream packet: max channel difference %d, PSNR %.2f dB, "
           "%llu/%zu channels differ by more than 8\n",
           maxDiff, psnr, (unsigned long long)overEight, samples);
    ref.report("libvmx");
    gpu.report("CUDA");
    return 0;
}
#endif

} // namespace

#ifdef VMXCUDA_TESTS_DEVICE
// vmx_cuda_host_alloc hands the caller page-locked frame memory so that the
// library's uploads and downloads do not have to be staged through the driver's
// own pinned buffer. It is a speed change only: encoding the same pixels from a
// page-locked buffer must give the same packet, byte for byte, as from a
// pageable one.
static int checkHostAlloc(int w, int h)
{
    using Handle = std::unique_ptr<VMXCUDA, decltype(&vmx_cuda_destroy)>;
    Handle enc(vmx_cuda_create_ex(w, h, 80, VMXCUDA_COLORSPACE_BT709, 4), vmx_cuda_destroy);
    if (!enc || vmx_cuda_set_backend(enc.get(), VMXCUDA_BACKEND_CUDA)) {
        fprintf(stderr, "  %4dx%-4d: cannot create a CUDA encoder\n", w, h);
        return 1;
    }
    const size_t frameBytes = (size_t)w * h * 4;
    uint8_t* pinned = (uint8_t*)vmx_cuda_host_alloc(frameBytes);
    if (!pinned) {
        fprintf(stderr, "  %4dx%-4d: vmx_cuda_host_alloc returned null\n", w, h);
        return 1;
    }
    std::vector<uint8_t> paged;
    fillBGRA(paged, w, h, 0);
    memcpy(pinned, paged.data(), frameBytes);

    std::vector<uint8_t> a(frameBytes), b(frameBytes);
    int na = 0, nb = 0;
    int failures = 0;
    if (vmx_cuda_encode_bgra(enc.get(), paged.data(), w * 4, 0) != VMXCUDA_OK ||
        (na = vmx_cuda_save(enc.get(), a.data(), (int)a.size())) <= 0 ||
        vmx_cuda_encode_bgra(enc.get(), pinned, w * 4, 0) != VMXCUDA_OK ||
        (nb = vmx_cuda_save(enc.get(), b.data(), (int)b.size())) <= 0) {
        fprintf(stderr, "  %4dx%-4d: encode failed (%d, %d)\n", w, h, na, nb);
        failures++;
    } else if (na != nb || !std::equal(a.begin(), a.begin() + na, b.begin())) {
        fprintf(stderr, "  %4dx%-4d: page-locked input gave a different packet (%d vs %d)\n",
                w, h, na, nb);
        failures++;
    }
    vmx_cuda_host_free(pinned);
    vmx_cuda_host_free(nullptr);        // must be a no-op
    if (vmx_cuda_host_alloc(0)) {
        fprintf(stderr, "  %4dx%-4d: a zero-byte allocation returned a pointer\n", w, h);
        failures++;
    }
    printf("  %4dx%-4d: packet %d bytes, page-locked input %s\n",
           w, h, na, failures ? "DIFFERS" : "identical");
    return failures;
}

// The packet layout kernel's failure paths. It reports a packet that did not
// fit by writing a length of zero, and the caller turns that into
// ERR_BUFFER_OVERFLOW; a capacity that is enough must still give the same bytes
// as a roomy one. The checks live on the device side of the kernel -- the
// header, the per-stream overflow flags, and the total -- so they need a real
// device packet buffer and an explicit capacity, which only the device encode
// entry point takes.
static int checkPacketOverflow(int w, int h)
{
    using Handle = std::unique_ptr<VMXCUDA, decltype(&vmx_cuda_destroy)>;
    Handle enc(vmx_cuda_create_ex(w, h, 80, VMXCUDA_COLORSPACE_BT709, 4), vmx_cuda_destroy);
    if (!enc || vmx_cuda_set_backend(enc.get(), VMXCUDA_BACKEND_CUDA)) {
        fprintf(stderr, "  %4dx%-4d: cannot create a CUDA encoder\n", w, h);
        return 1;
    }
    std::vector<uint8_t> img((size_t)w * h * 4);
    fillBGRA(img, w, h, 0);

    uint8_t* dev = nullptr;
    const size_t roomy = (size_t)w * h * 4;
    if (cudaMalloc((void**)&dev, roomy) != cudaSuccess) {
        fprintf(stderr, "  %4dx%-4d: cudaMalloc failed\n", w, h);
        return 1;
    }
    int failures = 0;
    int real = -1;
    if (vmx_cuda_encode_to_device(enc.get(), VMXCUDA_FMT_BGRA, img.data(), w * 4, dev,
                                  (int)roomy, &real) != VMXCUDA_OK || real <= 0) {
        fprintf(stderr, "  %4dx%-4d: full-capacity encode failed (%d)\n", w, h, real);
        cudaFree(dev);
        return 1;
    }
    std::vector<uint8_t> roomyBytes((size_t)real);
    cudaMemcpy(roomyBytes.data(), dev, (size_t)real, cudaMemcpyDeviceToHost);

    // Shorter than the header, exactly the header, one past it, failing part
    // way through, and one byte short of the whole packet.
    const int tooSmall[] = {1, 5, 6, real / 2, real - 1};
    for (int capacity : tooSmall) {
        int n = -1;
        const int rc = vmx_cuda_encode_to_device(enc.get(), VMXCUDA_FMT_BGRA, img.data(),
                                                 w * 4, dev, capacity, &n);
        if (rc != VMXCUDA_ERR_BUFFER_OVERFLOW || n != 0) {
            fprintf(stderr, "  %4dx%-4d: capacity %d gave rc %d size %d, wanted overflow and 0\n",
                    w, h, capacity, rc, n);
            failures++;
        }
    }
    int n = -1;
    std::vector<uint8_t> exactBytes((size_t)real, 0);
    if (vmx_cuda_encode_to_device(enc.get(), VMXCUDA_FMT_BGRA, img.data(), w * 4, dev,
                                  real, &n) != VMXCUDA_OK || n != real) {
        fprintf(stderr, "  %4dx%-4d: the exact capacity was rejected (%d)\n", w, h, n);
        failures++;
    } else {
        cudaMemcpy(exactBytes.data(), dev, (size_t)real, cudaMemcpyDeviceToHost);
        if (exactBytes != roomyBytes) {
            fprintf(stderr, "  %4dx%-4d: the exact-capacity packet differs from the roomy one\n",
                    w, h);
            failures++;
        }
    }
    cudaFree(dev);
    printf("  %4dx%-4d: packet %d bytes, %d capacities rejected, exact capacity %s\n",
           w, h, real, (int)(sizeof(tooSmall) / sizeof(*tooSmall)),
           failures ? "FAILED" : "identical");
    return failures;
}
#endif

int main(int argc, char** argv)
{
    g_argc = argc; g_argv = argv;
    std::string cmd = argc > 1 ? argv[1] : "all";

    int devices = vmx_cuda_device_count();
    printf("cuda devices: %d\n", devices);
    if (!devices) {
        printf("no CUDA device: only the CPU backend is available\n");
        if (cmd == "verify") return 1;
    }

    const char* envSizes = arg("--sizes", nullptr);
    std::vector<Config> configs;
    if (envSizes) {
        // --sizes 1920x1080,3840x2160
        std::string s = envSizes;
        size_t pos = 0;
        while (pos < s.size()) {
            size_t comma = s.find(',', pos);
            std::string item = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            int w = 0, h = 0;
            if (sscanf(item.c_str(), "%dx%d", &w, &h) == 2) {
                configs.push_back({w, h, "bgra", 80, 0});
                configs.push_back({w, h, "uyvy", 80, 0});
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    } else {
        configs = {
            {50, 34, "bgra", 95, 0, 3, true},
            {320, 240, "bgra", 80, 0},
            {320, 240, "uyvy", 80, 0},
            {1280, 720, "bgra", 80, 0},
            {1280, 720, "uyvy", 60, 0},
            {1920, 1080, "bgra", 80, 0},
            {1920, 1080, "uyva", 80, 0},
            {1920, 1080, "yuy2", 80, 0},
            {1920, 1080, "p216", 80, 0},
            {1920, 1080, "pa16", 80, 0},
            {1920, 1080, "uyvy", 52, 133},
            {3840, 2160, "bgra", 80, 0},
            {3840, 2160, "uyvy", 66, 66},
        };
    }

    int failures = 0;

    if (cmd == "verify" || cmd == "all") {
        printf("== backend equivalence ==\n");
        for (const Config& cfg : configs) {
            std::vector<uint8_t> bgra, data;
            int stride = 0;
            fillBGRA(bgra, cfg.width, cfg.height, 0);
            if (cfg.noise) {
                fillNoise(bgra);
            }
            toFormat(bgra, cfg.width, cfg.height, cfg.fmt, data, stride);

            VMXCUDA* ref = vmx_cuda_create_ex(cfg.width, cfg.height, cfg.profile, VMXCUDA_COLORSPACE_BT709, cfg.planes);
            VMXCUDA* gpu = vmx_cuda_create_ex(cfg.width, cfg.height, cfg.profile, VMXCUDA_COLORSPACE_BT709, cfg.planes);
            if (!ref || !gpu) { printf("create failed\n"); return 1; }
            vmx_cuda_set_quality(ref, cfg.quality);
            vmx_cuda_set_quality(gpu, cfg.quality);

            std::vector<uint8_t> a((size_t)cfg.width * cfg.height * 4 + 65536);
            std::vector<uint8_t> c = a;
            if (encodeWith(ref, VMXCUDA_BACKEND_CPU, cfg.fmt, data, stride, cfg.width, cfg.height)) {
                printf("  %4dx%-4d %-5s encode failed\n", cfg.width, cfg.height, cfg.fmt);
                failures++;
                continue;
            }
            int na = vmx_cuda_save(ref, a.data(), (int)a.size());
            if (encodeWith(gpu, VMXCUDA_BACKEND_CUDA, cfg.fmt, data, stride, cfg.width, cfg.height)) return 1;
            int nc = vmx_cuda_save(gpu, c.data(), (int)c.size());

            bool sameGpu = na > 0 && (na == nc) && !memcmp(a.data(), c.data(), na);

            // On a mismatch, find the stage that diverges: colour conversion
            // (planes) or transform (coefficients).
            const char* where = "";
            if (!sameGpu && gpu) {
                if (vmx_cuda_debug_download(gpu) == VMXCUDA_OK) {
                    VMXCUDA* cpu2 = vmx_cuda_create_ex(cfg.width, cfg.height, cfg.profile,
                                                       VMXCUDA_COLORSPACE_BT709, cfg.planes);
                    vmx_cuda_set_backend(cpu2, VMXCUDA_BACKEND_CPU);
                    vmx_cuda_set_quality(cpu2, cfg.quality);
                    encodeWith(cpu2, VMXCUDA_BACKEND_CPU, cfg.fmt, data, stride, cfg.width, cfg.height);
                    static char buf[128];
                    bool planesSame = true;
                    int diffPlane = -1, diffRow = -1, diffCol = -1;
                    for (int p = 0; p < 4 && planesSame; p++) {
                        const uint16_t* a2 = vmx_cuda_plane_ptr(cpu2, p);
                        const uint16_t* b2 = vmx_cuda_plane_ptr(gpu, p);
                        if (!a2 || !b2) continue;
                        int stride = vmx_cuda_plane_stride(cpu2, p);
                        int rows = ((cfg.height + 15) / 16) * 16;
                        for (int y = 0; y < rows && planesSame; y++)
                            for (int x = 0; x < stride; x++)
                                if (a2[(size_t)y * stride + x] != b2[(size_t)y * stride + x]) {
                                    planesSame = false;
                                    diffPlane = p; diffRow = y; diffCol = x;
                                    break;
                                }
                    }
                    if (planesSame) snprintf(buf, sizeof(buf), "transform differs (planes match)");
                    else snprintf(buf, sizeof(buf), "plane %d differs at row %d col %d (cpu %d gpu %d)",
                                  diffPlane, diffRow, diffCol,
                                  vmx_cuda_plane_ptr(cpu2, diffPlane)[(size_t)diffRow *
                                      vmx_cuda_plane_stride(cpu2, diffPlane) + diffCol],
                                  vmx_cuda_plane_ptr(gpu, diffPlane)[(size_t)diffRow *
                                      vmx_cuda_plane_stride(cpu2, diffPlane) + diffCol]);
                    where = buf;
                    vmx_cuda_destroy(cpu2);

                }
            }

            // cross decode: CPU decode of each stream must match
            VMXCUDA* d1 = vmx_cuda_create_ex(cfg.width, cfg.height, cfg.profile, VMXCUDA_COLORSPACE_BT709, cfg.planes);
            VMXCUDA* d2 = vmx_cuda_create_ex(cfg.width, cfg.height, cfg.profile, VMXCUDA_COLORSPACE_BT709, cfg.planes);
            vmx_cuda_set_backend(d1, VMXCUDA_BACKEND_CPU);
            vmx_cuda_set_backend(d2, VMXCUDA_BACKEND_CUDA);
            if (vmx_cuda_load(d1, a.data(), na) || vmx_cuda_load(d2, a.data(), na)) return 1;
            size_t outStride = (size_t)cfg.width * 4;
            std::vector<uint8_t> p1(outStride * cfg.height), p2(outStride * cfg.height);
            if (vmx_cuda_decode_bgra(d1, p1.data(), (int)outStride) ||
                vmx_cuda_decode_bgra(d2, p2.data(), (int)outStride)) return 1;
            bool sameDecode = !memcmp(p1.data(), p2.data(), p1.size());

            printf("  %4dx%-4d %-5s q%-3d p%-3d: bytes %7d/%7d  cuda %s  decode %s  %s\n",
                   cfg.width, cfg.height, cfg.fmt, cfg.quality, cfg.profile, na, nc,
                   sameGpu ? "identical" : "DIFFERS",
                   sameDecode ? "identical" : "DIFFERS", where);
            if (!sameGpu || !sameDecode) failures++;

            vmx_cuda_destroy(d1); vmx_cuda_destroy(d2);
            vmx_cuda_destroy(ref); vmx_cuda_destroy(gpu);
        }
        printf(failures ? "EQUIVALENCE FAILURES: %d\n" : "backend equivalence OK\n", failures);
    }

#ifdef VMXCUDA_TESTS_DEVICE
    if ((cmd == "verify" || cmd == "all") && devices) {
        printf("== packet buffer overflow ==\n");
        int failures = 0;
        static const struct { int w, h; } sizes[] = {{320, 240}, {1920, 1080}, {3840, 2160}};
        for (const auto& s : sizes) failures += checkPacketOverflow(s.w, s.h);
        printf(failures ? "OVERFLOW FAILURES: %d\n" : "packet buffer overflow OK\n", failures);
        if (failures) return 1;

        printf("== page-locked host buffers ==\n");
        failures = 0;
        for (const auto& sz : sizes) failures += checkHostAlloc(sz.w, sz.h);
        printf(failures ? "HOST ALLOC FAILURES: %d\n" : "page-locked host buffers OK\n", failures);
        if (failures) return 1;
    }
#endif

    if (cmd == "plane" || cmd == "all") {
        // The planar path (host buffers filled through vmx_cuda_plane_ptr) must
        // give the same bytes on every backend, and a GPU decode must produce
        // the same planes once they are copied back to the host.
        printf("== planar path ==\n");
        const int sizes[][2] = { { 320, 240 }, { 1920, 1080 }, { 3840, 2160 } };
        for (auto& sz : sizes) {
            int w = sz[0], h = sz[1];
            VMXCUDA* ref = vmx_cuda_create(w, h, 0, VMXCUDA_COLORSPACE_BT709);
            VMXCUDA* gpu = vmx_cuda_create(w, h, 0, VMXCUDA_COLORSPACE_BT709);
            if (!ref || !gpu) { printf("create failed\n"); return 1; }
            vmx_cuda_set_backend(ref, VMXCUDA_BACKEND_CPU);
            vmx_cuda_set_backend(gpu, VMXCUDA_BACKEND_CUDA);
            vmx_cuda_set_quality(ref, 80);
            vmx_cuda_set_quality(gpu, 80);

            for (int inst = 0; inst < 2; inst++) {
                VMXCUDA* t = inst ? gpu : ref;
                for (int p = 0; p < 4; p++) {
                    uint16_t* pl = vmx_cuda_plane_ptr(t, p);
                    int stride = vmx_cuda_plane_stride(t, p);
                    for (int y = 0; y < h; y++)
                        for (int x = 0; x < stride; x++)
                            pl[(size_t)y * stride + x] =
                                (uint16_t)((p == 3) ? 255 : ((x * 3 + y * 5 + p * 40) & 0xFF));
                }
            }
            vmx_cuda_encode_planar(ref, 0);
            vmx_cuda_encode_planar(gpu, 0);
            std::vector<uint8_t> a((size_t)w * h * 4 + 65536), b = a;
            int na = vmx_cuda_save(ref, a.data(), (int)a.size());
            int nb = vmx_cuda_save(gpu, b.data(), (int)b.size());
            bool sameBytes = (na == nb) && !memcmp(a.data(), b.data(), na);

            // decode on the CPU and on the GPU, compare downloaded planes
            VMXCUDA* d1 = vmx_cuda_create(w, h, 0, VMXCUDA_COLORSPACE_BT709);
            VMXCUDA* d2 = vmx_cuda_create(w, h, 0, VMXCUDA_COLORSPACE_BT709);
            vmx_cuda_set_backend(d1, VMXCUDA_BACKEND_CPU);
            vmx_cuda_set_backend(d2, VMXCUDA_BACKEND_CUDA);
            if (vmx_cuda_load(d1, a.data(), na) || vmx_cuda_load(d2, a.data(), na)) return 1;
            vmx_cuda_download_planes(d2);
            bool samePlanes = true;
            for (int p = 0; p < 4 && samePlanes; p++) {
                int stride = vmx_cuda_plane_stride(d1, p);
                size_t n = (size_t)stride * ((h + 15) / 16) * 16;
                if (memcmp(vmx_cuda_plane_ptr(d1, p), vmx_cuda_plane_ptr(d2, p),
                           n * sizeof(uint16_t)))
                    samePlanes = false;
            }
            // The same decode written into the caller's own buffers, at their
            // sample width, on the host and in CUDA memory. Both must agree.
            const char* deviceOut = "untested";
            for (int bytes = 1; bytes <= 2; bytes++) {
                const int planeStride[4] = { w * bytes, w / 2 * bytes, w / 2 * bytes,
                                             w * bytes };
                size_t need = 0;
                for (int p = 0; p < 4; p++) need += (size_t)planeStride[p] * h;
                std::vector<uint8_t> host(need, 0), back(need, 0);
                uint8_t* hp[4] = { nullptr, nullptr, nullptr, nullptr };
                size_t off = 0;
                for (int p = 0; p < 4; p++) {
                    hp[p] = host.data() + off;
                    off += (size_t)planeStride[p] * h;
                }
                if (vmx_cuda_decode_to_planes(d2, bytes, hp, planeStride, 0)) {
                    deviceOut = "FAILED";
                    break;
                }
#ifdef VMXCUDA_TESTS_DEVICE
                uint8_t* dev = nullptr;
                if (cudaMalloc((void**)&dev, need) != cudaSuccess) { deviceOut = "FAILED"; break; }
                uint8_t* dp[4] = { nullptr, nullptr, nullptr, nullptr };
                off = 0;
                for (int p = 0; p < 4; p++) {
                    dp[p] = dev + off;
                    off += (size_t)planeStride[p] * h;
                }
                const int st = vmx_cuda_decode_planes_to_device(d2, bytes, dp, planeStride, 0);
                if (!st &&
                    cudaMemcpy(back.data(), dev, need, cudaMemcpyDeviceToHost) == cudaSuccess)
                    deviceOut = memcmp(host.data(), back.data(), need) ? "DIFFERS"
                                                                      : "identical";
                else
                    deviceOut = "FAILED";
                cudaFree(dev);
                if (deviceOut[0] != 'i') break;
#endif
            }
            printf("  %4dx%-4d planar: bytes %s, decoded planes %s, device output %s\n", w, h,
                   sameBytes ? "identical" : "DIFFERS", samePlanes ? "identical" : "DIFFERS",
                   deviceOut);
            if (!sameBytes || !samePlanes || deviceOut[0] == 'D' || deviceOut[0] == 'F')
                failures++;
            vmx_cuda_destroy(d1); vmx_cuda_destroy(d2);
            vmx_cuda_destroy(ref); vmx_cuda_destroy(gpu);
        }
    }

    if ((cmd == "pipeline" || cmd == "all") && devices) {
        // Frames in flight must produce exactly what one frame at a time
        // produces, in submission order, at every queue depth. The input
        // changes every frame, so a slot handed out twice or collected out of
        // order shows up as a packet mismatch rather than as nothing at all.
        //
        // Rate control is switched off for the comparison. It reacts to a
        // frame's size when that frame is retrieved, so with frames in flight
        // it deliberately lags by the depth of the queue and the two paths
        // would be choosing different quality for the same frame.
        printf("== frames in flight ==\n");
        struct Case { int width, height; const char* fmt; int planes; };
        const Case cases[] = {
            { 320, 240, "bgra", 4 },
            { 1920, 1080, "uyvy", 3 },
            { 1920, 1080, "bgra", 4 },
            { 1920, 1080, "p216", 3 },
            { 1920, 1080, "uyva", 4 },
            { 3840, 2160, "uyvy", 3 },
        };
        const int kFrames = 7;
        for (const Case& cs : cases) {
            const int w = cs.width, h = cs.height;
            const int fmtId = formatId(cs.fmt);
            const int outFmt = cs.planes == 4 ? VMXCUDA_FMT_BGRA : VMXCUDA_FMT_BGRX;
            const size_t outStride = (size_t)w * 4;

            // One input per frame, and the reference packets and images the
            // synchronous path produces for them.
            std::vector<std::vector<uint8_t>> input(kFrames), refPacket(kFrames),
                refImage(kFrames), refPlanes(kFrames), planarIn(kFrames),
                refPlanarPacket(kFrames);
            std::vector<int> refBytes(kFrames, 0), refPlanarBytes(kFrames, 0);
            int stride = 0;
            const int planeStride[4] = { w, w / 2, w / 2, cs.planes == 4 ? w : 0 };
            size_t planeBytes = 0;
            for (int p = 0; p < cs.planes; p++) planeBytes += (size_t)planeStride[p] * h;

            VMXCUDA* enc = vmx_cuda_create_ex(w, h, 0, VMXCUDA_COLORSPACE_BT709, cs.planes);
            VMXCUDA* dec = vmx_cuda_create_ex(w, h, 0, VMXCUDA_COLORSPACE_BT709, cs.planes);
            if (!enc || !dec) { printf("create failed\n"); return 1; }
            vmx_cuda_set_backend(enc, VMXCUDA_BACKEND_CUDA);
            vmx_cuda_set_backend(dec, VMXCUDA_BACKEND_CUDA);
            vmx_cuda_set_quality(enc, 80);
            fixQuality(enc);

            for (int i = 0; i < kFrames; i++) {
                std::vector<uint8_t> bgra;
                fillBGRA(bgra, w, h, i * 7 + 1);
                toFormat(bgra, w, h, cs.fmt, input[i], stride);
                if (encodeWith(enc, VMXCUDA_BACKEND_CUDA, cs.fmt, input[i], stride, w, h))
                    return 1;
                refPacket[i].assign((size_t)w * h * 4 + 65536, 0);
                refBytes[i] = vmx_cuda_save(enc, refPacket[i].data(), (int)refPacket[i].size());
                if (refBytes[i] <= 0) return 1;
                refImage[i].assign(outStride * h, 0);
                if (vmx_cuda_load(dec, refPacket[i].data(), refBytes[i]) ||
                    vmx_cuda_decode_bgra(dec, refImage[i].data(), (int)outStride))
                    return 1;
                refPlanes[i].assign(planeBytes, 0);
                uint8_t* pd[4] = { refPlanes[i].data(), nullptr, nullptr, nullptr };
                size_t off = (size_t)planeStride[0] * h;
                pd[1] = refPlanes[i].data() + off; off += (size_t)planeStride[1] * h;
                pd[2] = refPlanes[i].data() + off; off += (size_t)planeStride[2] * h;
                pd[3] = cs.planes == 4 ? refPlanes[i].data() + off : nullptr;
                if (vmx_cuda_decode_to_planes(dec, 1, pd, planeStride, 0)) return 1;

                // The planar input path, which is what the FFmpeg wrapper
                // feeds for yuv422p and its siblings.
                planarIn[i].assign(planeBytes, 0);
                size_t at = 0;
                for (int pl = 0; pl < cs.planes; pl++) {
                    for (int y = 0; y < h; y++)
                        for (int x = 0; x < planeStride[pl]; x++)
                            planarIn[i][at + (size_t)y * planeStride[pl] + x] =
                                (uint8_t)(x * 3 + y * 5 + pl * 40 + i * 11);
                    at += (size_t)planeStride[pl] * h;
                }
                const uint8_t* sp[4] = { nullptr, nullptr, nullptr, nullptr };
                at = 0;
                for (int pl = 0; pl < cs.planes; pl++) {
                    sp[pl] = planarIn[i].data() + at;
                    at += (size_t)planeStride[pl] * h;
                }
                if (vmx_cuda_encode_from_planes(enc, 1, sp, planeStride, 0)) return 1;
                refPlanarPacket[i].assign((size_t)w * h * 4 + 65536, 0);
                refPlanarBytes[i] = vmx_cuda_save(enc, refPlanarPacket[i].data(),
                                                  (int)refPlanarPacket[i].size());
                if (refPlanarBytes[i] <= 0) return 1;
            }

            // The same inputs in CUDA memory, for the device-input encode:
            // it must produce exactly the packets the host input produced.
            std::vector<uint8_t*> devInput(kFrames, nullptr), devPlanar(kFrames, nullptr),
                devOut(kFrames, nullptr), devImage(kFrames, nullptr);
            bool ok = true;
#ifdef VMXCUDA_TESTS_DEVICE
            for (int i = 0; i < kFrames && ok; i++) {
                // One destination per frame in flight: the decode writes these
                // on the slot's own stream, so a shared one would be raced for.
                if (cudaMalloc((void**)&devOut[i], planeBytes) != cudaSuccess ||
                    cudaMalloc((void**)&devImage[i], outStride * h) != cudaSuccess)
                    ok = false;
                if (cudaMalloc((void**)&devInput[i], input[i].size()) != cudaSuccess ||
                    cudaMemcpy(devInput[i], input[i].data(), input[i].size(),
                               cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMalloc((void**)&devPlanar[i], planarIn[i].size()) != cudaSuccess ||
                    cudaMemcpy(devPlanar[i], planarIn[i].data(), planarIn[i].size(),
                               cudaMemcpyHostToDevice) != cudaSuccess) {
                    printf("  device upload failed\n");
                    ok = false;
                }
            }
#endif
            for (int depth = 1; depth <= 4 && ok; depth++) {
                VMXCUDA* pe = vmx_cuda_create_ex(w, h, 0, VMXCUDA_COLORSPACE_BT709, cs.planes);
                VMXCUDA* pd = vmx_cuda_create_ex(w, h, 0, VMXCUDA_COLORSPACE_BT709, cs.planes);
                if (!pe || !pd) { printf("create failed\n"); return 1; }
                vmx_cuda_set_backend(pe, VMXCUDA_BACKEND_CUDA);
                vmx_cuda_set_backend(pd, VMXCUDA_BACKEND_CUDA);
                vmx_cuda_set_quality(pe, 80);
                fixQuality(pe);
                if (vmx_cuda_set_queue_depth(pe, depth) ||
                    vmx_cuda_set_queue_depth(pd, depth) ||
                    vmx_cuda_queue_depth(pe) != depth) {
                    printf("  depth %d not accepted\n", depth);
                    ok = false;
                }

                // Encode: keep the queue full, then drain it.
                std::vector<uint8_t> got((size_t)w * h * 4 + 65536);
                std::vector<uint8_t> image(outStride * h), planes(planeBytes);
                int submitted = 0, collected = 0;
                while (ok && collected < kFrames) {
                    if (submitted < kFrames && vmx_cuda_encode_in_flight(pe) < depth) {
                        if (vmx_cuda_encode_submit_packed(pe, fmtId, input[submitted].data(),
                                                          stride, 0)) { ok = false; break; }
                        submitted++;
                        continue;
                    }
                    int n = 0;
                    if (vmx_cuda_encode_retrieve(pe, got.data(), (int)got.size(), &n)) {
                        ok = false;
                        break;
                    }
                    if (n != refBytes[collected] ||
                        memcmp(got.data(), refPacket[collected].data(), n)) {
                        printf("  depth %d frame %d: packet differs (%d vs %d bytes)\n",
                               depth, collected, n, refBytes[collected]);
                        ok = false;
                        break;
                    }
                    collected++;
                }

                // The same again with planar input.
                submitted = collected = 0;
                while (ok && collected < kFrames) {
                    if (submitted < kFrames && vmx_cuda_encode_in_flight(pe) < depth) {
                        const uint8_t* sp[4] = { nullptr, nullptr, nullptr, nullptr };
                        size_t at = 0;
                        for (int pl = 0; pl < cs.planes; pl++) {
                            sp[pl] = planarIn[submitted].data() + at;
                            at += (size_t)planeStride[pl] * h;
                        }
                        if (vmx_cuda_encode_submit_planes(pe, 1, sp, planeStride, 0)) {
                            ok = false;
                            break;
                        }
                        submitted++;
                        continue;
                    }
                    int n = 0;
                    if (vmx_cuda_encode_retrieve(pe, got.data(), (int)got.size(), &n)) {
                        ok = false;
                        break;
                    }
                    if (n != refPlanarBytes[collected] ||
                        memcmp(got.data(), refPlanarPacket[collected].data(), n)) {
                        printf("  depth %d frame %d: planar packet differs (%d vs %d bytes)\n",
                               depth, collected, n, refPlanarBytes[collected]);
                        ok = false;
                        break;
                    }
                    collected++;
                }

                // The same two again, reading the frame where it already
                // sits in CUDA memory instead of uploading it.
                for (int pass = 0; devInput[0] && pass < 2 && ok; pass++) {
                    submitted = collected = 0;
                    while (ok && collected < kFrames) {
                        if (submitted < kFrames && vmx_cuda_encode_in_flight(pe) < depth) {
                            const uint8_t* dp[4] = { nullptr, nullptr, nullptr, nullptr };
                            int ds[4] = { 0, 0, 0, 0 };
                            int st;
                            if (pass == 0) {
                                dp[0] = devInput[submitted];
                                ds[0] = stride;
                                st = vmx_cuda_encode_submit_device(pe, fmtId, dp, ds, 0,
                                                                   nullptr);
                            } else {
                                size_t at = 0;
                                for (int pl = 0; pl < cs.planes; pl++) {
                                    dp[pl] = devPlanar[submitted] + at;
                                    ds[pl] = planeStride[pl];
                                    at += (size_t)planeStride[pl] * h;
                                }
                                st = vmx_cuda_encode_submit_device_planes(pe, 1, dp, ds, 0,
                                                                          nullptr);
                            }
                            if (st) { ok = false; break; }
                            submitted++;
                            continue;
                        }
                        int n = 0;
                        if (vmx_cuda_encode_retrieve(pe, got.data(), (int)got.size(), &n)) {
                            ok = false;
                            break;
                        }
                        const int wantBytes = pass == 0 ? refBytes[collected]
                                                        : refPlanarBytes[collected];
                        const std::vector<uint8_t>& want = pass == 0
                                ? refPacket[collected] : refPlanarPacket[collected];
                        if (n != wantBytes || memcmp(got.data(), want.data(), n)) {
                            printf("  depth %d frame %d: device %s packet differs "
                                   "(%d vs %d bytes)\n", depth, collected,
                                   pass == 0 ? "packed" : "planar", n, wantBytes);
                            ok = false;
                            break;
                        }
                        collected++;
                    }
                }

                // Decode the packed output, then the planar one, then each of
                // them again straight into CUDA memory.
                for (int pass = 0; pass < 4 && ok; pass++) {
                    if (pass >= 2 && !devOut[0]) break;
                    submitted = collected = 0;
                    while (ok && collected < kFrames) {
                        if (submitted < kFrames && vmx_cuda_decode_in_flight(pd) < depth) {
                            int st = 0;
                            if (pass == 0) {
                                st = vmx_cuda_decode_submit_packed(
                                    pd, refPacket[submitted].data(), refBytes[submitted],
                                    outFmt, image.data(), (int)outStride);
                            } else if (pass == 3) {
                                st = vmx_cuda_decode_submit_to_device(
                                    pd, refPacket[submitted].data(), refBytes[submitted],
                                    outFmt, devImage[submitted], (int)outStride);
                            } else {
                                uint8_t* base = pass == 1 ? planes.data() : devOut[submitted];
                                uint8_t* dp[4] = { base, nullptr, nullptr, nullptr };
                                size_t off = (size_t)planeStride[0] * h;
                                dp[1] = base + off; off += (size_t)planeStride[1] * h;
                                dp[2] = base + off; off += (size_t)planeStride[2] * h;
                                dp[3] = cs.planes == 4 ? base + off : nullptr;
                                st = pass == 1
                                         ? vmx_cuda_decode_submit_to_planes(
                                               pd, refPacket[submitted].data(),
                                               refBytes[submitted], 1, dp, planeStride, 0)
                                         : vmx_cuda_decode_submit_planes_to_device(
                                               pd, refPacket[submitted].data(),
                                               refBytes[submitted], 1, dp, planeStride, 0);
                            }
                            if (st) { ok = false; break; }
                            submitted++;
                            continue;
                        }
                        if (vmx_cuda_decode_retrieve(pd)) { ok = false; break; }
                        if (pass >= 2) {
                            // Each frame has its own device destination, so
                            // every one of them is compared.
#ifdef VMXCUDA_TESTS_DEVICE
                            const size_t n = pass == 2 ? planeBytes : outStride * h;
                            const uint8_t* src = pass == 2 ? devOut[collected]
                                                           : devImage[collected];
                            const std::vector<uint8_t>& want =
                                pass == 2 ? refPlanes[collected] : refImage[collected];
                            std::vector<uint8_t> back(n, 0);
                            if (cudaMemcpy(back.data(), src, n, cudaMemcpyDeviceToHost) !=
                                    cudaSuccess ||
                                memcmp(back.data(), want.data(), n)) {
                                printf("  depth %d frame %d: device %s output differs\n",
                                       depth, collected, pass == 2 ? "planar" : "packed");
                                ok = false;
                            }
#endif
                            collected++;
                            continue;
                        }
                        // Only the last frame out of the queue is still in the
                        // destination, so that is the one compared; every
                        // frame gets its turn as the last one across depths.
                        collected++;
                        if (collected == kFrames) {
                            const std::vector<uint8_t>& want =
                                pass == 0 ? refImage[kFrames - 1] : refPlanes[kFrames - 1];
                            const std::vector<uint8_t>& have = pass == 0 ? image : planes;
                            if (memcmp(have.data(), want.data(), want.size())) {
                                printf("  depth %d %s output differs\n", depth,
                                       pass == 0 ? "packed" : "planar");
                                ok = false;
                            }
                        }
                    }
                }

                // The queue's own contract.
                if (ok) {
                    int n = 0;
                    if (vmx_cuda_encode_retrieve(pe, got.data(), (int)got.size(), &n) !=
                        VMXCUDA_ERR_QUEUE_EMPTY) {
                        printf("  depth %d: retrieve on an empty queue was not rejected\n", depth);
                        ok = false;
                    }
                    for (int i = 0; ok && i < depth; i++)
                        if (vmx_cuda_encode_submit_packed(pe, fmtId, input[0].data(), stride, 0))
                            ok = false;
                    if (ok && vmx_cuda_encode_submit_packed(pe, fmtId, input[0].data(), stride,
                                                            0) != VMXCUDA_ERR_QUEUE_FULL) {
                        printf("  depth %d: submit past the depth was not rejected\n", depth);
                        ok = false;
                    }
                    if (ok && vmx_cuda_save(pe, got.data(), (int)got.size()) != 0 &&
                        vmx_cuda_encode_uyvy(pe, input[0].data(), stride, 0) !=
                            VMXCUDA_ERR_QUEUE_FULL) {
                        printf("  depth %d: a synchronous call during flight was allowed\n",
                               depth);
                        ok = false;
                    }
                    while (vmx_cuda_encode_in_flight(pe))
                        if (vmx_cuda_encode_retrieve(pe, got.data(), (int)got.size(), &n))
                            break;
                }
                vmx_cuda_destroy(pe);
                vmx_cuda_destroy(pd);
            }
#ifdef VMXCUDA_TESTS_DEVICE
            for (int i = 0; i < kFrames; i++) {
                cudaFree(devInput[i]);
                cudaFree(devPlanar[i]);
                cudaFree(devOut[i]);
                cudaFree(devImage[i]);
            }
#endif
            printf("  %4dx%-4d %-5s: %s (host%s input and output)\n", w, h, cs.fmt,
                   ok ? "identical" : "DIFFERS", devInput[0] ? " and device" : "");
            if (!ok) failures++;
            vmx_cuda_destroy(enc);
            vmx_cuda_destroy(dec);
        }

        // 4:2:0 input. The synchronous entry points are the reference; the
        // queue takes the same image either from the host or from CUDA memory,
        // with one pointer for planes that follow one another.
        for (int which = 0; which < 2; which++) {
            const int w = 1920, h = 1080;
            const int fmtId = which == 0 ? VMXCUDA_FMT_NV12 : VMXCUDA_FMT_YV12;
            const char* name = which == 0 ? "nv12" : "yv12";
            const size_t yBytes = (size_t)w * h, cBytes = yBytes / 4;
            const size_t total = yBytes + 2 * cBytes;
            const int kF = 5;
            std::vector<std::vector<uint8_t>> in(kF), refPacket(kF);
            std::vector<int> refBytes(kF, 0);
            VMXCUDA* enc = vmx_cuda_create_ex(w, h, 0, VMXCUDA_COLORSPACE_BT709, 3);
            if (!enc) { printf("create failed\n"); return 1; }
            vmx_cuda_set_backend(enc, VMXCUDA_BACKEND_CUDA);
            vmx_cuda_set_quality(enc, 80);
            fixQuality(enc);
            bool ok = true;
            for (int i = 0; i < kF; i++) {
                in[i].assign(total, 0);
                for (size_t at = 0; at < total; at++)
                    in[i][at] = (uint8_t)(at * 7 + at / w * 3 + i * 29);
                const uint8_t* y = in[i].data();
                const uint8_t* u = y + yBytes;
                const uint8_t* v = u + cBytes;
                const int st = which == 0 ? vmx_cuda_encode_nv12(enc, y, w, u, w, 0)
                                          : vmx_cuda_encode_yv12(enc, y, w, u, w / 2, v,
                                                                 w / 2, 0);
                if (st != VMXCUDA_OK) { printf("  %s: reference encode failed\n", name); return 1; }
                refPacket[i].assign((size_t)w * h * 4 + 65536, 0);
                refBytes[i] = vmx_cuda_save(enc, refPacket[i].data(), (int)refPacket[i].size());
                if (refBytes[i] <= 0) return 1;
            }
            // One buffer per frame: with frames in flight the device is still
            // reading the one submitted before, so a single buffer refilled
            // per submit would be overwritten under it.
            std::vector<uint8_t*> dev(kF, nullptr);
#ifdef VMXCUDA_TESTS_DEVICE
            for (int i = 0; i < kF; i++) {
                if (cudaMalloc((void**)&dev[i], total) != cudaSuccess ||
                    cudaMemcpy(dev[i], in[i].data(), total, cudaMemcpyHostToDevice) !=
                        cudaSuccess) {
                    dev[i] = nullptr;
                    break;
                }
            }
#endif
            for (int depth = 1; depth <= 3 && ok; depth++) {
                VMXCUDA* pe = vmx_cuda_create_ex(w, h, 0, VMXCUDA_COLORSPACE_BT709, 3);
                if (!pe) { printf("create failed\n"); return 1; }
                vmx_cuda_set_backend(pe, VMXCUDA_BACKEND_CUDA);
                vmx_cuda_set_quality(pe, 80);
                fixQuality(pe);
                if (vmx_cuda_set_queue_depth(pe, depth)) { ok = false; }
                std::vector<uint8_t> got((size_t)w * h * 4 + 65536);
                for (int pass = 0; pass < 2 && ok; pass++) {
                    if (pass == 1 && !dev[kF - 1]) break;
                    int submitted = 0, collected = 0;
                    while (ok && collected < kF) {
                        if (submitted < kF && vmx_cuda_encode_in_flight(pe) < depth) {
                            int st;
                            if (pass == 0) {
                                st = vmx_cuda_encode_submit_packed(pe, fmtId,
                                                                   in[submitted].data(), w, 0);
                            } else {
                                const uint8_t* dp[4] = { dev[submitted], nullptr, nullptr,
                                                         nullptr };
                                const int ds[4] = { w, 0, 0, 0 };
                                st = vmx_cuda_encode_submit_device(pe, fmtId, dp, ds, 0,
                                                                   nullptr);
                            }
                            if (st) {
                                printf("  %s: submit failed (%d)\n", name, st);
                                ok = false;
                                break;
                            }
                            submitted++;
                            continue;
                        }
                        int n = 0;
                        if (vmx_cuda_encode_retrieve(pe, got.data(), (int)got.size(), &n)) {
                            ok = false;
                            break;
                        }
                        if (n != refBytes[collected] ||
                            memcmp(got.data(), refPacket[collected].data(), n)) {
                            printf("  %s depth %d frame %d: %s packet differs "
                                   "(%d vs %d bytes)\n", name, depth, collected,
                                   pass == 0 ? "host" : "device", n, refBytes[collected]);
                            ok = false;
                            break;
                        }
                        collected++;
                    }
                }
                vmx_cuda_destroy(pe);
            }
            const bool hadDevice = dev[kF - 1] != nullptr;
#ifdef VMXCUDA_TESTS_DEVICE
            for (int i = 0; i < kF; i++) cudaFree(dev[i]);
#endif
            printf("  %4dx%-4d %-5s: %s (host%s input)\n", w, h, name,
                   ok ? "identical" : "DIFFERS", hadDevice ? " and device" : "");
            if (!ok) failures++;
            vmx_cuda_destroy(enc);
        }
    }

#ifdef VMXCUDA_TESTS_DEVICE
    if (cmd == "device" && devices) {
        using Clock = std::chrono::steady_clock;
        // What the encode costs when the frame is already in CUDA memory,
        // against the same encode given the same frame on the host. Both run
        // the same kernels on the same bytes at the same quality: the only
        // difference is the upload.
        printf("== encode from device memory ==\n");
        struct DCase { int w, h; const char* name; int packed; int planes; int bytes; };
        const DCase cases[] = {
            { 1920, 1080, "uyvy",   VMXCUDA_FMT_UYVY, 3, 0 },
            { 1920, 1080, "bgra",   VMXCUDA_FMT_BGRA, 4, 0 },
            { 1920, 1080, "422p",  -1,                3, 1 },
            { 1920, 1080, "422pa", -1,                4, 1 },
            { 1920, 1080, "422p10",-1,                3, 2 },
            { 3840, 2160, "uyvy",   VMXCUDA_FMT_UYVY, 3, 0 },
            { 3840, 2160, "bgra",   VMXCUDA_FMT_BGRA, 4, 0 },
            { 3840, 2160, "422p",  -1,                3, 1 },
            { 3840, 2160, "422pa", -1,                4, 1 },
            { 3840, 2160, "422p10",-1,                3, 2 },
        };
        const int depth = 3, kRing = 8;
        for (const DCase& cs : cases) {
            const int w = cs.w, h = cs.h;
            const int frames = w > 2000 ? 120 : 300;
            const int planeStride[4] = { w * cs.bytes, w / 2 * cs.bytes, w / 2 * cs.bytes,
                                         cs.planes == 4 ? w * cs.bytes : 0 };
            size_t bytes = 0;
            if (cs.packed >= 0) {
                bytes = (size_t)w * h * (cs.packed == VMXCUDA_FMT_BGRA ? 4 : 2);
                if (cs.planes == 4 && cs.packed == VMXCUDA_FMT_UYVY) bytes += (size_t)w * h;
            } else {
                for (int p = 0; p < cs.planes; p++) bytes += (size_t)planeStride[p] * h;
            }

            std::vector<std::vector<uint8_t>> in(kRing);
            std::vector<uint8_t*> dev(kRing, nullptr);
            bool ok = true;
            for (int i = 0; i < kRing; i++) {
                in[i].assign(bytes, 0);
                if (cs.packed >= 0) {
                    std::vector<uint8_t> bgra;
                    int stride = 0;
                    std::vector<uint8_t> conv;
                    fillBGRA(bgra, w, h, i * 7 + 1);
                    toFormat(bgra, w, h, cs.packed == VMXCUDA_FMT_BGRA ? "bgra" : "uyvy",
                             conv, stride);
                    memcpy(in[i].data(), conv.data(), std::min(bytes, conv.size()));
                } else {
                    for (size_t at = 0; at < bytes; at++)
                        in[i][at] = (uint8_t)(at * 3 + at / w * 5 + i * 11);
                }
                if (cudaMalloc((void**)&dev[i], bytes) != cudaSuccess ||
                    cudaMemcpy(dev[i], in[i].data(), bytes, cudaMemcpyHostToDevice) !=
                        cudaSuccess) {
                    ok = false;
                }
            }
            if (!ok) { printf("  %4dx%-4d %-6s: device upload failed\n", w, h, cs.name); continue; }

            double fps[2] = { 0, 0 };
            long long total[2] = { 0, 0 };
            for (int pass = 0; pass < 2 && ok; pass++) {
                VMXCUDA* enc = vmx_cuda_create_ex(w, h, 0, VMXCUDA_COLORSPACE_BT709,
                                                  cs.planes);
                if (!enc) { printf("create failed\n"); return 1; }
                vmx_cuda_set_backend(enc, VMXCUDA_BACKEND_CUDA);
                vmx_cuda_set_quality(enc, 80);
                fixQuality(enc);
                if (vmx_cuda_set_queue_depth(enc, depth)) { ok = false; }
                std::vector<uint8_t> got((size_t)w * h * 4 + 65536);
                // One pass to warm the slots, then the measured run.
                for (int warm = 0; ok && warm < 2; warm++) {
                    const int n = warm ? frames : depth * 2;
                    const Clock::time_point t0 = Clock::now();
                    long long sum = 0;
                    int submitted = 0, collected = 0;
                    while (ok && collected < n) {
                        if (submitted < n && vmx_cuda_encode_in_flight(enc) < depth) {
                            const int i = submitted % kRing;
                            int st;
                            if (cs.packed >= 0) {
                                const int stride = (int)(bytes / h);
                                if (pass == 0) {
                                    st = vmx_cuda_encode_submit_packed(enc, cs.packed,
                                                                       in[i].data(), stride, 0);
                                } else {
                                    const uint8_t* dp[4] = { dev[i], nullptr, nullptr, nullptr };
                                    const int ds[4] = { stride, 0, 0, 0 };
                                    st = vmx_cuda_encode_submit_device(enc, cs.packed, dp, ds,
                                                                       0, nullptr);
                                }
                            } else {
                                const uint8_t* sp[4] = { nullptr, nullptr, nullptr, nullptr };
                                size_t at = 0;
                                for (int pl = 0; pl < cs.planes; pl++) {
                                    sp[pl] = (pass == 0 ? in[i].data() : dev[i]) + at;
                                    at += (size_t)planeStride[pl] * h;
                                }
                                st = pass == 0
                                         ? vmx_cuda_encode_submit_planes(enc, cs.bytes, sp,
                                                                         planeStride, 0)
                                         : vmx_cuda_encode_submit_device_planes(
                                               enc, cs.bytes, sp, planeStride, 0, nullptr);
                            }
                            if (st) { printf("  submit failed (%d)\n", st); ok = false; break; }
                            submitted++;
                            continue;
                        }
                        int got_n = 0;
                        if (vmx_cuda_encode_retrieve(enc, got.data(), (int)got.size(),
                                                     &got_n)) { ok = false; break; }
                        sum += got_n;
                        collected++;
                    }
                    if (warm && ok) {
                        const double ms = std::chrono::duration<double, std::milli>(
                                              Clock::now() - t0).count();
                        fps[pass] = n * 1000.0 / ms;
                        total[pass] = sum;
                    }
                }
                vmx_cuda_destroy(enc);
            }
            for (int i = 0; i < kRing; i++) cudaFree(dev[i]);
            if (!ok) { printf("  %4dx%-4d %-6s: failed\n", w, h, cs.name); failures++; continue; }
            printf("  %4dx%-4d %-6s: host %7.1f fps   device %7.1f fps   %+6.1f%%%s\n",
                   w, h, cs.name, fps[0], fps[1],
                   (fps[1] / fps[0] - 1.0) * 100.0,
                   total[0] == total[1] ? "" : "   BYTES DIFFER");
        }

        // The decode side of the same question: the planes written into the
        // caller's memory, on the host and in CUDA memory.
        printf("== decode into device memory ==\n");
        struct OCase { int w, h; const char* name; int planes; int bytes; };
        const OCase outs[] = {
            { 1920, 1080, "422p",   3, 1 },
            { 1920, 1080, "422pa",  4, 1 },
            { 1920, 1080, "422p10", 3, 2 },
            { 3840, 2160, "422p",   3, 1 },
            { 3840, 2160, "422pa",  4, 1 },
            { 3840, 2160, "422p10", 3, 2 },
        };
        const char* onlyCase = getenv("VMXCUDA_BENCH_CASE");
        for (const OCase& cs : outs) {
            const int w = cs.w, h = cs.h;
            if (onlyCase && strcmp(onlyCase, cs.name)) continue;
            const int frames = w > 2000 ? 120 : 300;
            const int planeStride[4] = { w * cs.bytes, w / 2 * cs.bytes, w / 2 * cs.bytes,
                                         cs.planes == 4 ? w * cs.bytes : 0 };
            const int clamp = cs.bytes == 2 ? 1023 : 0;
            size_t planeBytes = 0;
            for (int p = 0; p < cs.planes; p++) planeBytes += (size_t)planeStride[p] * h;

            // One packet to decode over and over, and one destination per
            // frame in flight: the decode writes these on the slot's own
            // stream, so a shared one would be raced for.
            VMXCUDA* enc = vmx_cuda_create_ex(w, h, 0, VMXCUDA_COLORSPACE_BT709, cs.planes);
            if (!enc) { printf("create failed\n"); return 1; }
            vmx_cuda_set_backend(enc, VMXCUDA_BACKEND_CUDA);
            vmx_cuda_set_quality(enc, 80);
            std::vector<uint8_t> bgra, input, packet((size_t)w * h * 4 + 65536);
            int stride = 0;
            fillBGRA(bgra, w, h, 1);
            toFormat(bgra, w, h, cs.planes == 4 ? "uyva" : "uyvy", input, stride);
            if (encodeWith(enc, VMXCUDA_BACKEND_CUDA, cs.planes == 4 ? "uyva" : "uyvy",
                           input, stride, w, h))
                return 1;
            const int packetBytes = vmx_cuda_save(enc, packet.data(), (int)packet.size());
            vmx_cuda_destroy(enc);
            if (packetBytes <= 0) { printf("  reference encode failed\n"); return 1; }

            // VMXCUDA_BENCH_DEPTH overrides the queue depth, to tell a
            // concurrency effect from a per-frame one.
            const char* depthEnv = getenv("VMXCUDA_BENCH_DEPTH");
            const int depth = depthEnv ? atoi(depthEnv) : 3;
            std::vector<uint8_t*> dev(depth, nullptr);
            bool ok = true;
            for (int i = 0; i < depth; i++)
                if (cudaMalloc((void**)&dev[i], planeBytes) != cudaSuccess) ok = false;
            if (!ok) { printf("  %4dx%-4d %-6s: device alloc failed\n", w, h, cs.name); continue; }

            // VMXCUDA_BENCH_PASS runs one side only, so a profiler sees just
            // that one.
            const char* passEnv = getenv("VMXCUDA_BENCH_PASS");
            const int onlyPass = passEnv ? atoi(passEnv) : -1;
            double fps[2] = { 0, 0 };
            for (int pass = 0; pass < 2 && ok; pass++) {
                if (onlyPass >= 0 && pass != onlyPass) continue;
                VMXCUDA* dec = vmx_cuda_create_ex(w, h, 0, VMXCUDA_COLORSPACE_BT709,
                                                  cs.planes);
                if (!dec) { printf("create failed\n"); return 1; }
                vmx_cuda_set_backend(dec, VMXCUDA_BACKEND_CUDA);
                vmx_cuda_set_high_depth(dec, cs.bytes == 2);
                if (vmx_cuda_set_queue_depth(dec, depth)) ok = false;
                std::vector<std::vector<uint8_t>> host(depth);
                for (int i = 0; i < depth; i++) host[i].assign(planeBytes, 0);
                for (int warm = 0; ok && warm < 2; warm++) {
                    const int n = warm ? frames : depth * 2;
                    const Clock::time_point t0 = Clock::now();
                    int submitted = 0, collected = 0;
                    while (ok && collected < n) {
                        if (submitted < n && vmx_cuda_decode_in_flight(dec) < depth) {
                            const int i = submitted % depth;
                            uint8_t* base = pass == 0 ? host[i].data() : dev[i];
                            uint8_t* dp[4] = { nullptr, nullptr, nullptr, nullptr };
                            size_t off = 0;
                            for (int pl = 0; pl < cs.planes; pl++) {
                                dp[pl] = base + off;
                                off += (size_t)planeStride[pl] * h;
                            }
                            const int st =
                                pass == 0
                                    ? vmx_cuda_decode_submit_to_planes(
                                          dec, packet.data(), packetBytes, cs.bytes, dp,
                                          planeStride, clamp)
                                    : vmx_cuda_decode_submit_planes_to_device(
                                          dec, packet.data(), packetBytes, cs.bytes, dp,
                                          planeStride, clamp);
                            if (st) { printf("  submit failed (%d)\n", st); ok = false; break; }
                            submitted++;
                            continue;
                        }
                        if (vmx_cuda_decode_retrieve(dec)) { ok = false; break; }
                        collected++;
                    }
                    if (warm && ok)
                        fps[pass] = n * 1000.0 /
                                    std::chrono::duration<double, std::milli>(
                                        Clock::now() - t0).count();
                }
                vmx_cuda_destroy(dec);
            }
            for (int i = 0; i < depth; i++) cudaFree(dev[i]);
            if (!ok) { printf("  %4dx%-4d %-6s: failed\n", w, h, cs.name); failures++; continue; }
            printf("  %4dx%-4d %-6s: host %7.1f fps   device %7.1f fps   %+6.1f%%\n",
                   w, h, cs.name, fps[0], fps[1], (fps[1] / fps[0] - 1.0) * 100.0);
        }
    }

#endif
    if (cmd == "device" && !devices) {
        fprintf(stderr, "no CUDA device\n");
        return 1;
    }

    if (cmd == "bench" || cmd == "all") {
#ifdef VMXCUDA_BENCH_LIBVMX
        if (benchmark()) return 1;
#else
        fprintf(stderr, "device-output benchmark requires CUDA, VMXCUDA_LIBVMX_INCLUDE and VMXCUDA_LIBVMX_LIBRARY\n");
        if (cmd == "bench") return 1;
#endif
    }

    return failures ? 1 : 0;
}

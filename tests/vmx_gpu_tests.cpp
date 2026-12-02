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
#ifdef VMXCUDA_BENCH_LIBVMX
#include "vmxcodec.h"
#include <cuda_runtime_api.h>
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
            printf("  %4dx%-4d planar: bytes %s, decoded planes %s\n", w, h,
                   sameBytes ? "identical" : "DIFFERS", samePlanes ? "identical" : "DIFFERS");
            if (!sameBytes || !samePlanes) failures++;
            vmx_cuda_destroy(d1); vmx_cuda_destroy(d2);
            vmx_cuda_destroy(ref); vmx_cuda_destroy(gpu);
        }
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

/*
 * vmxcli -- encode, decode, round-trip and benchmark VMX1 frames.
 *
 *   vmxcli roundtrip --width 1920 --height 1080 --quality 80 --pattern 2
 *   vmxcli encode --width 1920 --height 1080 --fmt bgra --in in.raw --out f.vmx
 *   vmxcli decode --width 1920 --height 1080 --fmt bgra --in f.vmx --out out.raw
 *   vmxcli bench --width 3840 --height 2160 --frames 60
 *   vmxcli bench --width 1920 --height 1080 --frames 300 --depth 3
 */
#include "nvvmx.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>

namespace {

struct Args {
    int width = 1920, height = 1080;
    int quality = 80;
    int profile = VMXCUDA_PROFILE_DEFAULT;
    int colorspace = VMXCUDA_COLORSPACE_BT709;
    int pattern = 2;
    int frames = 30;
    int backend = VMXCUDA_BACKEND_AUTO;
    int planes = 4;
    int depth = 0;              // 0: one frame at a time; >0: frames in flight
    std::string in, out, fmt = "bgra";
};

const char* get(int argc, char** argv, const char* k, const char* d = nullptr)
{
    for (int i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], k)) return argv[i + 1];
    return d;
}

bool has(int argc, char** argv, const char* k)
{
    for (int i = 2; i < argc; i++) if (!strcmp(argv[i], k)) return true;
    return false;
}

Args parse(int argc, char** argv)
{
    Args a;
    a.width = atoi(get(argc, argv, "--width", "1920"));
    a.height = atoi(get(argc, argv, "--height", "1080"));
    a.quality = atoi(get(argc, argv, "--quality", "80"));
    a.profile = atoi(get(argc, argv, "--profile", "0"));
    a.colorspace = atoi(get(argc, argv, "--colorspace", "709"));
    a.pattern = atoi(get(argc, argv, "--pattern", "2"));
    a.frames = atoi(get(argc, argv, "--frames", "30"));
    if (const char* b = get(argc, argv, "--backend")) {
        if (!strcmp(b, "cpu")) a.backend = VMXCUDA_BACKEND_CPU;
        else if (!strcmp(b, "cuda")) a.backend = VMXCUDA_BACKEND_CUDA;
        else if (strcmp(b, "auto")) { fprintf(stderr, "unknown backend %s\n", b); exit(2); }
    }
    a.planes = atoi(get(argc, argv, "--planes", "4"));
    a.depth = atoi(get(argc, argv, "--depth", "0"));
    if (const char* v = get(argc, argv, "--in")) a.in = v;
    if (const char* v = get(argc, argv, "--out")) a.out = v;
    if (const char* v = get(argc, argv, "--fmt")) a.fmt = v;
    return a;
}

int fmtId(const std::string& f)
{
    if (f == "bgra") return VMXCUDA_FMT_BGRA;
    if (f == "bgrx") return VMXCUDA_FMT_BGRX;
    if (f == "uyvy") return VMXCUDA_FMT_UYVY;
    if (f == "uyva") return VMXCUDA_FMT_UYVA;
    if (f == "yuy2") return VMXCUDA_FMT_YUY2;
    if (f == "p216") return VMXCUDA_FMT_P216;
    if (f == "pa16") return VMXCUDA_FMT_PA16;
    return -1;
}

void fill(std::vector<uint8_t>& img, int w, int h, int stride, int kind, int frame)
{
    for (int y = 0; y < h; y++) {
        uint8_t* row = img.data() + (size_t)y * stride;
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
            row[x * 4 + 3] = (uint8_t)(x + y + frame);
        }
    }
}

double psnr(const uint8_t* a, const uint8_t* b, int w, int h, int stride)
{
    double sum = 0;
    size_t n = 0;
    for (int y = 0; y < h; y++) {
        const uint8_t* ra = a + (size_t)y * stride;
        const uint8_t* rb = b + (size_t)y * stride;
        for (int x = 0; x < w; x++) {
            for (int c = 0; c < 4; c++) {
                double d = (double)ra[x * 4 + c] - (double)rb[x * 4 + c];
                sum += d * d;
                n++;
            }
        }
    }
    if (sum == 0) return 99.0;
    double mse = sum / (double)n;
    return 10.0 * log10(255.0 * 255.0 / mse);
}

int encodeOne(VMXCUDA* enc, const std::vector<uint8_t>& img, int stride, int w, int h, int fmt,
              std::vector<uint8_t>& bs)
{
    int e;
    switch (fmt) {
    case VMXCUDA_FMT_BGRA: e = vmx_cuda_encode_bgra(enc, img.data(), stride, 0); break;
    case VMXCUDA_FMT_BGRX: e = vmx_cuda_encode_bgrx(enc, img.data(), stride, 0); break;
    case VMXCUDA_FMT_UYVY: e = vmx_cuda_encode_uyvy(enc, img.data(), stride, 0); break;
    case VMXCUDA_FMT_YUY2: e = vmx_cuda_encode_yuy2(enc, img.data(), stride, 0); break;
    case VMXCUDA_FMT_P216: e = vmx_cuda_encode_p216(enc, img.data(), stride, 0); break;
    case VMXCUDA_FMT_PA16: e = vmx_cuda_encode_pa16(enc, img.data(), stride, 0); break;
    default: (void)w; (void)h; return VMXCUDA_ERR_NOT_IMPLEMENTED;
    }
    if (e) return e;
    bs.resize((size_t)w * h * 4 + 4096);
    int n = vmx_cuda_save(enc, bs.data(), (int)bs.size());
    bs.resize((size_t)n);
    return n ? 0 : VMXCUDA_ERR_BUFFER_OVERFLOW;
}

int decodeOne(VMXCUDA* dec, const std::vector<uint8_t>& bs, std::vector<uint8_t>& img,
              int stride, int w, int h, int fmt)
{
    int e = vmx_cuda_load(dec, bs.data(), (int)bs.size());
    if (e) return e;
    img.assign((size_t)stride * h, 0);
    switch (fmt) {
    case VMXCUDA_FMT_BGRA: return vmx_cuda_decode_bgra(dec, img.data(), stride);
    case VMXCUDA_FMT_BGRX: return vmx_cuda_decode_bgrx(dec, img.data(), stride);
    case VMXCUDA_FMT_UYVY: return vmx_cuda_decode_uyvy(dec, img.data(), stride);
    case VMXCUDA_FMT_YUY2: return vmx_cuda_decode_yuy2(dec, img.data(), stride);
    case VMXCUDA_FMT_P216: return vmx_cuda_decode_p216(dec, img.data(), stride);
    case VMXCUDA_FMT_PA16: return vmx_cuda_decode_pa16(dec, img.data(), stride);
    default: return VMXCUDA_ERR_NOT_IMPLEMENTED;
    }
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        fprintf(stderr,
                "usage: vmxcli <roundtrip|encode|decode|bench> [options]\n"
                "  --width --height --quality --profile --fmt --in --out --frames\n"
                "  --backend auto|cpu|cuda --planes 3|4 --pattern 0..3\n");
        return 2;
    }
    std::string cmd = argv[1];
    Args a = parse(argc, argv);
    int fid = fmtId(a.fmt);
    if (fid < 0) { fprintf(stderr, "unknown --fmt %s\n", a.fmt.c_str()); return 2; }
    int stride = a.width * 4;

    if (cmd == "encode") {
        if (a.in.empty() || a.out.empty()) { fprintf(stderr, "--in/--out required\n"); return 2; }
        FILE* f = fopen(a.in.c_str(), "rb");
        if (!f) { perror("open in"); return 1; }
        std::vector<uint8_t> img((size_t)stride * a.height);
        if (fread(img.data(), 1, img.size(), f) != img.size()) { fprintf(stderr, "short read\n"); return 1; }
        fclose(f);
        VMXCUDA* enc = vmx_cuda_create_ex(a.width, a.height, a.profile, a.colorspace, a.planes);
        if (!enc) { fprintf(stderr, "create failed\n"); return 1; }
        vmx_cuda_set_backend(enc, a.backend);
        vmx_cuda_set_quality(enc, a.quality);
        std::vector<uint8_t> bs;
        if (encodeOne(enc, img, stride, a.width, a.height, fid, bs)) { fprintf(stderr, "encode failed\n"); return 1; }
        f = fopen(a.out.c_str(), "wb");
        fwrite(bs.data(), 1, bs.size(), f);
        fclose(f);
        printf("{\"bytes\":%zu,\"quality\":%d,\"backend\":\"%s\"}\n", bs.size(),
               vmx_cuda_get_quality(enc), vmx_cuda_backend_name(vmx_cuda_get_backend(enc)));
        vmx_cuda_destroy(enc);
        return 0;
    }

    if (cmd == "decode") {
        if (a.in.empty() || a.out.empty()) { fprintf(stderr, "--in/--out required\n"); return 2; }
        FILE* f = fopen(a.in.c_str(), "rb");
        if (!f) { perror("open in"); return 1; }
        fseek(f, 0, SEEK_END);
        long n = ftell(f);
        fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> bs((size_t)n);
        if (fread(bs.data(), 1, bs.size(), f) != bs.size()) { fprintf(stderr, "short read\n"); return 1; }
        fclose(f);
        VMXCUDA* dec = vmx_cuda_create_ex(a.width, a.height, a.profile, a.colorspace, a.planes);
        if (!dec) { fprintf(stderr, "create failed\n"); return 1; }
        vmx_cuda_set_backend(dec, a.backend);
        std::vector<uint8_t> img;
        int e = decodeOne(dec, bs, img, stride, a.width, a.height, fid);
        if (e) { fprintf(stderr, "decode failed: %d\n", e); return 1; }
        f = fopen(a.out.c_str(), "wb");
        fwrite(img.data(), 1, img.size(), f);
        fclose(f);
        vmx_cuda_destroy(dec);
        return 0;
    }

    if (cmd == "roundtrip") {
        VMXCUDA* enc = vmx_cuda_create_ex(a.width, a.height, a.profile, a.colorspace, a.planes);
        VMXCUDA* dec = vmx_cuda_create_ex(a.width, a.height, a.profile, a.colorspace, a.planes);
        if (!enc || !dec) { fprintf(stderr, "create failed\n"); return 1; }
        vmx_cuda_set_backend(enc, a.backend);
        vmx_cuda_set_backend(dec, a.backend);
        vmx_cuda_set_quality(enc, a.quality);

        std::vector<uint8_t> img((size_t)stride * a.height), out;
        fill(img, a.width, a.height, stride, a.pattern, 0);
        std::vector<uint8_t> bs;
        if (int e = encodeOne(enc, img, stride, a.width, a.height, fid, bs)) {
            fprintf(stderr, "encode failed %d\n", e); return 1;
        }
        if (int e = decodeOne(dec, bs, out, stride, a.width, a.height, fid)) {
            fprintf(stderr, "decode failed %d\n", e); return 1;
        }
        double p = psnr(img.data(), out.data(), a.width, a.height, stride);
        int fmin, fmax, minq, dcshift;
        vmx_cuda_get_encoding_parameters(enc, &fmin, &fmax, &minq, &dcshift);
        printf("{\"width\":%d,\"height\":%d,\"quality\":%d,\"actual_quality\":%d,"
               "\"bytes\":%zu,\"dcshift\":%d,\"slices\":%d,\"target_min\":%d,"
               "\"target_max\":%d,\"psnr\":%.4f,\"backend\":\"%s\"}\n",
               a.width, a.height, a.quality, vmx_cuda_get_quality(enc), bs.size(),
               dcshift, (a.height + 15) / 16, fmin, fmax, p,
               vmx_cuda_backend_name(vmx_cuda_get_backend(enc)));
        vmx_cuda_destroy(dec);
        vmx_cuda_destroy(enc);
        return 0;
    }

    if (cmd == "bench") {
        // Throughput of one frame at a time against frames in flight. Both
        // measure exactly the same work: quality is pinned (the profile's rate
        // control would otherwise move it, and with frames in flight it reacts
        // a queue's length later), and both cycle the same small ring of
        // source frames, since a frame per frame would need a frame's memory
        // per frame and the content decides the compressed size.
        VMXCUDA* enc = vmx_cuda_create_ex(a.width, a.height, a.profile, a.colorspace, a.planes);
        VMXCUDA* dec = vmx_cuda_create_ex(a.width, a.height, a.profile, a.colorspace, a.planes);
        if (!enc || !dec) { fprintf(stderr, "create failed\n"); return 1; }
        if (vmx_cuda_set_backend(enc, a.backend) || vmx_cuda_set_backend(dec, a.backend)) {
            fprintf(stderr, "requested backend unavailable\n");
            return 1;
        }
        if (a.frames <= 0) { fprintf(stderr, "positive frame count required\n"); return 1; }
        vmx_cuda_set_quality(enc, a.quality);
        {
            int lo = 0, hi = 0, minQuality = 0, dcShift = 0;
            vmx_cuda_get_encoding_parameters(enc, &lo, &hi, &minQuality, &dcShift);
            vmx_cuda_set_encoding_parameters(enc, 0, 0, minQuality, dcShift);
        }
        if (a.depth > 0 && (vmx_cuda_set_queue_depth(enc, a.depth) ||
                            vmx_cuda_set_queue_depth(dec, a.depth))) {
            fprintf(stderr, "queue depth %d unavailable\n", a.depth);
            return 1;
        }

        const size_t planeBytes = (size_t)stride * a.height;
        const size_t buffers = fid == VMXCUDA_FMT_PA16 ? 3 : fid == VMXCUDA_FMT_P216 ? 2 : 1;
        const int ring = a.frames < 8 ? a.frames : 8;
        std::vector<std::vector<uint8_t>> inputs((size_t)ring);
        for (int i = 0; i < ring; i++) {
            inputs[(size_t)i].assign(planeBytes * buffers, 0);
            fill(inputs[(size_t)i], a.width, a.height, stride, a.pattern, i);
        }
        std::vector<uint8_t> out(planeBytes), packet(planeBytes * buffers + 65536);
        const int outFmt = fid == VMXCUDA_FMT_UYVY ? VMXCUDA_FMT_UYVY : VMXCUDA_FMT_BGRA;
        double encMs = 0, decMs = 0;
        size_t total = 0;

        if (a.depth > 0) {
            // Encode and decode run as separate pipelines so each figure is
            // its own. The packets come from a warm-up pass, outside the clock.
            std::vector<std::vector<uint8_t>> packets((size_t)ring);
            for (int i = 0; i < ring; i++) {
                int n = 0;
                if (vmx_cuda_encode_submit_packed(enc, fid, inputs[(size_t)i].data(), stride, 0) ||
                    vmx_cuda_encode_retrieve(enc, packet.data(), (int)packet.size(), &n) || !n) {
                    fprintf(stderr, "encode failed\n");
                    return 1;
                }
                packets[(size_t)i].assign(packet.begin(), packet.begin() + n);
            }
            for (int i = 0; i < a.frames; i++) total += packets[(size_t)(i % ring)].size();

            auto t0 = std::chrono::steady_clock::now();
            for (int submitted = 0, done = 0; done < a.frames; ) {
                if (submitted < a.frames && vmx_cuda_encode_in_flight(enc) < a.depth) {
                    if (vmx_cuda_encode_submit_packed(enc, fid,
                            inputs[(size_t)(submitted % ring)].data(), stride, 0)) return 1;
                    submitted++;
                    continue;
                }
                int n = 0;
                if (vmx_cuda_encode_retrieve(enc, packet.data(), (int)packet.size(), &n)) return 1;
                done++;
            }
            auto t1 = std::chrono::steady_clock::now();
            for (int submitted = 0, done = 0; done < a.frames; ) {
                if (submitted < a.frames && vmx_cuda_decode_in_flight(dec) < a.depth) {
                    const std::vector<uint8_t>& pk = packets[(size_t)(submitted % ring)];
                    if (vmx_cuda_decode_submit_packed(dec, pk.data(), (int)pk.size(), outFmt,
                                                      out.data(), stride)) return 1;
                    submitted++;
                    continue;
                }
                if (vmx_cuda_decode_retrieve(dec)) return 1;
                done++;
            }
            auto t2 = std::chrono::steady_clock::now();
            encMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            decMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
        } else {
            for (int i = 0; i < a.frames; i++) {
                const std::vector<uint8_t>& img = inputs[(size_t)(i % ring)];
                auto t0 = std::chrono::steady_clock::now();
                int n = 0;
                if (fid == VMXCUDA_FMT_UYVY) {
                    if (vmx_cuda_encode_uyvy(enc, img.data(), stride, 0)) return 1;
                    n = vmx_cuda_save(enc, packet.data(), (int)packet.size());
                } else {
                    std::vector<uint8_t> tmp;
                    int e = encodeOne(enc, img, stride, a.width, a.height, fid, tmp);
                    n = e ? 0 : (int)tmp.size();
                    if (n) memcpy(packet.data(), tmp.data(), (size_t)n);
                }
                auto t1 = std::chrono::steady_clock::now();
                if (!n) { fprintf(stderr, "encode failed\n"); return 1; }
                if (vmx_cuda_load(dec, packet.data(), n)) return 1;
                int status = outFmt == VMXCUDA_FMT_UYVY
                                 ? vmx_cuda_decode_uyvy(dec, out.data(), stride)
                                 : vmx_cuda_decode_bgra(dec, out.data(), stride);
                if (status) return 1;
                auto t2 = std::chrono::steady_clock::now();
                total += (size_t)n;
                encMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
                decMs += std::chrono::duration<double, std::milli>(t2 - t1).count();
            }
        }
        printf("{\"backend\":\"%s\",\"depth\":%d,\"ring\":%d,\"frames\":%d,\"enc_ms\":%.3f,"
               "\"dec_ms\":%.3f,\"enc_fps\":%.2f,\"dec_fps\":%.2f,\"mbps\":%.2f,\"bytes\":%zu}\n",
               vmx_cuda_backend_name(vmx_cuda_get_backend(enc)),
               a.depth > 0 ? a.depth : 1, ring, a.frames,
               encMs / a.frames, decMs / a.frames,
               1000.0 * a.frames / encMs, 1000.0 * a.frames / decMs,
               (total * 8.0 / 1e6) / (encMs / 1000.0), total);
        vmx_cuda_destroy(dec);
        vmx_cuda_destroy(enc);
        return 0;
    }

    fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 2;
}

/*
 * Public C API implementation.
 *
 * Every encode/decode entry point funnels into Codec, which owns the planar
 * frame and the per-slice bitstreams. The CUDA backend (when enabled) takes
 * over the transform and colour stages; see vmx_cuda_backend.h.
 */
#include "nvvmx.h"
#include "vmx_codec.h"
#include "vmx_cuda_backend.h"

#include <memory>

using namespace vmx;

struct VMXCUDA {
    std::unique_ptr<Codec> codec;
    std::unique_ptr<CudaBackend> cuda;
    int planes = 4;
    int backend = VMXCUDA_BACKEND_CPU;
    int lastFrameBytes = 0;
    int width = 0, height = 0;
    int tenBit = 0;
    int interlaced = 0;
};

namespace {

inline int toErr(Err e) { return (int)e; }

// Packed inputs use one host pointer; additional planes follow the first image.
Err convertPackedCuda(VMXCUDA* inst, int format, const uint8_t* src, int stride)
{
    Codec& c = *inst->codec;
    bool rgb = format == VMXCUDA_FMT_BGRA || format == VMXCUDA_FMT_BGRX;
    if (stride < c.width() * (rgb ? 4 : 2)) return ERR_INVALID_PARAMETERS;
    switch (format) {
    case VMXCUDA_FMT_BGRA:
    case VMXCUDA_FMT_BGRX:
        return inst->cuda->convert_bgra_to_planar(c, src, stride, format == VMXCUDA_FMT_BGRA && inst->planes == 4);
    case VMXCUDA_FMT_UYVA:
        if (stride % 2) return ERR_INVALID_PARAMETERS;
        [[fallthrough]];
    case VMXCUDA_FMT_UYVY:
        return inst->cuda->convert_uyvy_to_planar(c, src, stride, format == VMXCUDA_FMT_UYVA && inst->planes == 4);
    case VMXCUDA_FMT_YUY2:
        return inst->cuda->convert_yuy2_to_planar(c, src, stride);
    case VMXCUDA_FMT_PA16:
    case VMXCUDA_FMT_P216: {
        bool alpha = format == VMXCUDA_FMT_PA16 && inst->planes == 4;
        if (stride % 2) return ERR_INVALID_PARAMETERS;
        size_t planeBytes = (size_t)stride * c.height();
        const uint8_t* uv = src + planeBytes;
        return inst->cuda->convert_p216_to_planar(c, src, stride, uv, stride, alpha,
                                                  alpha ? uv + planeBytes : nullptr);
    }
    default:
        return ERR_NOT_IMPLEMENTED;
    }
}

// Widen or narrow the caller's planes on the host. Only the CPU backend needs
// this; the CUDA backend does the same work in a kernel.
void widen_planes_host(Codec& c, int bytesPerSample, const uint8_t* const* data,
                       const int* stride)
{
    for (int p = 0; p < c.plane_count(); p++) {
        if (!data[p]) continue;
        const int w = c.plane_width(p), h = c.plane_height(p);
        uint16_t* dst = c.plane_data(p);
        const int dstStride = c.plane_stride(p);
        for (int y = 0; y < h; y++) {
            uint16_t* d = dst + (size_t)y * dstStride;
            if (bytesPerSample == 1) {
                const uint8_t* s = data[p] + (size_t)y * stride[p];
                for (int x = 0; x < w; x++) d[x] = s[x];
            } else {
                const uint8_t* row = data[p] + (size_t)y * stride[p];
                const uint16_t* s = (const uint16_t*)row;
                for (int x = 0; x < w; x++) d[x] = s[x];
            }
        }
    }
}

void narrow_planes_host(Codec& c, int bytesPerSample, uint8_t* const* data,
                        const int* stride, int clampTo)
{
    const bool clamp = clampTo > 0 && clampTo < 65535;
    for (int p = 0; p < c.plane_count(); p++) {
        if (!data[p]) continue;
        const int w = c.plane_width(p), h = c.plane_height(p);
        const uint16_t* src = c.plane_data(p);
        const int srcStride = c.plane_stride(p);
        for (int y = 0; y < h; y++) {
            const uint16_t* s = src + (size_t)y * srcStride;
            if (bytesPerSample == 1) {
                uint8_t* d = data[p] + (size_t)y * stride[p];
                for (int x = 0; x < w; x++) {
                    int v = s[x];
                    d[x] = (uint8_t)(clamp && v > clampTo ? clampTo : v);
                }
            } else {
                uint16_t* d = (uint16_t*)(data[p] + (size_t)y * stride[p]);
                for (int x = 0; x < w; x++) {
                    int v = s[x];
                    d[x] = (uint16_t)(clamp && v > clampTo ? clampTo : v);
                }
            }
        }
    }
}

// Check the caller's plane table against the instance's geometry.
template <typename Sample>
int check_planes(Codec& c, int bytesPerSample, Sample* const* data, const int* stride)
{
    if (!data || !stride) return VMXCUDA_ERR_INVALID_PARAMETERS;
    if (bytesPerSample != 1 && bytesPerSample != 2) return VMXCUDA_ERR_INVALID_PARAMETERS;
    for (int p = 0; p < c.plane_count(); p++) {
        if (p == 3 && !data[3]) continue;   // alpha is optional
        if (!data[p]) return VMXCUDA_ERR_INVALID_PARAMETERS;
        if (stride[p] < c.plane_width(p) * bytesPerSample) return VMXCUDA_ERR_INVALID_PARAMETERS;
    }
    return VMXCUDA_OK;
}

// Common tail for every encoder: convert, transform, entropy code.
int finishEncode(VMXCUDA* inst, int interlaced)
{
    Err e;
    if (inst->cuda && inst->backend != VMXCUDA_BACKEND_CPU) {
        e = inst->cuda->transform_encode(*inst->codec);
    } else {
        e = inst->codec->encode_frame(interlaced);
    }
    if (e) return toErr(e);
    inst->interlaced = interlaced;
    return VMXCUDA_OK;
}

bool pipelined(VMXCUDA* inst)
{
    return inst && inst->cuda && inst->backend == VMXCUDA_BACKEND_CUDA;
}

// Ten-bit content is carried as 10-bit samples in the 16-bit planes; the
// packed encoders decide it from the format, as their synchronous siblings do.
void set_depth_for_format(Codec& c, int format)
{
    c.set_ten_bit(format == VMXCUDA_FMT_PA16 || format == VMXCUDA_FMT_P216);
}

int submit_decode(VMXCUDA* inst, const uint8_t* data, int dataLen, DecodeRequest& req)
{
    if (!inst) return VMXCUDA_ERR_INVALID_INSTANCE;
    if (!pipelined(inst)) return VMXCUDA_ERR_NOT_IMPLEMENTED;
    if (!data || dataLen <= 0) return VMXCUDA_ERR_INVALID_PARAMETERS;
    // Parse the container but leave the payload where it is: the backend
    // uploads the packet as it stands and decodes each slice in place.
    Err e = inst->codec->load(data, (size_t)dataLen, false);
    if (e) return toErr(e);
    req.packet = data;
    req.packetLen = (size_t)dataLen;
    return toErr(inst->cuda->decode_submit(*inst->codec, req));
}

int finishDecode(VMXCUDA* inst)
{
    Err e;
    if (inst->cuda && inst->backend != VMXCUDA_BACKEND_CPU) {
        e = inst->cuda->transform_decode(*inst->codec);
    } else {
        e = inst->codec->decode_frame(inst->interlaced);
    }
    return toErr(e);
}

} // namespace

extern "C" {

// ---------------------------------------------------------------- life cycle

VMXCUDA* vmx_cuda_create(int width, int height, int profile, int colorSpace)
{
    return vmx_cuda_create_ex(width, height, profile, colorSpace, 4);
}

VMXCUDA* vmx_cuda_create_ex(int width, int height, int profile, int colorSpace, int planes)
{
    auto inst = std::make_unique<VMXCUDA>();
    inst->planes = (planes == 3) ? 3 : 4;
    inst->width = width;
    inst->height = height;
    inst->codec = std::make_unique<Codec>(width, height, profile, colorSpace, inst->planes);
    if (!inst->codec->valid()) return nullptr;

    inst->cuda = createCudaBackend(*inst->codec, width, height, inst->planes);
    inst->backend = inst->cuda ? VMXCUDA_BACKEND_CUDA : VMXCUDA_BACKEND_CPU;
    return inst.release();
}

void vmx_cuda_destroy(VMXCUDA* instance) { delete instance; }

int vmx_cuda_set_backend(VMXCUDA* inst, int backend)
{
    if (!inst) return VMXCUDA_ERR_INVALID_INSTANCE;
    if (backend == VMXCUDA_BACKEND_AUTO)
        backend = inst->cuda ? VMXCUDA_BACKEND_CUDA : VMXCUDA_BACKEND_CPU;
    if (backend != VMXCUDA_BACKEND_CPU && backend != VMXCUDA_BACKEND_CUDA)
        return VMXCUDA_ERR_INVALID_PARAMETERS;
    if (backend == VMXCUDA_BACKEND_CUDA && !inst->cuda)
        return VMXCUDA_ERR_NOT_IMPLEMENTED;
    inst->backend = backend;
    return VMXCUDA_OK;
}

int vmx_cuda_get_backend(VMXCUDA* inst) { return inst ? inst->backend : VMXCUDA_BACKEND_CPU; }

int vmx_cuda_device_count(void) { return cudaDeviceCount(); }

void* vmx_cuda_host_alloc(size_t bytes) { return cudaHostAllocate(bytes); }

void vmx_cuda_host_free(void* buffer) { cudaHostRelease(buffer); }

const char* vmx_cuda_backend_name(int backend)
{
    switch (backend) {
    case VMXCUDA_BACKEND_CPU: return "cpu";
    case VMXCUDA_BACKEND_CUDA: return "cuda";
    case VMXCUDA_BACKEND_AUTO: return "auto";
    default: return "unknown";
    }
}

// ---------------------------------------------------------------- parameters

void vmx_cuda_set_high_depth(VMXCUDA* inst, int enabled) { if (inst) inst->codec->set_ten_bit(enabled != 0); }
void vmx_cuda_set_quality(VMXCUDA* inst, int quality) { if (inst) inst->codec->set_quality(quality); }
int  vmx_cuda_get_quality(VMXCUDA* inst) { return inst ? inst->codec->quality() : 0; }

void vmx_cuda_get_encoding_parameters(VMXCUDA* inst, int* frameMin, int* frameMax,
                                      int* minQuality, int* dcShift)
{
    if (!inst) return;
    if (frameMin) *frameMin = inst->codec->target_bytes_min();
    if (frameMax) *frameMax = inst->codec->target_bytes_max();
    if (minQuality) *minQuality = inst->codec->min_quality();
    if (dcShift) *dcShift = inst->codec->dc_shift();
}

void vmx_cuda_set_encoding_parameters(VMXCUDA* inst, int frameMin, int frameMax,
                                      int minQuality, int dcShift)
{
    if (!inst) return;
    inst->codec->set_encoding_parameters(frameMin, frameMax, minQuality, dcShift);
}

// -------------------------------------------------------------------- encode

int vmx_cuda_encode_bgra(VMXCUDA* inst, const uint8_t* src, int stride, int interlaced)
{
    if (!inst || !src) return VMXCUDA_ERR_INVALID_PARAMETERS;
    Codec& c = *inst->codec;
    int np = inst->planes;
    Err e = ERR_OK;
    if (inst->cuda && inst->backend != VMXCUDA_BACKEND_CPU) {
        e = convertPackedCuda(inst, VMXCUDA_FMT_BGRA, src, stride);
    } else {
        Plane16 y = c.plane(0), u = c.plane(1), v = c.plane(2);
        Plane16 a = (np == 4) ? c.plane(3) : Plane16{nullptr, 0};
        bgra_to_planar(src, stride, &y, &u, &v, np == 4 ? &a : nullptr,
                       c.width(), c.height(), c.color_space());
    }
    if (e) return toErr(e);
    c.set_ten_bit(0);
    return finishEncode(inst, interlaced);
}

int vmx_cuda_encode_bgrx(VMXCUDA* inst, const uint8_t* src, int stride, int interlaced)
{
    if (!inst || !src) return VMXCUDA_ERR_INVALID_PARAMETERS;
    Codec& c = *inst->codec;
    Err e = ERR_OK;
    if (inst->cuda && inst->backend != VMXCUDA_BACKEND_CPU) {
        e = convertPackedCuda(inst, VMXCUDA_FMT_BGRX, src, stride);
    } else {
        Plane16 y = c.plane(0), u = c.plane(1), v = c.plane(2);
        bgra_to_planar(src, stride, &y, &u, &v, nullptr, c.width(), c.height(), c.color_space());
    }
    if (e) return toErr(e);
    c.set_ten_bit(0);
    return finishEncode(inst, interlaced);
}

int vmx_cuda_encode_uyvy(VMXCUDA* inst, const uint8_t* src, int stride, int interlaced)
{
    if (!inst || !src) return VMXCUDA_ERR_INVALID_PARAMETERS;
    Codec& c = *inst->codec;
    Err e = ERR_OK;
    if (inst->cuda && inst->backend != VMXCUDA_BACKEND_CPU) {
        e = convertPackedCuda(inst, VMXCUDA_FMT_UYVY, src, stride);
    } else {
        Plane16 y = c.plane(0), u = c.plane(1), v = c.plane(2);
        uyvy_to_planar(src, stride, &y, &u, &v, c.width(), c.height());
    }
    if (e) return toErr(e);
    c.set_ten_bit(0);
    return finishEncode(inst, interlaced);
}

int vmx_cuda_encode_uyva(VMXCUDA* inst, const uint8_t* src, int stride, int interlaced)
{
    if (!inst || !src) return VMXCUDA_ERR_INVALID_PARAMETERS;
    Codec& c = *inst->codec;
    Err e = ERR_OK;
    if (inst->cuda && inst->backend != VMXCUDA_BACKEND_CPU) {
        e = convertPackedCuda(inst, VMXCUDA_FMT_UYVA, src, stride);
    } else {
        Plane16 y = c.plane(0), u = c.plane(1), v = c.plane(2), a = c.plane(3);
        uyvy_to_planar(src, stride, &y, &u, &v, c.width(), c.height());
        const uint8_t* srcA = src + (size_t)stride * c.height();
        for (int row = 0; row < c.height(); row++) {
            uint16_t* d = a.data + (size_t)row * a.stride;
            const uint8_t* s = srcA + (size_t)row * (stride / 2);
            for (int x = 0; x < c.width(); x++) d[x] = s[x];
        }
    }
    if (e) return toErr(e);
    c.set_ten_bit(0);
    return finishEncode(inst, interlaced);
}

int vmx_cuda_encode_yuy2(VMXCUDA* inst, const uint8_t* src, int stride, int interlaced)
{
    if (!inst || !src) return VMXCUDA_ERR_INVALID_PARAMETERS;
    Codec& c = *inst->codec;
    Err e = ERR_OK;
    if (inst->cuda && inst->backend != VMXCUDA_BACKEND_CPU) {
        e = convertPackedCuda(inst, VMXCUDA_FMT_YUY2, src, stride);
    } else {
        Plane16 y = c.plane(0), u = c.plane(1), v = c.plane(2);
        yuy2_to_planar(src, stride, &y, &u, &v, c.width(), c.height());
    }
    if (e) return toErr(e);
    c.set_ten_bit(0);
    return finishEncode(inst, interlaced);
}

int vmx_cuda_encode_nv12(VMXCUDA* inst, const uint8_t* srcY, int strideY,
                         const uint8_t* srcUV, int strideUV, int interlaced)
{
    if (!inst || !srcY || !srcUV) return VMXCUDA_ERR_INVALID_PARAMETERS;
    Codec& c = *inst->codec;
    Err e = ERR_OK;
    if (inst->cuda && inst->backend != VMXCUDA_BACKEND_CPU) {
        e = inst->cuda->convert_nv12_to_planar(c, srcY, strideY, srcUV, strideUV);
    } else {
        Plane16 y = c.plane(0), u = c.plane(1), v = c.plane(2);
        nv12_to_planar(srcY, strideY, srcUV, strideUV, &y, &u, &v, c.width(), c.height());
    }
    if (e) return toErr(e);
    c.set_ten_bit(0);
    return finishEncode(inst, interlaced);
}

int vmx_cuda_encode_yv12(VMXCUDA* inst, const uint8_t* srcY, int strideY,
                         const uint8_t* srcU, int strideU, const uint8_t* srcV,
                         int strideV, int interlaced)
{
    if (!inst || !srcY || !srcU || !srcV) return VMXCUDA_ERR_INVALID_PARAMETERS;
    Codec& c = *inst->codec;
    Err e = ERR_OK;
    if (inst->cuda && inst->backend != VMXCUDA_BACKEND_CPU) {
        e = inst->cuda->convert_yv12_to_planar(c, srcY, strideY, srcU, strideU,
                                               srcV, strideV);
    } else {
        Plane16 y = c.plane(0), u = c.plane(1), v = c.plane(2);
        for (int row = 0; row < c.height(); row++) {
            uint16_t* dy = y.data + (size_t)row * y.stride;
            const uint8_t* sy = srcY + (size_t)row * strideY;
            for (int x = 0; x < c.width(); x++) dy[x] = sy[x];
        }
        for (int row = 0; row < c.height(); row++) {
            int srcy = row >> 1;
            const uint8_t* su = srcU + (size_t)srcy * strideU;
            const uint8_t* sv = srcV + (size_t)srcy * strideV;
            uint16_t* du = u.data + (size_t)row * u.stride;
            uint16_t* dv = v.data + (size_t)row * v.stride;
            for (int x = 0; x < c.width() / 2; x++) { du[x] = su[x]; dv[x] = sv[x]; }
        }
    }
    if (e) return toErr(e);
    c.set_ten_bit(0);
    return finishEncode(inst, interlaced);
}

int vmx_cuda_encode_p216(VMXCUDA* inst, const uint8_t* src, int stride, int interlaced)
{
    if (!inst || !src) return VMXCUDA_ERR_INVALID_PARAMETERS;
    Codec& c = *inst->codec;
    Err e = ERR_OK;
    const uint8_t* srcUV = src + (size_t)stride * c.height();
    if (inst->cuda && inst->backend != VMXCUDA_BACKEND_CPU) {
        e = convertPackedCuda(inst, VMXCUDA_FMT_P216, src, stride);
    } else {
        Plane16 y = c.plane(0), u = c.plane(1), v = c.plane(2);
        p216_to_planar(src, stride, srcUV, stride, &y, &u, &v, c.width(), c.height());
    }
    if (e) return toErr(e);
    c.set_ten_bit(1);
    return finishEncode(inst, interlaced);
}

int vmx_cuda_encode_pa16(VMXCUDA* inst, const uint8_t* src, int stride, int interlaced)
{
    if (!inst || !src) return VMXCUDA_ERR_INVALID_PARAMETERS;
    Codec& c = *inst->codec;
    Err e = ERR_OK;
    const uint8_t* srcUV = src + (size_t)stride * c.height();
    const uint8_t* srcA = srcUV + (size_t)stride * c.height();
    if (inst->cuda && inst->backend != VMXCUDA_BACKEND_CPU) {
        e = convertPackedCuda(inst, VMXCUDA_FMT_PA16, src, stride);
    } else {
        Plane16 y = c.plane(0), u = c.plane(1), v = c.plane(2), a = c.plane(3);
        p216_to_planar(src, stride, srcUV, stride, &y, &u, &v, c.width(), c.height());
        for (int row = 0; row < c.height(); row++) {
            uint16_t* da = a.data + (size_t)row * a.stride;
            const uint16_t* sa = (const uint16_t*)(srcA + (size_t)row * stride);
            for (int x = 0; x < c.width(); x++) da[x] = sa[x];
        }
    }
    if (e) return toErr(e);
    c.set_ten_bit(1);
    return finishEncode(inst, interlaced);
}

int vmx_cuda_encode_planar(VMXCUDA* inst, int interlaced)
{
    if (!inst) return VMXCUDA_ERR_INVALID_INSTANCE;
    // The caller filled the host planes; the GPU backend needs them uploaded.
    if (inst->cuda && inst->backend != VMXCUDA_BACKEND_CPU) {
        int e = toErr(inst->cuda->upload_planes(*inst->codec));
        if (e) return e;
    }
    return finishEncode(inst, interlaced);
}

int vmx_cuda_download_planes(VMXCUDA* inst)
{
    if (!inst) return VMXCUDA_ERR_INVALID_INSTANCE;
    if (!inst->cuda || inst->backend == VMXCUDA_BACKEND_CPU) return VMXCUDA_OK;
    return toErr(inst->cuda->download_planes(*inst->codec));
}

int vmx_cuda_encode_from_planes(VMXCUDA* inst, int bytesPerSample,
                                const uint8_t* const* data, const int* stride,
                                int interlaced)
{
    if (!inst) return VMXCUDA_ERR_INVALID_INSTANCE;
    Codec& c = *inst->codec;
    if (int e = check_planes(c, bytesPerSample, data, stride)) return e;
    if (inst->cuda && inst->backend != VMXCUDA_BACKEND_CPU) {
        int e = toErr(inst->cuda->upload_planes_native(c, bytesPerSample, data, stride));
        if (e) return e;
    } else {
        widen_planes_host(c, bytesPerSample, data, stride);
    }
    return finishEncode(inst, interlaced);
}

int vmx_cuda_decode_to_planes(VMXCUDA* inst, int bytesPerSample, uint8_t* const* data,
                              const int* stride, int clampTo)
{
    if (!inst) return VMXCUDA_ERR_INVALID_INSTANCE;
    Codec& c = *inst->codec;
    if (int e = check_planes(c, bytesPerSample, data, stride)) return e;
    if (inst->cuda && inst->backend != VMXCUDA_BACKEND_CPU)
        return toErr(inst->cuda->download_planes_native(c, bytesPerSample, data, stride,
                                                        clampTo));
    narrow_planes_host(c, bytesPerSample, data, stride, clampTo);
    return VMXCUDA_OK;
}

int vmx_cuda_decode_planes_to_device(VMXCUDA* inst, int bytesPerSample,
                                     uint8_t* const* data, const int* stride, int clampTo)
{
    if (!inst) return VMXCUDA_ERR_INVALID_INSTANCE;
    if (!inst->cuda || inst->backend == VMXCUDA_BACKEND_CPU)
        return VMXCUDA_ERR_NOT_IMPLEMENTED;
    Codec& c = *inst->codec;
    if (int e = check_planes(c, bytesPerSample, data, stride)) return e;
    return toErr(inst->cuda->download_planes_native(c, bytesPerSample, data, stride, clampTo,
                                                    true));
}

// ------------------------------------------------------------ compressed data

int vmx_cuda_encode_to_device(VMXCUDA* inst, int format, const uint8_t* src, int stride,
                              uint8_t* devicePacket, int capacity, int* bytes)
{
    if (!bytes) return VMXCUDA_ERR_INVALID_PARAMETERS;
    *bytes = 0;
    if (!inst || !src || !devicePacket || capacity <= 0) return VMXCUDA_ERR_INVALID_PARAMETERS;
    if (inst->backend != VMXCUDA_BACKEND_CUDA) return VMXCUDA_ERR_NOT_IMPLEMENTED;
    if (Err e = convertPackedCuda(inst, format, src, stride)) return toErr(e);
    inst->codec->set_ten_bit(format == VMXCUDA_FMT_PA16 || format == VMXCUDA_FMT_P216);
    if (Err e = inst->cuda->encode_packet(*inst->codec, devicePacket, capacity, bytes)) return toErr(e);
    inst->lastFrameBytes = *bytes;
    return VMXCUDA_OK;
}

int vmx_cuda_decode_rgb_to_device(VMXCUDA* inst, int format, uint8_t* devicePixels, int stride)
{
    if (!inst || !devicePixels || stride < inst->width * 4 ||
        (format != VMXCUDA_FMT_BGRX && format != VMXCUDA_FMT_BGRA)) return VMXCUDA_ERR_INVALID_PARAMETERS;
    if (inst->backend != VMXCUDA_BACKEND_CUDA) return VMXCUDA_ERR_NOT_IMPLEMENTED;
    return toErr(inst->cuda->finish_decode(*inst->codec, devicePixels, stride, format, true));
}

int vmx_cuda_save(VMXCUDA* inst, uint8_t* dst, int maxLen)
{
    if (!inst || !dst || !maxLen) return 0;
    size_t n = inst->codec->save(dst, (size_t)maxLen);
    inst->lastFrameBytes = (int)n;
    return (int)n;
}

int vmx_cuda_preview_length(VMXCUDA* inst)
{
    return inst ? (int)inst->codec->preview_length() : 0;
}

int vmx_cuda_load(VMXCUDA* inst, const uint8_t* data, int dataLen)
{
    if (!inst) return VMXCUDA_ERR_INVALID_INSTANCE;
    Err e = inst->codec->load(data, (size_t)dataLen);
    if (e) return toErr(e);
    return finishDecode(inst);
}

// -------------------------------------------------------------------- decode

namespace {

int decodePacked(VMXCUDA* inst, uint8_t* dst, int stride, int fmt)
{
    if (!inst || !dst) return VMXCUDA_ERR_INVALID_PARAMETERS;
    Codec& c = *inst->codec;
    int np = inst->planes;

    if (inst->cuda && inst->backend != VMXCUDA_BACKEND_CPU) {
        Err e = inst->cuda->finish_decode(c, dst, stride, fmt);
        return toErr(e);
    }

    Plane16 y = c.plane(0), u = c.plane(1), v = c.plane(2);
    Plane16 a = (np == 4) ? c.plane(3) : Plane16{nullptr, 0};
    const Plane16* alpha = np == 4 ? &a : nullptr;
    switch (fmt) {
    case VMXCUDA_FMT_BGRA:
        planar_to_bgra(&y, &u, &v, alpha, dst, stride, c.width(), c.height(), c.color_space(), 1);
        break;
    case VMXCUDA_FMT_BGRX:
        planar_to_bgra(&y, &u, &v, alpha, dst, stride, c.width(), c.height(), c.color_space(), 0);
        break;
    case VMXCUDA_FMT_UYVY:
        planar_to_uyvy(&y, &u, &v, alpha, dst, stride, c.width(), c.height(), 0);
        break;
    case VMXCUDA_FMT_UYVA:
        planar_to_uyvy(&y, &u, &v, alpha, dst, stride, c.width(), c.height(), 1);
        break;
    case VMXCUDA_FMT_YUY2:
        planar_to_yuy2(&y, &u, &v, dst, stride, c.width(), c.height());
        break;
    case VMXCUDA_FMT_P216:
        planar_to_p216(&y, &u, &v, alpha, dst, stride, dst + (size_t)stride * c.height(),
                       stride, nullptr, 0, c.width(), c.height());
        break;
    case VMXCUDA_FMT_PA16:
        planar_to_p216(&y, &u, &v, alpha, dst, stride, dst + (size_t)stride * c.height(),
                       stride, dst + (size_t)stride * c.height() * 2, stride,
                       c.width(), c.height());
        break;
    default:
        return VMXCUDA_ERR_NOT_IMPLEMENTED;
    }
    return VMXCUDA_OK;
}

} // namespace

int vmx_cuda_decode_bgra(VMXCUDA* i, uint8_t* d, int s) { return decodePacked(i, d, s, VMXCUDA_FMT_BGRA); }
int vmx_cuda_decode_bgrx(VMXCUDA* i, uint8_t* d, int s) { return decodePacked(i, d, s, VMXCUDA_FMT_BGRX); }
int vmx_cuda_decode_uyvy(VMXCUDA* i, uint8_t* d, int s) { return decodePacked(i, d, s, VMXCUDA_FMT_UYVY); }
int vmx_cuda_decode_uyva(VMXCUDA* i, uint8_t* d, int s) { return decodePacked(i, d, s, VMXCUDA_FMT_UYVA); }
int vmx_cuda_decode_yuy2(VMXCUDA* i, uint8_t* d, int s) { return decodePacked(i, d, s, VMXCUDA_FMT_YUY2); }
int vmx_cuda_decode_p216(VMXCUDA* i, uint8_t* d, int s) { return decodePacked(i, d, s, VMXCUDA_FMT_P216); }
int vmx_cuda_decode_pa16(VMXCUDA* i, uint8_t* d, int s) { return decodePacked(i, d, s, VMXCUDA_FMT_PA16); }

int vmx_cuda_decode_preview_bgra(VMXCUDA* inst, uint8_t* dst, int stride)
{
    if (!inst || !dst) return VMXCUDA_ERR_INVALID_PARAMETERS;
    std::vector<uint8_t> luma;
    int s = 0, w = 0, h = 0;
    Err e = inst->codec->decode_preview(luma, s, w, h);
    if (e) return toErr(e);
    for (int y = 0; y < h; y++) {
        const uint8_t* src = luma.data() + (size_t)y * s;
        uint8_t* d = dst + (size_t)y * stride;
        for (int x = 0; x < w; x++) {
            uint8_t v = src[x];
            d[x * 4 + 0] = v; d[x * 4 + 1] = v; d[x * 4 + 2] = v; d[x * 4 + 3] = 255;
        }
    }
    return VMXCUDA_OK;
}

int vmx_cuda_decode_preview_uyvy(VMXCUDA* inst, uint8_t* dst, int stride)
{
    if (!inst || !dst) return VMXCUDA_ERR_INVALID_PARAMETERS;
    std::vector<uint8_t> luma;
    int s = 0, w = 0, h = 0;
    Err e = inst->codec->decode_preview(luma, s, w, h);
    if (e) return toErr(e);
    for (int y = 0; y < h; y++) {
        const uint8_t* src = luma.data() + (size_t)y * s;
        uint8_t* d = dst + (size_t)y * stride;
        for (int x = 0; x < w; x += 2) {
            uint8_t y0 = src[x];
            uint8_t y1 = (x + 1 < w) ? src[x + 1] : y0;
            d[x * 2 + 0] = 128; d[x * 2 + 1] = y0;
            d[x * 2 + 2] = 128; d[x * 2 + 3] = y1;
        }
    }
    return VMXCUDA_OK;
}

// ------------------------------------------------------------ frames in flight

int vmx_cuda_set_queue_depth(VMXCUDA* inst, int depth)
{
    if (!inst) return VMXCUDA_ERR_INVALID_INSTANCE;
    if (!pipelined(inst)) return depth == 1 ? VMXCUDA_OK : VMXCUDA_ERR_NOT_IMPLEMENTED;
    return toErr(inst->cuda->set_queue_depth(*inst->codec, depth));
}

int vmx_cuda_queue_depth(VMXCUDA* inst)
{
    return pipelined(inst) ? inst->cuda->queue_depth() : 1;
}

int vmx_cuda_encode_in_flight(VMXCUDA* inst)
{
    return pipelined(inst) ? inst->cuda->in_flight() : 0;
}

int vmx_cuda_decode_in_flight(VMXCUDA* inst) { return vmx_cuda_encode_in_flight(inst); }

int vmx_cuda_encode_submit_packed(VMXCUDA* inst, int format, const uint8_t* src, int stride,
                                  int interlaced)
{
    if (!inst) return VMXCUDA_ERR_INVALID_INSTANCE;
    if (!pipelined(inst)) return VMXCUDA_ERR_NOT_IMPLEMENTED;
    if (!src) return VMXCUDA_ERR_INVALID_PARAMETERS;
    Codec& c = *inst->codec;
    // The 4:2:0 formats name one plane per pointer; given a single pointer
    // their planes follow one another behind it, as a packed image does.
    const bool rgb = format == VMXCUDA_FMT_BGRA || format == VMXCUDA_FMT_BGRX;
    const bool byte = format == VMXCUDA_FMT_NV12 || format == VMXCUDA_FMT_YV12;
    if (stride < c.width() * (rgb ? 4 : byte ? 1 : 2)) return VMXCUDA_ERR_INVALID_PARAMETERS;
    if (!rgb && !byte && (stride % 2)) return VMXCUDA_ERR_INVALID_PARAMETERS;
    set_depth_for_format(c, format);
    EncodeRequest req;
    req.format = format;
    req.data[0] = src;
    req.stride[0] = stride;
    req.interlaced = interlaced;
    int e = toErr(inst->cuda->encode_submit(c, req));
    if (!e) inst->interlaced = interlaced;
    return e;
}

int vmx_cuda_encode_submit_planes(VMXCUDA* inst, int bytesPerSample,
                                  const uint8_t* const* data, const int* stride,
                                  int interlaced)
{
    if (!inst) return VMXCUDA_ERR_INVALID_INSTANCE;
    if (!pipelined(inst)) return VMXCUDA_ERR_NOT_IMPLEMENTED;
    Codec& c = *inst->codec;
    if (int e = check_planes(c, bytesPerSample, data, stride)) return e;
    EncodeRequest req;
    req.bytesPerSample = bytesPerSample;
    for (int p = 0; p < 4; p++) { req.data[p] = data[p]; req.stride[p] = stride[p]; }
    req.interlaced = interlaced;
    int e = toErr(inst->cuda->encode_submit(c, req));
    if (!e) inst->interlaced = interlaced;
    return e;
}

int vmx_cuda_encode_submit_planar(VMXCUDA* inst, int interlaced)
{
    if (!inst) return VMXCUDA_ERR_INVALID_INSTANCE;
    if (!pipelined(inst)) return VMXCUDA_ERR_NOT_IMPLEMENTED;
    EncodeRequest req;
    req.interlaced = interlaced;
    int e = toErr(inst->cuda->encode_submit(*inst->codec, req));
    if (!e) inst->interlaced = interlaced;
    return e;
}

int vmx_cuda_encode_submit_device(VMXCUDA* inst, int format, const uint8_t* const* data,
                                  const int* stride, int interlaced, void* stream)
{
    if (!inst) return VMXCUDA_ERR_INVALID_INSTANCE;
    if (!pipelined(inst)) return VMXCUDA_ERR_NOT_IMPLEMENTED;
    if (!data || !data[0] || !stride) return VMXCUDA_ERR_INVALID_PARAMETERS;
    Codec& c = *inst->codec;
    const bool rgb = format == VMXCUDA_FMT_BGRA || format == VMXCUDA_FMT_BGRX;
    const bool wide = format == VMXCUDA_FMT_P216 || format == VMXCUDA_FMT_PA16;
    const bool byte = format == VMXCUDA_FMT_NV12 || format == VMXCUDA_FMT_YV12;
    if (stride[0] < c.width() * (rgb ? 4 : wide ? 2 : byte ? 1 : 2))
        return VMXCUDA_ERR_INVALID_PARAMETERS;
    if (!rgb && !byte && (stride[0] % 2)) return VMXCUDA_ERR_INVALID_PARAMETERS;
    set_depth_for_format(c, format);
    EncodeRequest req;
    req.format = format;
    for (int p = 0; p < 4; p++) { req.data[p] = data[p]; req.stride[p] = stride[p]; }
    req.interlaced = interlaced;
    req.deviceInput = true;
    req.srcStream = stream;
    int e = toErr(inst->cuda->encode_submit(c, req));
    if (!e) inst->interlaced = interlaced;
    return e;
}

int vmx_cuda_encode_submit_device_planes(VMXCUDA* inst, int bytesPerSample,
                                         const uint8_t* const* data, const int* stride,
                                         int interlaced, void* stream)
{
    if (!inst) return VMXCUDA_ERR_INVALID_INSTANCE;
    if (!pipelined(inst)) return VMXCUDA_ERR_NOT_IMPLEMENTED;
    Codec& c = *inst->codec;
    if (int e = check_planes(c, bytesPerSample, data, stride)) return e;
    EncodeRequest req;
    req.bytesPerSample = bytesPerSample;
    for (int p = 0; p < 4; p++) { req.data[p] = data[p]; req.stride[p] = stride[p]; }
    req.interlaced = interlaced;
    req.deviceInput = true;
    req.srcStream = stream;
    int e = toErr(inst->cuda->encode_submit(c, req));
    if (!e) inst->interlaced = interlaced;
    return e;
}

int vmx_cuda_encode_retrieve(VMXCUDA* inst, uint8_t* dst, int maxLen, int* bytes)
{
    if (!bytes) return VMXCUDA_ERR_INVALID_PARAMETERS;
    *bytes = 0;
    if (!inst) return VMXCUDA_ERR_INVALID_INSTANCE;
    if (!pipelined(inst)) return VMXCUDA_ERR_NOT_IMPLEMENTED;
    if (!dst || maxLen <= 0) return VMXCUDA_ERR_INVALID_PARAMETERS;
    int e = toErr(inst->cuda->encode_retrieve(*inst->codec, dst, maxLen, bytes));
    if (!e) inst->lastFrameBytes = *bytes;
    return e;
}

int vmx_cuda_decode_submit_packed(VMXCUDA* inst, const uint8_t* data, int dataLen, int format,
                                  uint8_t* dst, int stride)
{
    if (!dst) return VMXCUDA_ERR_INVALID_PARAMETERS;
    DecodeRequest req;
    req.format = format;
    req.dst[0] = dst;
    req.stride[0] = stride;
    return submit_decode(inst, data, dataLen, req);
}

int vmx_cuda_decode_submit_to_device(VMXCUDA* inst, const uint8_t* data, int dataLen,
                                     int format, uint8_t* devicePixels, int stride)
{
    if (!inst || !devicePixels || stride < inst->width * 4 ||
        (format != VMXCUDA_FMT_BGRX && format != VMXCUDA_FMT_BGRA))
        return VMXCUDA_ERR_INVALID_PARAMETERS;
    DecodeRequest req;
    req.format = format;
    req.dst[0] = devicePixels;
    req.stride[0] = stride;
    req.deviceOutput = true;
    return submit_decode(inst, data, dataLen, req);
}

int vmx_cuda_decode_submit_to_planes(VMXCUDA* inst, const uint8_t* data, int dataLen,
                                     int bytesPerSample, uint8_t* const* planes,
                                     const int* stride, int clampTo)
{
    if (!inst) return VMXCUDA_ERR_INVALID_INSTANCE;
    if (int e = check_planes(*inst->codec, bytesPerSample, planes, stride)) return e;
    DecodeRequest req;
    req.bytesPerSample = bytesPerSample;
    req.clampTo = clampTo;
    for (int p = 0; p < 4; p++) { req.dst[p] = planes[p]; req.stride[p] = stride[p]; }
    return submit_decode(inst, data, dataLen, req);
}

int vmx_cuda_decode_submit_planes_to_device(VMXCUDA* inst, const uint8_t* data, int dataLen,
                                            int bytesPerSample, uint8_t* const* planes,
                                            const int* stride, int clampTo)
{
    if (!inst) return VMXCUDA_ERR_INVALID_INSTANCE;
    if (!inst->cuda || inst->backend == VMXCUDA_BACKEND_CPU)
        return VMXCUDA_ERR_NOT_IMPLEMENTED;
    if (int e = check_planes(*inst->codec, bytesPerSample, planes, stride)) return e;
    DecodeRequest req;
    req.bytesPerSample = bytesPerSample;
    req.clampTo = clampTo;
    req.deviceOutput = true;
    for (int p = 0; p < 4; p++) { req.dst[p] = planes[p]; req.stride[p] = stride[p]; }
    return submit_decode(inst, data, dataLen, req);
}

int vmx_cuda_decode_retrieve(VMXCUDA* inst)
{
    if (!inst) return VMXCUDA_ERR_INVALID_INSTANCE;
    if (!pipelined(inst)) return VMXCUDA_ERR_NOT_IMPLEMENTED;
    return toErr(inst->cuda->decode_retrieve(*inst->codec));
}

// ---------------------------------------------------------------- zero copy


uint16_t* vmx_cuda_plane_ptr(VMXCUDA* inst, int plane)
{
    if (!inst || plane < 0 || plane > 3) return nullptr;
    return inst->codec->plane(plane).data;
}

int vmx_cuda_plane_stride(VMXCUDA* inst, int plane)
{
    if (!inst || plane < 0 || plane > 3) return 0;
    return inst->codec->plane_stride(plane);
}

int vmx_cuda_last_frame_bytes(VMXCUDA* inst) { return inst ? inst->lastFrameBytes : 0; }

int vmx_cuda_debug_download(VMXCUDA* inst)
{
    if (!inst || !inst->cuda) return VMXCUDA_ERR_NOT_IMPLEMENTED;
    return toErr(inst->cuda->download_state(*inst->codec));
}

} // extern "C"

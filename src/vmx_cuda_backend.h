#pragma once
#include "vmx_codec.h"

#include <cstdint>

namespace vmx {

// One frame handed to the pipelined encoder. The input takes one of three
// shapes: `format >= 0` reads the packed image at data[0]; otherwise
// `bytesPerSample` of 1 or 2 reads the caller's own planes at data[0..3]; and
// `bytesPerSample == 0` takes the instance's host planes, already filled
// through vmx_cuda_plane_ptr().
struct EncodeRequest {
    int format = -1;
    const uint8_t* data[4] = {nullptr, nullptr, nullptr, nullptr};
    int stride[4] = {0, 0, 0, 0};
    int bytesPerSample = 0;
    int interlaced = 0;
    // The planes are already in CUDA memory on this device: the conversion
    // reads them where they lie and nothing is uploaded. srcStream is the
    // stream the caller produced them on, which the frame's own stream waits
    // for first; null means the default stream.
    bool deviceInput = false;
    void* srcStream = nullptr;
};

// One packet handed to the pipelined decoder, together with the destination
// the frame will be written to. `format` is a VMXCUDA_FMT_* for a packed
// output or -1 for the caller's planes at dst[0..3]. With `deviceOutput` the
// destination is CUDA memory on the codec's device and nothing is copied back.
struct DecodeRequest {
    const uint8_t* packet = nullptr;
    size_t packetLen = 0;
    int format = -1;
    uint8_t* dst[4] = {nullptr, nullptr, nullptr, nullptr};
    int stride[4] = {0, 0, 0, 0};
    int bytesPerSample = 1;
    int clampTo = 0;
    bool deviceOutput = false;
};

// Device pipeline for colour conversion, transform, entropy coding and packing.
class CudaBackend {
public:
    virtual ~CudaBackend() = default;

    // Packed -> planar conversions.
    virtual Err convert_bgra_to_planar(Codec& c, const uint8_t* src, int stride, bool alpha) = 0;
    virtual Err convert_uyvy_to_planar(Codec& c, const uint8_t* src, int stride, bool alpha) = 0;
    virtual Err convert_yuy2_to_planar(Codec& c, const uint8_t* src, int stride) = 0;
    virtual Err convert_nv12_to_planar(Codec& c, const uint8_t* srcY, int strideY,
                                       const uint8_t* srcUV, int strideUV) = 0;
    virtual Err convert_yv12_to_planar(Codec& c, const uint8_t* srcY, int strideY,
                                       const uint8_t* srcU, int strideU,
                                       const uint8_t* srcV, int strideV) = 0;
    virtual Err convert_p216_to_planar(Codec& c, const uint8_t* srcY, int strideY,
                                       const uint8_t* srcUV, int strideUV, bool alpha,
                                       const uint8_t* srcA = nullptr) = 0;

    // Transform and entropy encode.
    virtual Err transform_encode(Codec& c) = 0;

    virtual Err encode_packet(Codec& c, uint8_t* dst, int capacity, int* bytes) = 0;

    // Entropy decode + inverse transform.
    virtual Err transform_decode(Codec& c) = 0;

    // Planar -> packed output.
    virtual Err finish_decode(Codec& c, uint8_t* dst, int stride, int format, bool device = false) = 0;

    // Copy the host planar buffers to the device (call before transforming an
    // externally filled frame) and back (after a GPU decode, when the caller
    // wants to read the planes on the host).
    virtual Err upload_planes(Codec& c) = 0;
    virtual Err download_planes(Codec& c) = 0;

    // Planes at the caller's own sample width, without a host pass over the
    // image: the samples are widened or narrowed on the device.
    // bytesPerSample is 1 or 2, strides are in bytes, data[p] may be null to
    // skip a plane, and clampTo <= 0 clamps nothing.
    virtual Err upload_planes_native(Codec& c, int bytesPerSample,
                                     const uint8_t* const* data, const int* stride) = 0;
    // With device = true the planes are written into caller-owned CUDA memory
    // on the codec's device and nothing crosses to the host.
    virtual Err download_planes_native(Codec& c, int bytesPerSample, uint8_t* const* data,
                                       const int* stride, int clampTo,
                                       bool device = false) = 0;

    // Diagnostics: copy device planes and coefficients back to the host.
    virtual Err download_state(Codec& c) = 0;

    // ---- pipelined path -------------------------------------------------
    //
    // A frame in flight owns a slot: its own stream, planes, coefficients,
    // entropy arena and staging. submit() queues a whole frame and returns
    // without waiting for the device; retrieve() waits for the oldest one and
    // hands back its result. Submission order is retrieval order.
    //
    // The synchronous calls above run in slot 0 and always wait, so they must
    // not be mixed with frames in flight; they report ERR_QUEUE_FULL if they
    // are.
    virtual Err set_queue_depth(Codec& c, int depth) = 0;
    virtual int queue_depth() const = 0;
    virtual int in_flight() const = 0;

    virtual Err encode_submit(Codec& c, const EncodeRequest& req) = 0;
    virtual Err encode_retrieve(Codec& c, uint8_t* dst, int maxLen, int* bytes) = 0;
    virtual Err decode_submit(Codec& c, const DecodeRequest& req) = 0;
    virtual Err decode_retrieve(Codec& c) = 0;
};

// Returns nullptr when built without CUDA support or no device is usable.
std::unique_ptr<CudaBackend> createCudaBackend(Codec& codec, int width, int height, int planes);
int cudaDeviceCount();

// Page-locked host memory for callers, nullptr without a usable device.
void* cudaHostAllocate(size_t bytes);
void  cudaHostRelease(void* p);

} // namespace vmx

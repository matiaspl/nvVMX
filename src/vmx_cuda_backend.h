#pragma once
#include "vmx_codec.h"

#include <cstdint>

namespace vmx {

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

    // Diagnostics: copy device planes and coefficients back to the host.
    virtual Err download_state(Codec& c) = 0;
};

// Returns nullptr when built without CUDA support or no device is usable.
std::unique_ptr<CudaBackend> createCudaBackend(Codec& codec, int width, int height, int planes);
int cudaDeviceCount();

} // namespace vmx

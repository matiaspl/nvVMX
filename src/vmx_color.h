#pragma once
#include <stdint.h>

namespace vmx {

// Planar 16-bit sample plane. 8-bit content stores 0..255; 10-bit content
// stores the 16-bit representation libvmx uses (10-bit value << 6).
struct Plane16 {
    uint16_t* data;
    int stride; // in samples
};

void bgra_to_planar(const uint8_t* src, int srcStride, Plane16* y, Plane16* u,
                    Plane16* v, Plane16* a, int width, int height, int colorSpace);

void planar_to_bgra(const Plane16* y, const Plane16* u, const Plane16* v,
                    const Plane16* a, uint8_t* dst, int dstStride, int width,
                    int height, int colorSpace, int withAlpha);

void uyvy_to_planar(const uint8_t* src, int srcStride, Plane16* y, Plane16* u,
                    Plane16* v, int width, int height);

void planar_to_uyvy(const Plane16* y, const Plane16* u, const Plane16* v,
                    const Plane16* a, uint8_t* dst, int dstStride, int width,
                    int height, int withAlpha);

void yuy2_to_planar(const uint8_t* src, int srcStride, Plane16* y, Plane16* u,
                    Plane16* v, int width, int height);

void planar_to_yuy2(const Plane16* y, const Plane16* u, const Plane16* v,
                    uint8_t* dst, int dstStride, int width, int height);

void nv12_to_planar(const uint8_t* srcY, int srcStrideY, const uint8_t* srcUV,
                    int srcStrideUV, Plane16* y, Plane16* u, Plane16* v,
                    int width, int height);

void p216_to_planar(const uint8_t* srcY, int srcStrideY, const uint8_t* srcUV,
                    int srcStrideUV, Plane16* y, Plane16* u, Plane16* v,
                    int width, int height);

void planar_to_p216(const Plane16* y, const Plane16* u, const Plane16* v,
                    const Plane16* a, uint8_t* dstY, int dstStrideY, uint8_t* dstUV,
                    int dstStrideUV, uint8_t* dstA, int dstStrideA, int width, int height);

} // namespace vmx

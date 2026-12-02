#pragma once
#include <stdint.h>

namespace vmx {

// Round half away from zero. Implemented with a truncating cast so the host
// reference and the CUDA kernels produce identical integers (no libm
// dependency in device code).
inline int32_t round_away_f(float v)
{
    return (v < 0.0f) ? -(int32_t)(-v + 0.5f) : (int32_t)(v + 0.5f);
}

void transform_init();

// Orthonormal 8x8 DCT-II. `in`/`out` are row-major with the given stride.
void fdct8x8(const float* in, int stride, float* out);
void idct8x8(const float* in, int stride, float* out);

// `quantScalar` holds the divisor per coefficient in raster order (index 0 is
// ignored and replaced by 16). `dq` is filled in raster order.
void compute_dequant_table(const int* quantScalar, uint16_t* dq);

// freq (raster) -> quantised coefficients in zig-zag order
void quantize_block(const float* freq, const uint16_t* dqRaster, int dcShift,
                    int16_t* coeffsZigzag);

// quantised coefficients (zig-zag) -> dequantised frequency domain (raster)
void dequantize_block(const int16_t* coeffsZigzag, const uint16_t* dqRaster,
                      int dcShift, float* freq);

} // namespace vmx

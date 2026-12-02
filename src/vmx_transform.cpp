/*
 * 8x8 transform + quantisation for VMX1.
 *
 * VMX1 stores, per 8x8 block, quantised coefficients in zig-zag order. The
 * quantiser step for coefficient k is
 *
 *     dq[0] = 16                            (DC is never scaled by quality)
 *     dq[k] = matrix[k] * quality_scalar     (k > 0)
 *
 * The stored coefficient is 16x the orthonormal one divided by the quantiser
 * step, i.e.
 *
 * output[k] = round(16 * F[k] / dq[k])   (round half away from zero)
 *
 * which is calibrated against libvmx: a flat block of mean m stores
 * DC = 8 * (m - 128) for luma, 8 * m for chroma, and dq[0] = 16 gives
 * 16 * F_dc / 16 = F_dc = 8 * (m - 128).
 *
 * A decoder reconstructing F'[k] = output[k] * dq[k] / 16 and running the
 * matching inverse DCT reproduces the input in the absence of quantisation.
 */
#include "vmx_internal.h"
#include "vmx_transform.h"

#include <math.h>

namespace vmx {

namespace {

const double kInvSqrt2 = 0.70710678118654752440;

// Basis is stored as float so that the host reference and the CUDA kernels
// perform exactly the same arithmetic (kernels accumulate in float, in the
// same order, with FMA contraction disabled on both sides).
float dct_basis[8][8]; // [u][x]
bool  basisReady = false;

void init_basis()
{
    if (basisReady) return;
    for (int u = 0; u < 8; u++) {
        double c = (u == 0) ? kInvSqrt2 : 1.0;
        for (int x = 0; x < 8; x++)
            dct_basis[u][x] = (float)(0.5 * c * cos((2.0 * x + 1.0) * u * M_PI / 16.0));
    }
    basisReady = true;
}

inline int32_t round_away(float v) { return round_away_f(v); }

} // namespace

void transform_init() { init_basis(); }

void fdct8x8(const float* in, int stride, float* out)
{
    // Separable: rows then columns, orthonormal scaling.
    float tmp[64];
    for (int y = 0; y < 8; y++) {
        for (int u = 0; u < 8; u++) {
            float s = 0.0f;
            for (int x = 0; x < 8; x++) s += in[y * stride + x] * dct_basis[u][x];
            tmp[y * 8 + u] = s;
        }
    }
    for (int u = 0; u < 8; u++) {
        for (int v = 0; v < 8; v++) {
            float s = 0.0f;
            for (int y = 0; y < 8; y++) s += tmp[y * 8 + u] * dct_basis[v][y];
            out[v * 8 + u] = s;
        }
    }
}

void idct8x8(const float* in, int stride, float* out)
{
    float tmp[64];
    for (int v = 0; v < 8; v++) {
        for (int y = 0; y < 8; y++) {
            float s = 0.0f;
            for (int u = 0; u < 8; u++) s += in[v * stride + u] * dct_basis[u][y];
            tmp[v * 8 + y] = s;
        }
    }
    for (int x = 0; x < 8; x++) {
        for (int y = 0; y < 8; y++) {
            float s = 0.0f;
            for (int v = 0; v < 8; v++) s += tmp[v * 8 + x] * dct_basis[v][y];
            out[y * stride + x] = s;
        }
    }
}

void compute_dequant_table(const int* quantScalar, uint16_t* dq)
{
    // quantScalar[k] is already the full divisor for coefficient k, in raster
    // order. Coefficient 0 uses 16 (libvmx never scales DC by quality).
    dq[0] = 16;
    for (int k = 1; k < 64; k++) dq[k] = (uint16_t)quantScalar[k];
}

void quantize_block(const float* freq, const uint16_t* dqRaster, int dcShift,
                    int16_t* coeffsZigzag)
{
    for (int k = 0; k < 64; k++) {
        int raster = ZIGZAG[k];
        float q = 16.0f * freq[raster] / (float)dqRaster[raster];
        int32_t c = round_away(q);
        if (k == 0) {
            if (dcShift > 0) {
                // libvmx: dc = (dc + (1 << (shift-1))) >> shift  (arithmetic)
                c = (c + (1 << (dcShift - 1))) >> dcShift;
            }
        }
        // Coefficients are stored in 16-bit words by VMX1.
        if (c > 32767) c = 32767;
        if (c < -32768) c = -32768;
        coeffsZigzag[k] = (int16_t)c;
    }
}

void dequantize_block(const int16_t* coeffsZigzag, const uint16_t* dqRaster,
                      int dcShift, float* freq)
{
    for (int k = 0; k < 64; k++) {
        int raster = ZIGZAG[k];
        int32_t c = coeffsZigzag[k];
        if (k == 0 && dcShift > 0) c <<= dcShift;
        // encode stores 16*F/dq
        freq[raster] = (float)c * (float)dqRaster[raster] * (1.0f / 16.0f);
    }
}

} // namespace vmx

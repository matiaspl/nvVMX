/*
 * CUDA kernels for the parallel VMX1 stages: colour conversion, block
 * transform (DCT+quantise, dequantise+IDCT) and planar/packed packing.
 *
 * All arithmetic is float, with FMA contraction disabled, and uses the same
 * operation order as the host reference so the two produce identical
 * coefficients.
 */
#include <cuda_runtime.h>
#include <cstdint>

#include "vmx_cuda_common.h"

namespace vmx {
namespace cuda {

// Basis matrix, built on the host from the same constants as vmx_transform.cpp.
// In device global memory rather than constant memory although it never
// changes within a frame: the only reads of it are the shared-memory copies the
// transform kernels make, which take one table entry per thread, and constant
// memory serves a divergent index one address at a time where a global read of
// the same 64 words is two coalesced sectors out of L1. See the note on
// TransformTables below.
__device__ float c_basis[64];     // [u * 8 + x]

__device__ __forceinline__ int32_t round_away(float v)
{
    return (v < 0.0f) ? -(int32_t)(-v + 0.5f) : (int32_t)(v + 0.5f);
}

__device__ __forceinline__ int clamp8(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }

__device__ __forceinline__ int mulhi(int a, int b) { return (int)(((int32_t)a * (int32_t)b) >> 16); }

// ---------------------------------------------------------------------------
// Colour conversion: packed -> planar
// ---------------------------------------------------------------------------

struct ColorConst {
    int yR, yG, yB;   // luma coefficients (already /256 scaled)
    int uR, uG, uB;
    int vR, vG, vB;
};

__device__ __forceinline__ ColorConst color_for(const int* cs)
{
    ColorConst c;
    c.yR = cs[0]; c.yG = cs[1]; c.yB = cs[2];
    c.uR = cs[3]; c.uG = cs[4]; c.uB = cs[5];
    c.vR = cs[6]; c.vG = cs[7]; c.vB = cs[8];
    return c;
}

// 4:2:2 packed BGRA/BGRX -> planar. One thread handles a chroma pair.
__global__ void k_bgra_to_planar(const uint8_t* src, int srcStride,
                                 uint16_t* y, int yStride,
                                 uint16_t* u, uint16_t* v, uint16_t* a,
                                 int uvStride, int width, int height,
                                 int withAlpha, int* cs)
{
    int x = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || row >= height) return;
    ColorConst c = color_for(cs);

    const uint8_t* p0 = src + (size_t)row * srcStride + (size_t)x * 4;
    const uint8_t* p1 = p0 + 4;
    int b0 = p0[0], g0 = p0[1], r0 = p0[2];
    int b1 = p1[0], g1 = p1[1], r1 = p1[2];

    uint16_t* dy = y + (size_t)row * yStride + x;
    dy[0] = (uint16_t)clamp8(((c.yR * r0 + c.yG * g0 + c.yB * b0 + 128) >> 8) + 16);
    dy[1] = (uint16_t)clamp8(((c.yR * r1 + c.yG * g1 + c.yB * b1 + 128) >> 8) + 16);

    int u0 = ((c.uR * r0 + c.uG * g0 + c.uB * b0 + 128) >> 8) + 128;
    int u1 = ((c.uR * r1 + c.uG * g1 + c.uB * b1 + 128) >> 8) + 128;
    int v0 = ((c.vR * r0 + c.vG * g0 + c.vB * b0 + 128) >> 8) + 128;
    int v1 = ((c.vR * r1 + c.vG * g1 + c.vB * b1 + 128) >> 8) + 128;
    u[(size_t)row * uvStride + (x >> 1)] = (uint16_t)clamp8((u0 + u1) >> 1);
    v[(size_t)row * uvStride + (x >> 1)] = (uint16_t)clamp8((v0 + v1) >> 1);
    if (withAlpha && a) {
        uint16_t* da = a + (size_t)row * yStride + x;
        da[0] = p0[3];
        da[1] = p1[3];
    }
}

__global__ void k_uyvy_to_planar(const uint8_t* src, int srcStride,
                                 uint16_t* y, int yStride, uint16_t* u, uint16_t* v,
                                 int uvStride, int width, int height)
{
    int cx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= width || row >= height) return;
    const uint8_t* s = src + (size_t)row * srcStride + (size_t)cx * 2;
    u[(size_t)row * uvStride + (cx >> 1)] = s[0];
    y[(size_t)row * yStride + cx + 0] = s[1];
    v[(size_t)row * uvStride + (cx >> 1)] = s[2];
    y[(size_t)row * yStride + cx + 1] = s[3];
}

__global__ void k_yuy2_to_planar(const uint8_t* src, int srcStride,
                                 uint16_t* y, int yStride, uint16_t* u, uint16_t* v,
                                 int uvStride, int width, int height)
{
    int cx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= width || row >= height) return;
    const uint8_t* s = src + (size_t)row * srcStride + (size_t)cx * 2;
    y[(size_t)row * yStride + cx + 0] = s[0];
    u[(size_t)row * uvStride + (cx >> 1)] = s[1];
    y[(size_t)row * yStride + cx + 1] = s[2];
    v[(size_t)row * uvStride + (cx >> 1)] = s[3];
}

__global__ void k_p216_to_planar(const uint16_t* srcY, int yStride,
                                 const uint16_t* srcUV, int uvStride,
                                 uint16_t* y, int dstYStride, uint16_t* u, uint16_t* v,
                                 int dstUVStride, int width, int height,
                                 const uint16_t* srcA, uint16_t* a, int aStride)
{
    int cx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= width || row >= height) return;
    const uint16_t* sy = srcY + (size_t)row * yStride + cx;
    uint16_t* dy = y + (size_t)row * dstYStride + cx;
    dy[0] = sy[0];
    dy[1] = sy[1];
    const uint16_t* suv = srcUV + (size_t)row * uvStride + cx;
    u[(size_t)row * dstUVStride + (cx >> 1)] = suv[0];
    v[(size_t)row * dstUVStride + (cx >> 1)] = suv[1];
    if (srcA && a) {
        a[(size_t)row * aStride + cx + 0] = srcA[(size_t)row * yStride + cx + 0];
        a[(size_t)row * aStride + cx + 1] = srcA[(size_t)row * yStride + cx + 1];
    }
}

__global__ void k_planar_copy_u8(const uint8_t* src, int srcStride, uint16_t* dst,
                                 int dstStride, int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || row >= height) return;
    dst[(size_t)row * dstStride + x] = src[(size_t)row * srcStride + x];
}

// Native-width planar output. The decoded planes are 16 bit; a caller that
// wants 8 bit samples, or 10 bit samples in a 16 bit container, gets the
// narrowing and the clamp here instead of in a host pass over the image.
// clampTo <= 0 clamps nothing.
__global__ void k_plane_to_u8(const uint16_t* src, int srcStride, uint8_t* dst,
                              int dstStride, int width, int height, int clampTo)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || row >= height) return;
    int v = src[(size_t)row * srcStride + x];
    if (clampTo > 0 && v > clampTo) v = clampTo;
    dst[(size_t)row * dstStride + x] = (uint8_t)v;
}

__global__ void k_plane_to_u16(const uint16_t* src, int srcStride, uint16_t* dst,
                               int dstStride, int width, int height, int clampTo)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || row >= height) return;
    int v = src[(size_t)row * srcStride + x];
    if (clampTo > 0 && v > clampTo) v = clampTo;
    dst[(size_t)row * dstStride + x] = (uint16_t)v;
}

// NV12/YV12 style 4:2:0 chroma: every source row feeds two destination rows
__global__ void k_uv420_to_planar(const uint8_t* srcU, const uint8_t* srcV, int srcStride,
                                  uint16_t* u, uint16_t* v, int uvStride, int width,
                                  int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int uvWidth = width / 2;
    if (x >= uvWidth || row >= height) return;
    int srow = row >> 1;
    u[(size_t)row * uvStride + x] = srcU[(size_t)srow * srcStride + x];
    v[(size_t)row * uvStride + x] = srcV[(size_t)srow * srcStride + x];
}

__global__ void k_nv12_to_planar(const uint8_t* srcY, int yStride, const uint8_t* srcUV,
                                 int uvStride, uint16_t* y, int dyStride, uint16_t* u,
                                 uint16_t* v, int duvStride, int width, int height)
{
    int cx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= width || row >= height) return;
    const uint8_t* sy = srcY + (size_t)row * yStride + cx;
    uint16_t* dy = y + (size_t)row * dyStride + cx;
    dy[0] = sy[0];
    dy[1] = (cx + 1 < width) ? sy[1] : sy[0];
    const uint8_t* suv = srcUV + (size_t)(row >> 1) * uvStride + cx;
    u[(size_t)row * duvStride + (cx >> 1)] = suv[0];
    v[(size_t)row * duvStride + (cx >> 1)] = suv[1];
}

// ---------------------------------------------------------------------------
// Colour conversion: planar -> packed
// ---------------------------------------------------------------------------

__global__ void k_planar_to_bgra(const uint16_t* y, int yStride, const uint16_t* u,
                                 const uint16_t* v, const uint16_t* a, int uvStride,
                                 uint8_t* dst, int dstStride, int width, int height,
                                 int withAlpha, int* t)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || row >= height) return;

    int yy = (y[(size_t)row * yStride + x] - 16) << 6;
    int uu = ((int)u[(size_t)row * uvStride + (x >> 1)] - 128) << 6;
    int vv = ((int)v[(size_t)row * uvStride + (x >> 1)] - 128) << 6;
    int y0 = mulhi(yy, t[0]);
    int r = mulhi(vv, t[1]) + y0;
    int b = mulhi(uu << 1, t[4]) + y0;
    int g = y0 - mulhi(uu, t[2]) - mulhi(vv, t[3]);
    r = (r + 8) >> 4;
    g = (g + 8) >> 4;
    b = (b + 8) >> 4;

    uint8_t* d = dst + (size_t)row * dstStride + (size_t)x * 4;
    d[0] = (uint8_t)clamp8(b);
    d[1] = (uint8_t)clamp8(g);
    d[2] = (uint8_t)clamp8(r);
    d[3] = (withAlpha && a) ? (uint8_t)clamp8(a[(size_t)row * yStride + x]) : 255;
}

__global__ void k_planar_to_uyvy(const uint16_t* y, int yStride, const uint16_t* u,
                                 const uint16_t* v, const uint16_t* a, int uvStride,
                                 uint8_t* dst, int dstStride, int width, int height,
                                 int withAlpha)
{
    int cx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= width || row >= height) return;
    uint8_t* d = dst + (size_t)row * dstStride + (size_t)cx * 2;
    d[0] = (uint8_t)clamp8(u[(size_t)row * uvStride + (cx >> 1)]);
    d[1] = (uint8_t)clamp8(y[(size_t)row * yStride + cx + 0]);
    d[2] = (uint8_t)clamp8(v[(size_t)row * uvStride + (cx >> 1)]);
    d[3] = (uint8_t)clamp8(y[(size_t)row * yStride + cx + 1]);
    if (withAlpha && a) {
        // alpha plane follows the UYVY image, half stride
        uint8_t* da = dst + (size_t)(height + row) * dstStride;
        da[cx + 0] = (uint8_t)clamp8(a[(size_t)row * yStride + cx + 0]);
        da[cx + 1] = (uint8_t)clamp8(a[(size_t)row * yStride + cx + 1]);
    }
}

__global__ void k_planar_to_yuy2(const uint16_t* y, int yStride, const uint16_t* u,
                                 const uint16_t* v, int uvStride, uint8_t* dst,
                                 int dstStride, int width, int height)
{
    int cx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= width || row >= height) return;
    uint8_t* d = dst + (size_t)row * dstStride + (size_t)cx * 2;
    d[0] = (uint8_t)clamp8(y[(size_t)row * yStride + cx + 0]);
    d[1] = (uint8_t)clamp8(u[(size_t)row * uvStride + (cx >> 1)]);
    d[2] = (uint8_t)clamp8(y[(size_t)row * yStride + cx + 1]);
    d[3] = (uint8_t)clamp8(v[(size_t)row * uvStride + (cx >> 1)]);
}

__global__ void k_planar_to_p216(const uint16_t* y, int yStride, const uint16_t* u,
                                 const uint16_t* v, const uint16_t* a, int uvStride,
                                 uint16_t* dstY, int dyStride, uint16_t* dstUV,
                                 int duvStride, uint16_t* dstA, int daStride,
                                 int width, int height)
{
    int cx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= width || row >= height) return;
    uint16_t* dy = dstY + (size_t)row * dyStride + cx;
    dy[0] = y[(size_t)row * yStride + cx + 0];
    dy[1] = y[(size_t)row * yStride + cx + 1];
    uint16_t* duv = dstUV + (size_t)row * duvStride + cx;
    duv[0] = u[(size_t)row * uvStride + (cx >> 1)];
    duv[1] = v[(size_t)row * uvStride + (cx >> 1)];
    if (dstA && a) {
        dstA[(size_t)row * daStride + cx + 0] = a[(size_t)row * yStride + cx + 0];
        dstA[(size_t)row * daStride + cx + 1] = a[(size_t)row * yStride + cx + 1];
    }
}

// ---------------------------------------------------------------------------
// Transform: each group of 64 threads computes one 8x8 tile.
__device__ uint8_t c_zigzag[64];   // global for the same reason as c_basis
constexpr int tilesPerBlock = 4;

// Both transform kernels read the basis at an index that depends on the
// thread's own row or column, and the zigzag at its lane. Constant memory
// serves one address per cycle, so a divergent index there is replayed once per
// distinct address: 8 for a basis row, 32 for the zigzag, about 128 replays a
// warp over the two passes. That alone had the address unit at 98-99% of peak
// with every other pipe under 14%
// (docs/benchmarks/2026-12-19-rtx4000ada-transform-tables.md). Copied into
// shared memory once per CUDA block, the same reads are one access each.
//
// Each pass reads eight basis values along one axis at an offset its thread
// fixes, so the copy is laid out along that axis and the eight are one aligned
// run: two vector loads instead of eight scalar ones, and the loads are what
// these kernels are bound by once the address unit is out of the way. The
// forward transform wants the basis as it comes and the inverse wants it
// transposed, which is the only difference between the two copies.
//
// The rows are padded to twelve floats, not eight: the run has to stay 16-byte
// aligned to vectorise, which rules out the nine that would be enough on its
// own, and at eight the threads four apart would share a bank. Twelve is the
// smallest multiple of four that spreads all eight rows over distinct banks.
constexpr int basisStride = 12;

// The intermediate is written across and read down, so it is padded for the
// same two reasons as the basis: twelve keeps the read 16-byte aligned, which
// is what lets eight floats become two loads, and spreads the eight rows over
// distinct banks where eight would put the threads four apart in one.
constexpr int tmpStride = 12;

struct TransformTables {
    float basis[8 * basisStride];
    int   scan[64];             // int, not uint8_t, so a lane-indexed read is
                                // one word per bank rather than four to a bank
};

// Called by all 256 threads, the first 64 of which do the copying. byColumn
// transposes, for the pass that reads down the basis rather than across it.
template <bool byColumn>
__device__ __forceinline__ void load_tables(TransformTables& t, int tid)
{
    if (tid < 64) {
        const int a = tid >> 3, b = tid & 7;
        t.basis[(byColumn ? b : a) * basisStride + (byColumn ? a : b)] = c_basis[tid];
        // The inverse transform takes coefficients in scan order and needs the
        // raster place of each. The forward one ends holding a raster place and
        // needs where that goes in the scan, which is the same table read
        // backwards -- and writing it backwards here saves the forward kernel a
        // whole pass through shared memory to permute its results.
        const int raster = c_zigzag[tid];
        if (byColumn) t.scan[tid] = raster;
        else          t.scan[raster] = tid;
    }
    __syncthreads();
}

// The grid is two-dimensional: one row of tiles per blockIdx.y. Deriving the
// tile's row and column from a flat index instead costs a division by a value
// only known at run time, which the compiler expands to about twenty
// instructions, on every thread of every tile.
__global__ void k_fdct_quant(const uint16_t* plane, int stride, int blocksPerRow,
                             int addVal, const uint16_t* dq,
                             int dcShift, int16_t* out)
{
    __shared__ float tile[tilesPerBlock][64], tmp[tilesPerBlock][8 * tmpStride];
    __shared__ TransformTables tab;
    const int lane = threadIdx.x, group = threadIdx.y;
    load_tables<false>(tab, group * 64 + lane);
    const int bx = blockIdx.x * tilesPerBlock + group, by = blockIdx.y;
    const int block = by * blocksPerRow + bx;
    const int row = lane / 8, col = lane % 8;
    const size_t pixel = (size_t)(by * 8 + row) * stride + bx * 8 + col;
    tile[group][lane] = bx < blocksPerRow ? (float)((int)plane[pixel] + addVal) : 0;
    __syncthreads();
    float sum = 0;
#pragma unroll
    for (int x = 0; x < 8; ++x)
        sum += tile[group][row * 8 + x] * tab.basis[col * basisStride + x];
    // Held transposed: the second pass wants a column of it, and a column at
    // this stride is eight separate shared loads where a row is two vector
    // ones. The scatter costs nothing -- the 32 lanes of a warp still land in
    // 32 distinct banks -- and the summation order is untouched.
    tmp[group][col * tmpStride + row] = sum;
    __syncthreads();
    sum = 0;
#pragma unroll
    for (int y = 0; y < 8; ++y)
        sum += tmp[group][col * tmpStride + y] * tab.basis[row * basisStride + y];
    if (bx >= blocksPerRow) return;
    // This thread holds the coefficient at its own raster place, so it
    // quantises with that place's divisor and writes where the scan puts it.
    // Going the other way round -- picking up another thread's coefficient to
    // write at a fixed place -- is what the shared round trip here used to be
    // for, and the scan table read backwards replaces it.
    int value = round_away(16.0f * sum / (float)dq[lane]);
    if (lane == 0 && dcShift > 0) value = (value + (1 << (dcShift - 1))) >> dcShift;
    out[(size_t)block * 64 + tab.scan[lane]] =
        (int16_t)(value < -32768 ? -32768 : value > 32767 ? 32767 : value);
}

// Two-dimensional grid, for the reason given on k_fdct_quant.
__global__ void k_dequant_idct(const int16_t* in, const uint16_t* dq, int dcShift,
                               int maxVal, int addVal, uint16_t* plane, int stride,
                               int blocksPerRow)
{
    __shared__ float tile[tilesPerBlock][64], tmp[tilesPerBlock][8 * tmpStride];
    __shared__ TransformTables tab;
    const int lane = threadIdx.x, group = threadIdx.y;
    load_tables<true>(tab, group * 64 + lane);
    const int bx = blockIdx.x * tilesPerBlock + group, by = blockIdx.y;
    const int block = by * blocksPerRow + bx;
    const int row = lane / 8, col = lane % 8;
    const int raster = tab.scan[lane];
    int value = bx < blocksPerRow ? in[(size_t)block * 64 + lane] : 0;
    if (lane == 0 && dcShift > 0) value *= 1 << dcShift;
    tile[group][raster] = (float)value * (float)dq[raster] * (1.0f / 16.0f);
    __syncthreads();
    float sum = 0;
#pragma unroll
    for (int u = 0; u < 8; ++u)
        sum += tile[group][row * 8 + u] * tab.basis[col * basisStride + u];
    // Transposed, for the reason given in k_fdct_quant.
    tmp[group][col * tmpStride + row] = sum;
    __syncthreads();
    if (bx >= blocksPerRow) return;
    sum = 0;
#pragma unroll
    for (int v = 0; v < 8; ++v)
        sum += tmp[group][col * tmpStride + v] * tab.basis[row * basisStride + v];
    int sample = round_away(sum + (float)addVal);
    size_t pixel = (size_t)(by * 8 + row) * stride + bx * 8 + col;
    plane[pixel] = (uint16_t)(sample < 0 ? 0 : sample > maxVal ? maxVal : sample);
}

// ---------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------

void set_basis(const float* basis)
{
    cudaMemcpyToSymbol(c_basis, basis, 64 * sizeof(float));
}

void set_zigzag(const uint8_t* zigzag)
{
    cudaMemcpyToSymbol(c_zigzag, zigzag, 64);
}

bool device_available()
{
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return false;
    return n > 0;
}

int device_count()
{
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

void* host_alloc(size_t bytes)
{
    void* p = nullptr;
    if (!bytes || cudaHostAlloc(&p, bytes, cudaHostAllocDefault) != cudaSuccess) return nullptr;
    return p;
}

void host_free(void* p)
{
    if (p) cudaFreeHost(p);
}

namespace {

inline dim3 grid_pairs(int width, int height, int tx, int ty)
{
    int px = (width + 1) / 2;
    return dim3((unsigned)((px + tx - 1) / tx), (unsigned)((height + ty - 1) / ty));
}

inline dim3 grid_pixels(int width, int height, int tx, int ty)
{
    return dim3((unsigned)((width + tx - 1) / tx), (unsigned)((height + ty - 1) / ty));
}

} // namespace

void launch_bgra_to_planar(const uint8_t* src, int srcStride, PlanarYUV dst,
                           int width, int height, int withAlpha, const int* colorConst,
                           void* stream)
{
    dim3 block(64, 2), grid = grid_pairs(width, height, 64, 2);
    k_bgra_to_planar<<<grid, block, 0, (cudaStream_t)stream>>>(
        src, srcStride, dst.y, dst.yStride, dst.u, dst.v, dst.a, dst.uvStride,
        width, height, withAlpha, (int*)colorConst);
}

void launch_uyvy_to_planar(const uint8_t* src, int srcStride, PlanarYUV dst,
                           int width, int height, void* stream)
{
    dim3 block(64, 2), grid = grid_pairs(width, height, 64, 2);
    k_uyvy_to_planar<<<grid, block, 0, (cudaStream_t)stream>>>(
        src, srcStride, dst.y, dst.yStride, dst.u, dst.v, dst.uvStride, width, height);
}

void launch_yuy2_to_planar(const uint8_t* src, int srcStride, PlanarYUV dst,
                           int width, int height, void* stream)
{
    dim3 block(64, 2), grid = grid_pairs(width, height, 64, 2);
    k_yuy2_to_planar<<<grid, block, 0, (cudaStream_t)stream>>>(
        src, srcStride, dst.y, dst.yStride, dst.u, dst.v, dst.uvStride, width, height);
}

void launch_p216_to_planar(const uint16_t* srcY, int yStride, const uint16_t* srcUV,
                           int uvStride, const uint16_t* srcA, PlanarYUV dst,
                           int width, int height, void* stream)
{
    dim3 block(64, 2), grid = grid_pairs(width, height, 64, 2);
    k_p216_to_planar<<<grid, block, 0, (cudaStream_t)stream>>>(
        srcY, yStride, srcUV, uvStride, dst.y, dst.yStride, dst.u, dst.v, dst.uvStride,
        width, height, srcA, dst.a, dst.aStride);
}

void launch_nv12_to_planar(const uint8_t* srcY, int yStride, const uint8_t* srcUV,
                           int uvStride, PlanarYUV dst, int width, int height,
                           void* stream)
{
    dim3 block(64, 2), grid = grid_pairs(width, height, 64, 2);
    k_nv12_to_planar<<<grid, block, 0, (cudaStream_t)stream>>>(
        srcY, yStride, srcUV, uvStride, dst.y, dst.yStride, dst.u, dst.v, dst.uvStride,
        width, height);
}

void launch_planar_copy_u8(const uint8_t* src, int srcStride, uint16_t* dst,
                           int dstStride, int width, int height, void* stream)
{
    dim3 block(32, 8), grid = grid_pixels(width, height, 32, 8);
    k_planar_copy_u8<<<grid, block, 0, (cudaStream_t)stream>>>(src, srcStride, dst,
                                                               dstStride, width, height);
}

void launch_plane_to_u8(const uint16_t* src, int srcStride, uint8_t* dst, int dstStride,
                        int width, int height, int clampTo, void* stream)
{
    dim3 block(32, 8), grid = grid_pixels(width, height, 32, 8);
    k_plane_to_u8<<<grid, block, 0, (cudaStream_t)stream>>>(src, srcStride, dst, dstStride,
                                                            width, height, clampTo);
}

void launch_plane_to_u16(const uint16_t* src, int srcStride, uint16_t* dst, int dstStride,
                         int width, int height, int clampTo, void* stream)
{
    dim3 block(32, 8), grid = grid_pixels(width, height, 32, 8);
    k_plane_to_u16<<<grid, block, 0, (cudaStream_t)stream>>>(src, srcStride, dst, dstStride,
                                                             width, height, clampTo);
}

void launch_uv420_to_planar(const uint8_t* srcU, const uint8_t* srcV, int srcStride,
                            uint16_t* u, uint16_t* v, int uvStride, int width,
                            int height, void* stream)
{
    dim3 block(32, 8), grid((unsigned)((width / 2 + 31) / 32), (unsigned)((height + 7) / 8));
    k_uv420_to_planar<<<grid, block, 0, (cudaStream_t)stream>>>(srcU, srcV, srcStride, u, v,
                                                                uvStride, width, height);
}

void launch_planar_to_bgra(PlanarYUV src, const uint16_t* a, uint8_t* dst, int dstStride,
                           int width, int height, int withAlpha, const int* table,
                           void* stream)
{
    dim3 block(32, 8), grid = grid_pixels(width, height, 32, 8);
    k_planar_to_bgra<<<grid, block, 0, (cudaStream_t)stream>>>(
        src.y, src.yStride, src.u, src.v, a, src.uvStride, dst, dstStride, width, height,
        withAlpha, (int*)table);
}

void launch_planar_to_uyvy(PlanarYUV src, uint8_t* dst, int dstStride, int width,
                           int height, int withAlpha, void* stream)
{
    dim3 block(64, 2), grid = grid_pairs(width, height, 64, 2);
    k_planar_to_uyvy<<<grid, block, 0, (cudaStream_t)stream>>>(
        src.y, src.yStride, src.u, src.v, src.a, src.uvStride, dst, dstStride, width,
        height, withAlpha);
}

void launch_planar_to_yuy2(PlanarYUV src, uint8_t* dst, int dstStride, int width,
                           int height, void* stream)
{
    dim3 block(64, 2), grid = grid_pairs(width, height, 64, 2);
    k_planar_to_yuy2<<<grid, block, 0, (cudaStream_t)stream>>>(
        src.y, src.yStride, src.u, src.v, src.uvStride, dst, dstStride, width, height);
}

void launch_planar_to_p216(PlanarYUV src, uint16_t* dstY, int dyStride, uint16_t* dstUV,
                           int duvStride, uint16_t* dstA, int daStride, int width,
                           int height, void* stream)
{
    dim3 block(64, 2), grid = grid_pairs(width, height, 64, 2);
    k_planar_to_p216<<<grid, block, 0, (cudaStream_t)stream>>>(
        src.y, src.yStride, src.u, src.v, src.a, src.uvStride, dstY, dyStride, dstUV,
        duvStride, dstA, daStride, width, height);
}

void launch_fdct_quant(const uint16_t* plane, int stride, int blocksPerRow,
                       int blockCount, int addVal, const uint16_t* dq, int dcShift,
                       int16_t* out, void* stream)
{
    if (blocksPerRow <= 0 || blockCount <= 0) return;
    dim3 grid((unsigned)((blocksPerRow + tilesPerBlock - 1) / tilesPerBlock),
              (unsigned)(blockCount / blocksPerRow));
    k_fdct_quant<<<grid, dim3(64, tilesPerBlock), 0, (cudaStream_t)stream>>>(
        plane, stride, blocksPerRow, addVal, dq, dcShift, out);
}

void launch_dequant_idct(const int16_t* in, const uint16_t* dq, int dcShift,
                         int maxVal, int addVal, uint16_t* plane, int stride,
                         int blocksPerRow, int blockCount, void* stream)
{
    if (blocksPerRow <= 0 || blockCount <= 0) return;
    dim3 grid((unsigned)((blocksPerRow + tilesPerBlock - 1) / tilesPerBlock),
              (unsigned)(blockCount / blocksPerRow));
    k_dequant_idct<<<grid, dim3(64, tilesPerBlock), 0, (cudaStream_t)stream>>>(
        in, dq, dcShift, maxVal, addVal, plane, stride, blocksPerRow);
}

} // namespace cuda
} // namespace vmx

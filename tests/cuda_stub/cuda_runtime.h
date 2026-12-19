/*
 * Minimal CUDA runtime shim used ONLY to syntax-check the kernels on machines
 * without a CUDA toolkit (see tools/check_cuda_syntax.sh). It is never linked
 * into a real build: CMake compiles the .cu files with nvcc when it is
 * available and omits them otherwise.
 */
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

// --- language keywords -----------------------------------------------------
// With nvcc these come from crt/host_defines.h. Under clang's CUDA front end
// they must be expressed as attributes; in plain C++ they are no-ops.
#if defined(__CUDACC__)
// nothing: nvcc supplies them
#elif defined(__CUDA__)
#ifndef __device__
#define __device__ __attribute__((device))
#endif
#ifndef __global__
#define __global__ __attribute__((global))
#endif
#ifndef __host__
#define __host__ __attribute__((host))
#endif
#ifndef __constant__
#define __constant__ __attribute__((constant))
#endif
#ifndef __shared__
#define __shared__ __attribute__((shared))
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#endif
#else
#define __launch_bounds__(...)
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __constant__
#define __shared__
#endif

// --- built-in variables ----------------------------------------------------
struct uint3_shim { unsigned x, y, z; };
extern uint3_shim blockIdx, blockDim, threadIdx;

struct dim3 {
    unsigned x, y, z;
    dim3() : x(1), y(1), z(1) {}
    dim3(unsigned a) : x(a), y(1), z(1) {}
    dim3(unsigned a, unsigned b) : x(a), y(b), z(1) {}
    dim3(unsigned a, unsigned b, unsigned c) : x(a), y(b), z(c) {}
};

// --- types -----------------------------------------------------------------
typedef struct CUstream_st* cudaStream_t;
enum cudaError_t { cudaSuccess = 0, cudaErrorUnknown = 1 };
enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3
};
enum cudaStreamFlags { cudaStreamDefault = 0, cudaStreamNonBlocking = 1 };
enum cudaHostAllocFlags { cudaHostAllocDefault = 0 };
enum cudaEventFlags { cudaEventDefault = 0, cudaEventDisableTiming = 2 };
typedef struct CUevent_st* cudaEvent_t;

// --- API -------------------------------------------------------------------
cudaError_t cudaMalloc(void** p, size_t n);
cudaError_t cudaFree(void* p);
cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t st);
cudaError_t cudaMemset(void* p, int v, size_t n);
cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind k);
cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t st);
cudaError_t cudaMemcpy2DAsync(void* d, size_t dpitch, const void* s, size_t spitch,
                              size_t w, size_t h, cudaMemcpyKind k, cudaStream_t st);
cudaError_t cudaMemcpyToSymbol(const void* sym, const void* src, size_t n);
cudaError_t cudaHostAlloc(void** p, size_t n, unsigned flags);
cudaError_t cudaFreeHost(void* p);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned flags);
cudaError_t cudaEventDestroy(cudaEvent_t ev);
cudaError_t cudaEventRecord(cudaEvent_t ev, cudaStream_t st);
cudaError_t cudaEventSynchronize(cudaEvent_t ev);
cudaError_t cudaStreamWaitEvent(cudaStream_t st, cudaEvent_t ev, unsigned flags);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* st, unsigned flags);
cudaError_t cudaStreamDestroy(cudaStream_t st);
cudaError_t cudaStreamSynchronize(cudaStream_t st);
cudaError_t cudaGetDeviceCount(int* n);
cudaError_t cudaGetLastError();
const char* cudaGetErrorString(cudaError_t e);

// Launch bookkeeping used by clang's CUDA mode when compiling for the host.
struct dim3_launch_shim;
unsigned long long cudaConfigureCall(dim3 grid, dim3 block, size_t shared = 0,
                                     cudaStream_t stream = 0);
template <typename... Args>
int cudaSetupArgument(Args... args)
{
    return 0;
}
cudaError_t cudaLaunch(const void* func);

// --- vector types ----------------------------------------------------------
struct int2 { int x, y; };
struct int4 { int x, y, z, w; };
struct ushort4 { unsigned short x, y, z, w; };

__device__ __host__ inline int4 __ldg(const int4* p) { return *p; }
__device__ __host__ inline int2 __ldg(const int2* p) { return *p; }

// --- device intrinsics -----------------------------------------------------
__device__ __host__ inline uint64_t __bswap64(uint64_t v)
{
    uint64_t r = 0;
    for (int i = 0; i < 8; i++) r = (r << 8) | ((v >> (i * 8)) & 0xff);
    return r;
}
__device__ __host__ inline int __clz(unsigned v) { return v ? __builtin_clz(v) : 32; }
__device__ __host__ inline int __clzll(unsigned long long v) { return v ? __builtin_clzll(v) : 64; }
__device__ __host__ inline int __ffsll(long long v) { return __builtin_ffsll(v); }
__device__ __host__ inline int __ffs(int v) { return __builtin_ffs(v); }
__device__ __host__ inline unsigned __ldg(const unsigned* p) { return *p; }
// Byte gather and funnel shift, with the real semantics: the decoder's reader
// leans on them, so a wrong shape here would hide a wrong call there.
__device__ __host__ inline unsigned __byte_perm(unsigned a, unsigned b, unsigned s)
{
    unsigned r = 0;
    for (int i = 0; i < 4; i++) {
        int sel = (int)((s >> (4 * i)) & 7);
        unsigned src = (sel < 4) ? a : b;
        r |= ((src >> (8 * (sel & 3))) & 0xff) << (8 * i);
    }
    return r;
}
__device__ __host__ inline unsigned __funnelshift_l(unsigned lo, unsigned hi, unsigned s)
{
    s &= 31;
    return s ? ((hi << s) | (lo >> (32 - s))) : hi;
}

// Warp primitives. Only their shapes matter here: a host-only syntax check
// never runs them, and a one-lane "warp" makes the identities below the
// sensible answers.
__device__ __host__ inline void __syncwarp(unsigned mask = 0xffffffffu) { (void)mask; }
__device__ __host__ inline unsigned __activemask() { return 0xffffffffu; }
__device__ __host__ inline unsigned __ballot_sync(unsigned mask, int pred)
{
    return pred ? mask : 0u;
}
__device__ __host__ inline int __any_sync(unsigned mask, int pred) { (void)mask; return pred; }
__device__ __host__ inline int __all_sync(unsigned mask, int pred) { (void)mask; return pred; }
template <typename T>
__device__ __host__ inline T __shfl_sync(unsigned mask, T v, int src, int width = 32)
{
    (void)mask; (void)src; (void)width; return v;
}
template <typename T>
__device__ __host__ inline T __shfl_up_sync(unsigned mask, T v, unsigned delta, int width = 32)
{
    (void)mask; (void)delta; (void)width; return v;
}
template <typename T>
__device__ __host__ inline T __shfl_down_sync(unsigned mask, T v, unsigned delta, int width = 32)
{
    (void)mask; (void)delta; (void)width; return v;
}
template <typename T>
__device__ __host__ inline T __shfl_xor_sync(unsigned mask, T v, int lanemask, int width = 32)
{
    (void)mask; (void)lanemask; (void)width; return v;
}

// Atomics, likewise shape-only.
__device__ __host__ inline unsigned atomicOr(unsigned* a, unsigned v)
{
    unsigned old = *a; *a = old | v; return old;
}
__device__ __host__ inline int atomicOr(int* a, int v)
{
    int old = *a; *a = old | v; return old;
}
__device__ __host__ inline unsigned atomicAdd(unsigned* a, unsigned v)
{
    unsigned old = *a; *a = old + v; return old;
}
__device__ __host__ inline int atomicAdd(int* a, int v)
{
    int old = *a; *a = old + v; return old;
}

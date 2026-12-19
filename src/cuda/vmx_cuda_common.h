#pragma once
#include <stdint.h>
#include <stddef.h>

// Plain-C++ interface to the CUDA kernels. Host code never includes CUDA
// headers; streams are passed as void*.
namespace vmx {
namespace cuda {

// The format's plane limit, as vmx_internal.h's MAX_PLANES; repeated here so
// the device translation units do not have to pull in the host header.
constexpr int MAX_PLANES = 4;

void set_basis(const float* basis);     // 64 floats, row-major [u*8+x]
void set_zigzag(const uint8_t* zigzag); // 64 bytes
bool device_available();
int  device_count();

// Page-locked host memory. A caller's frame buffer that is pageable forces the
// driver to stage every upload and download through its own pinned buffer,
// which is what makes the library's cudaMemcpyAsync on it block; see
// docs/optimisation-plan.md item 6.
void* host_alloc(size_t bytes);
void  host_free(void* p);

// --- colour conversion (packed -> planar) ---------------------------------
struct PlanarYUV {
    uint16_t* y; int yStride;
    uint16_t* u; uint16_t* v; int uvStride;
    uint16_t* a; int aStride;
};

void launch_bgra_to_planar(const uint8_t* src, int srcStride, PlanarYUV dst,
                           int width, int height, int withAlpha, const int* colorConst,
                           void* stream);
void launch_uyvy_to_planar(const uint8_t* src, int srcStride, PlanarYUV dst,
                           int width, int height, void* stream);
void launch_yuy2_to_planar(const uint8_t* src, int srcStride, PlanarYUV dst,
                           int width, int height, void* stream);
void launch_p216_to_planar(const uint16_t* srcY, int yStride, const uint16_t* srcUV,
                           int uvStride, const uint16_t* srcA, PlanarYUV dst,
                           int width, int height, void* stream);
void launch_nv12_to_planar(const uint8_t* srcY, int yStride, const uint8_t* srcUV,
                           int uvStride, PlanarYUV dst, int width, int height,
                           void* stream);
void launch_planar_copy_u8(const uint8_t* src, int srcStride, uint16_t* dst,
                           int dstStride, int width, int height, void* stream);
void launch_uv420_to_planar(const uint8_t* srcU, const uint8_t* srcV, int srcStride,
                            uint16_t* u, uint16_t* v, int uvStride, int width,
                            int height, void* stream);

// --- native-width planar output (16 bit planes -> 8 or 16 bit samples) -----
// clampTo <= 0 clamps nothing.
void launch_plane_to_u8(const uint16_t* src, int srcStride, uint8_t* dst, int dstStride,
                        int width, int height, int clampTo, void* stream);
void launch_plane_to_u16(const uint16_t* src, int srcStride, uint16_t* dst, int dstStride,
                         int width, int height, int clampTo, void* stream);

// --- colour conversion (planar -> packed) ---------------------------------
void launch_planar_to_bgra(PlanarYUV src, const uint16_t* a, uint8_t* dst, int dstStride,
                           int width, int height, int withAlpha, const int* table,
                           void* stream);
void launch_planar_to_uyvy(PlanarYUV src, uint8_t* dst, int dstStride, int width,
                           int height, int withAlpha, void* stream);
void launch_planar_to_yuy2(PlanarYUV src, uint8_t* dst, int dstStride, int width,
                           int height, void* stream);
void launch_planar_to_p216(PlanarYUV src, uint16_t* dstY, int dyStride, uint16_t* dstUV,
                           int duvStride, uint16_t* dstA, int daStride, int width,
                           int height, void* stream);

// --- transform -------------------------------------------------------------
void launch_fdct_quant(const uint16_t* plane, int stride, int blocksPerRow,
                       int blockCount, int addVal, const uint16_t* dq, int dcShift,
                       int16_t* out, void* stream);
void launch_dequant_idct(const int16_t* in, const uint16_t* dq,
                         int dcShift, int maxVal, int addVal, uint16_t* plane,
                         int stride, int blocksPerRow, int blockCount, void* stream);

// --- entropy ---------------------------------------------------------------
// One thread per (slice, plane) writing into its own region.
struct EncodeStream {
    const int16_t* coeffs;      // device pointer to this plane's slice coefficients
    int nBlocks;
    uint8_t* dcOut; size_t dcCap;
    uint8_t* acOut; size_t acCap;
    uint32_t* lengths;          // [0] = dc bytes, [1] = ac bytes
};

struct PayloadOffsets {
    size_t dc, ac;
};
struct PacketHeader {
    uint8_t data[5];
    int length;
};
// Builds the whole VMX1 packet in `dst`: header, the per-slice DC section,
// then the AC section. `result` is two uint32 on the device: the packet's byte
// length, zero if it did not fit or a stream overflowed its arena, and the
// prefix of it a 1/8 preview needs.
void launch_pack_packet(const EncodeStream* streams, PayloadOffsets* offsets, int slices,
                        int planes, PacketHeader header, uint8_t* dst, int capacity,
                        uint32_t* result, void* stream);
void launch_pack_payload(const EncodeStream* streams, const PayloadOffsets* offsets,
                         int count, uint8_t* packed, void* stream);

void launch_entropy_encode(const EncodeStream* streams, int count, void* stream);

// Separate DC and AC workers per slice walk byte-aligned planes in order.
// Plane segment lengths are only known after parsing, so planes cannot be
// decoded independently.
struct DecodeStream {
    const uint8_t* dcIn; size_t dcLen;
    const uint8_t* acIn; size_t acLen;
    int16_t* coeff[MAX_PLANES]; // per plane: this slice's first coefficient block
    int nBlocks[MAX_PLANES];    // per plane: blocks in this 16 row slice
    int planes;
};

void launch_entropy_decode(const DecodeStream* streams, int slices, void* stream);

} // namespace cuda
} // namespace vmx

/*
 * Device-side entropy coding for VMX1.
 *
 * A worker encodes one slice/plane pair. A second kernel gathers the
 * byte-aligned plane segments into a contiguous payload for readback.
 * Independent DC and AC readers decode each slice. Each reader walks the
 * planes in order since their lengths are implicit in the stream.
 */
#include <cuda_runtime.h>
#include <cstdint>

#include "vmx_cuda_common.h"
#include "vmx_device.cuh"

namespace vmx {
namespace cuda {

__global__ void k_entropy_encode(const EncodeStream* streams, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const EncodeStream s = streams[i];

    BitWriter dcw, acw;
    dcw.reset(s.dcOut, s.dcCap);
    acw.reset(s.acOut, s.acCap);

    int32_t dcPred = 0;
    uint32_t numZeros = 0;

    // Coefficients are consumed eight at a time. That keeps only one 16 byte
    // vector live per thread (low register pressure, no local array) while
    // still counting zero runs across the whole plane, exactly like the
    // reference coder.
    for (int b = 0; b < s.nBlocks; b++) {
        const int4* src = (const int4*)(s.coeffs + (size_t)b * 64);

        int16_t dc = (int16_t)(__ldg(src) .x & 0xffff);
        dcw.put_dc_delta((int32_t)dc - dcPred);
        dcPred = dc;

        int pos = 0;
#pragma unroll
        for (int g = 0; g < 8; g++) {
            int4 q = __ldg(src + g);
            int16_t c[8];
            c[0] = (int16_t)(q.x & 0xffff); c[1] = (int16_t)(q.x >> 16);
            c[2] = (int16_t)(q.y & 0xffff); c[3] = (int16_t)(q.y >> 16);
            c[4] = (int16_t)(q.z & 0xffff); c[5] = (int16_t)(q.z >> 16);
            c[6] = (int16_t)(q.w & 0xffff); c[7] = (int16_t)(q.w >> 16);

            unsigned mask = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                int idx = g * 8 + k;
                if (idx == 0) continue;          // DC lives in the other stream
                mask |= (unsigned)(c[k] != 0) << k;
            }

            while (mask) {
                int k = __ffs((int)mask) - 1;
                int idx = g * 8 + k;
                numZeros += (uint32_t)(idx - pos);
                if (numZeros) { acw.put_zero_run(numZeros); numZeros = 0; }
                acw.put_value(to_sm1(c[k]));
                pos = idx + 1;
                mask &= mask - 1;
            }
        }
        numZeros += (uint32_t)(64 - pos);
    }
    if (numZeros) acw.put_zero_run(numZeros);

    acw.finish();
    dcw.finish();

    s.lengths[0] = (uint32_t)dcw.bytes();
    s.lengths[1] = (uint32_t)acw.bytes();
    s.lengths[2] = dcw.over || acw.over;
}

// VMX1 stores DC and AC separately. Each reader advances independently
// through the byte-aligned planes. The coefficient buffer starts cleared.
__global__ void k_entropy_decode(const DecodeStream* streams)
{
    const DecodeStream& s = streams[blockIdx.x];
    bool ac = blockIdx.y != 0;
    BitReader reader;
    reader.reset(ac ? s.acIn : s.dcIn, ac ? s.acLen : s.dcLen);
    for (int p = 0; p < s.planes; ++p) {
        int16_t* out = s.coeff[p];
        if (ac) {
            if (!s.acLen) return;  // DC-only preview
            int count = s.nBlocks[p] * 64;
            int pos = 0;
            while (pos < count) {
                int zeros;
                int32_t value;
                if (reader.get_ac_symbol(&zeros, &value)) {
                    if (pos % 64 != 0) out[pos] = (int16_t)value;
                    ++pos;
                } else {
                    if (zeros <= 0 || zeros > count - pos) return;
                    pos += zeros;
                }
            }
        } else {
            int32_t pred = 0;
            for (int b = 0; b < s.nBlocks[p]; ++b) {
                pred += reader.get_dc_delta();
                out[(size_t)b * 64] = (int16_t)pred;
            }
        }
        reader.align_plane();
    }
}

// ---------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------

// One block copies one contiguous plane segment. Offsets are in VMX1 order.
__global__ void k_pack_payload(const EncodeStream* streams, const PayloadOffsets* offsets,
                               uint8_t* packed, const uint32_t* packetSize)
{
    if (packetSize && !*packetSize) return;
    int i = blockIdx.x;
    const EncodeStream& s = streams[i];
    bool ac = blockIdx.y != 0;
    const uint8_t* src = ac ? s.acOut : s.dcOut;
    uint8_t* dst = packed + (ac ? offsets[i].ac : offsets[i].dc);
    uint32_t bytes = s.lengths[ac ? 1 : 0];
    for (uint32_t k = threadIdx.x; k < bytes; k += blockDim.x) dst[k] = src[k];
}

// Only the prefix calculation is serial. The following grid copies the payloads.
__global__ void k_packet_layout(const EncodeStream* streams, PayloadOffsets* offsets,
                                int slices, int planes, PacketHeader header, uint8_t* dst,
                                size_t capacity, uint32_t* result)
{
    *result = 0;
    size_t pos = header.length;
    if (pos > capacity) return;
    for (int i = 0; i < header.length; ++i) dst[i] = header.data[i];
    for (int ac = 0; ac < 2; ++ac) {
        for (int slice = 0; slice < slices; ++slice) {
            size_t prefix = pos;
            pos += 4;
            for (int p = 0; p < planes; ++p) {
                int i = slice * planes + p;
                if (streams[i].lengths[2]) return;
                if (ac) offsets[i].ac = pos;
                else offsets[i].dc = pos;
                pos += streams[i].lengths[ac];
            }
            if (pos > capacity) return;
            uint32_t len = (uint32_t)(pos - prefix - 4);
            for (int b = 0; b < 4; ++b) dst[prefix + b] = (uint8_t)(len >> (8 * b));
        }
    }
    *result = (uint32_t)pos;
}

void launch_pack_packet(const EncodeStream* streams, PayloadOffsets* offsets, int slices,
                        int planes, PacketHeader header, uint8_t* dst, int capacity,
                        uint32_t* result, void* stream)
{
    k_packet_layout<<<1, 1, 0, (cudaStream_t)stream>>>(streams, offsets, slices, planes,
                                                        header, dst, capacity, result);
    k_pack_payload<<<dim3(slices * planes, 2), 128, 0, (cudaStream_t)stream>>>(
        streams, offsets, dst, result);
}

void launch_pack_payload(const EncodeStream* streams, const PayloadOffsets* offsets,
                         int count, uint8_t* packed, void* stream)
{
    k_pack_payload<<<dim3(count, 2), 128, 0, (cudaStream_t)stream>>>(streams, offsets, packed, nullptr);
}

void launch_entropy_encode(const EncodeStream* streams, int count, void* stream)
{
    if (count <= 0) return;
    int threads = 128;
    int blocks = (count + threads - 1) / threads;
    k_entropy_encode<<<blocks, threads, 0, (cudaStream_t)stream>>>(streams, count);
}

void launch_entropy_decode(const DecodeStream* streams, int slices, void* stream)
{
    if (slices <= 0) return;
    k_entropy_decode<<<dim3(slices, 2), 1, 0, (cudaStream_t)stream>>>(streams);
}

} // namespace cuda
} // namespace vmx

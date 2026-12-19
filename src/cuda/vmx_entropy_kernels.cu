/*
 * Device-side entropy coding for VMX1.
 *
 * A warp encodes one slice/plane pair, 32 coefficients a step. A second kernel gathers the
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

// ---------------------------------------------------------------------------
// Warp-cooperative entropy encode
// ---------------------------------------------------------------------------
//
// One warp encodes one slice/plane stream. VMX1 carries no coding context --
// put_zero_run(n) is 2*bits(n) bits and put_value(v) is 2*bits(v)-1, each a
// function of its own value alone -- so 32 lanes can take 32 consecutive
// coefficients, settle their codewords independently and concatenate them with
// a prefix sum. k_fdct_quant already writes out[block * 64 + i] in scan order,
// which is coding order, so the lanes of a step read 32 contiguous int16.
//
// Bits land MSB first in a staging buffer of 32-bit words in shared memory,
// one per warp. Complete words are flushed big-endian, the byte order
// BitWriter produces. The buffer holds the partial word in sh[0] and zeros
// elsewhere between steps, so no step has to clear it.

#define VMX_WARP_SH_WORDS 72   // ceil((31 + 32 lanes * 65 bits) / 32)

__device__ __forceinline__ uint32_t warp_scan_excl(uint32_t v, uint32_t* sum)
{
    const int lane = threadIdx.x & 31;
    uint32_t x = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t y = __shfl_up_sync(0xffffffffu, x, d);
        if (lane >= d) x += y;
    }
    *sum = __shfl_sync(0xffffffffu, x, 31);
    return x - v;
}

struct WarpWriter {
    uint8_t*  out;
    size_t    cap;
    uint32_t* sh;
    uint32_t  total;     // bits appended so far; sh[0] holds bit total & ~31
    int       lane;
    bool      over;

    __device__ __forceinline__ void reset(uint8_t* o, size_t c, uint32_t* s, int l)
    {
        out = o; cap = c; sh = s; total = 0; lane = l; over = false;
        // The whole buffer, not just sh[0]: append() ORs into it and carries
        // sh[k] down to sh[0], so every word it can reach has to start clear.
        for (int i = l; i < VMX_WARP_SH_WORDS; i += 32) s[i] = 0;
        __syncwarp();
    }

    // A codeword of at most 33 bits at a bit offset within the staging buffer.
    __device__ __forceinline__ void put_bits(uint32_t rel, uint64_t code, int len)
    {
        if (len <= 0) return;
        const int w = (int)(rel >> 5), r = (int)(rel & 31);
        const uint64_t ins = code << (64 - r - len);
        const uint32_t hi = (uint32_t)(ins >> 32), lo = (uint32_t)ins;
        if (hi) atomicOr(&sh[w], hi);
        if (lo) atomicOr(&sh[w + 1], lo);
    }

    __device__ __forceinline__ void store_word(size_t off, uint32_t w)
    {
        if (off + 4 <= cap) {
            out[off + 0] = (uint8_t)(w >> 24);
            out[off + 1] = (uint8_t)(w >> 16);
            out[off + 2] = (uint8_t)(w >> 8);
            out[off + 3] = (uint8_t)w;
        } else {
            over = true;
            for (int i = 0; i < 4; i++)
                if (off + (size_t)i < cap) out[off + (size_t)i] = 0;
        }
    }

    // Appends every lane's codewords in lane order, (c0,l0) before (c1,l1).
    // Warp-uniform: a lane with nothing to say passes zero lengths.
    __device__ __forceinline__ void append(uint64_t c0, int l0, uint64_t c1, int l1)
    {
        uint32_t stepBits;
        const uint32_t pfx = warp_scan_excl((uint32_t)(l0 + l1), &stepBits);
        if (!stepBits) return;

        const uint32_t rel = (total & 31u) + pfx;
        put_bits(rel, c0, l0);
        put_bits(rel + (uint32_t)l0, c1, l1);
        __syncwarp();

        const uint32_t word0 = total >> 5;
        const uint32_t k = ((total + stepBits) >> 5) - word0;   // words now final
        for (uint32_t i = (uint32_t)lane; i < k; i += 32) {
            store_word((size_t)(word0 + i) * 4, sh[i]);
            sh[i] = 0;
        }
        __syncwarp();
        if (lane == 0 && k) { sh[0] = sh[k]; sh[k] = 0; }
        __syncwarp();
        total += stepBits;
    }

    // Writes the trailing partial byte(s) and returns the stream's byte length,
    // the same ceil(bits / 8) the serial BitWriter reports.
    __device__ __forceinline__ uint32_t finish()
    {
        const uint32_t rem = total & 31u;
        if (lane == 0 && rem) {
            const uint32_t w = sh[0];
            const size_t off = (size_t)(total >> 5) * 4;
            const int nb = (int)((rem + 7) / 8);
            for (int i = 0; i < nb; i++) {
                if (off + (size_t)i < cap) out[off + (size_t)i] = (uint8_t)(w >> (24 - 8 * i));
                else over = true;
            }
        }
        __syncwarp();
        return (total + 7) / 8;
    }
};

__global__ __launch_bounds__(256) void k_entropy_encode(const EncodeStream* streams, int count)
{
    extern __shared__ uint32_t shAll[];
    const int lane = threadIdx.x & 31;
    const int warp = (int)(threadIdx.x >> 5);
    const int sid = blockIdx.x * (int)(blockDim.x >> 5) + warp;
    if (sid >= count) return;                 // whole warps, so no split warp

    const EncodeStream s = streams[sid];
    uint32_t* sh = shAll + (size_t)warp * VMX_WARP_SH_WORDS;
    WarpWriter w;

    // DC: a delta is dc[b] - dc[b-1] with no feedback, so lane b needs only its
    // own DC and its neighbour's.
    w.reset(s.dcOut, s.dcCap, sh, lane);
    int32_t prevTail = 0;
    for (int base = 0; base < s.nBlocks; base += 32) {
        const int b = base + lane;
        const int32_t dc = (b < s.nBlocks) ? (int32_t)s.coeffs[(size_t)b * 64] : 0;
        int32_t prev = __shfl_up_sync(0xffffffffu, dc, 1);
        if (lane == 0) prev = prevTail;
        uint64_t code = 0; int len = 0;
        if (b < s.nBlocks) {
            const int32_t d = dc - prev;
            if (d == 0) { code = 3; len = 2; }
            else { const int32_t sm = to_sm1(d); len = 2 * bits_for(sm) - 1; code = (uint64_t)sm; }
        }
        w.append(code, len, 0, 0);
        prevTail = __shfl_sync(0xffffffffu, dc, 31);
    }
    const uint32_t dcBytes = w.finish();
    const bool dcOver = __any_sync(0xffffffffu, w.over);

    // AC: zero runs and values, runs carried across block boundaries. Position
    // 0 of a block belongs to the DC stream but still counts as a zero here,
    // exactly as the reference coder counts it.
    w.reset(s.acOut, s.acCap, sh, lane);
    const int n = s.nBlocks * 64;             // a multiple of 32: no ragged step
    uint32_t carry = 0;                       // zeros pending before this step
    for (int base = 0; base < n; base += 32) {
        const int idx = base + lane;
        const int16_t c = ((idx & 63) != 0) ? s.coeffs[idx] : (int16_t)0;
        const unsigned nz = __ballot_sync(0xffffffffu, c != 0);
        uint64_t rc = 0, vc = 0; int rl = 0, vl = 0;
        if (c != 0) {
            const unsigned below = nz & ((1u << lane) - 1u);
            const uint32_t run = below ? (uint32_t)(lane - (31 - __clz((int)below)) - 1)
                                       : carry + (uint32_t)lane;
            if (run) {
                const int bc = bits_for((int32_t)run);
                rl = 2 * bc;
                rc = ((uint64_t)1 << (2 * bc - 1)) | (uint64_t)run;
            }
            const int32_t sm = to_sm1((int32_t)c);
            vl = 2 * bits_for(sm) - 1;
            vc = (uint64_t)sm;
        }
        w.append(rc, rl, vc, vl);
        carry = nz ? (uint32_t)__clz((int)nz) : carry + 32;
    }
    if (carry) {                              // warp-uniform
        const int bc = bits_for((int32_t)carry);
        const bool l0 = lane == 0;
        w.append(l0 ? (((uint64_t)1 << (2 * bc - 1)) | (uint64_t)carry) : 0, l0 ? 2 * bc : 0, 0, 0);
    }
    const uint32_t acBytes = w.finish();
    const bool acOver = __any_sync(0xffffffffu, w.over);

    if (lane == 0) {
        s.lengths[0] = dcBytes;
        s.lengths[1] = acBytes;
        s.lengths[2] = (dcOver || acOver) ? 1u : 0u;
    }
}

// VMX1 stores DC and AC separately. Each reader advances independently
// through the byte-aligned planes. The coefficient buffer starts cleared.
//
// A stream is one thread's work and cannot be shared: a codeword's length is
// only known once it is decoded, so the next one's position is too, and the
// planes are concatenated without offsets of their own. What the thread can be
// given is a shorter chain per codeword, which is what BitReader is built for.
__global__ void k_entropy_decode(const DecodeStream* streams)
{
    const DecodeStream& s = streams[blockIdx.x];
    const bool ac = blockIdx.y != 0;
    BitReader reader;
    reader.reset(ac ? s.acIn : s.dcIn, ac ? s.acLen : s.dcLen);
    for (int p = 0; p < s.planes; ++p) {
        int16_t* out = s.coeff[p];
        if (ac) {
            if (!s.acLen) return;  // DC-only preview
            const int count = s.nBlocks[p] * 64;
            int pos = 0;
            while (pos < count) {
                int zeros;
                int32_t value;
                const int coef = reader.get_ac_symbol(&zeros, &value);
                // A coefficient steps one position and a run steps its length.
                // Every write is at `pos`, which the loop has already found
                // inside the plane, so the step needs no bound of its own: a
                // run longer than what is left just ends the plane, which is
                // what a stream saying so has done. It only has to move, or a
                // zero length would not terminate. The reader's own `bad` says
                // the symbols stopped meaning anything, which the plane is
                // abandoned on below.
                const int step = coef ? 1 : (zeros < 1 ? 1 : zeros);
                // One predicate, not two tests: a branch here costs more than
                // the store it guards, and there are five of them a codeword.
                if (coef & ((pos & 63) != 0)) out[pos] = (int16_t)value;
                pos += step;
            }
            if (reader.bad) return;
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
    if (packetSize && !packetSize[0]) return;
    int i = blockIdx.x;
    const EncodeStream& s = streams[i];
    bool ac = blockIdx.y != 0;
    const uint8_t* src = ac ? s.acOut : s.dcOut;
    uint8_t* dst = packed + (ac ? offsets[i].ac : offsets[i].dc);
    uint32_t bytes = s.lengths[ac ? 1 : 0];
    for (uint32_t k = threadIdx.x; k < bytes; k += blockDim.x) dst[k] = src[k];
}

// The packet's layout is a prefix sum over the per-slice section lengths, and
// a prefix sum is a scan. One thread per slice section reads that section's
// plane lengths, the block scans the sections, and every offset and section
// length field is then written in parallel. The serial version this replaces
// walked 2 * slices * planes dependent global loads on a single thread -- 1080
// of them for a 2160p frame with four planes, nothing to overlap them with, and
// 15.3 cycles of stall per issued instruction to show for it.
//
// The terms are summed in the order the serial version walked them -- for each
// section, its own four-byte length field and then one term per plane, DC
// sections before AC -- so the offsets come out identical by construction.
constexpr int layoutThreads = 256;
constexpr int layoutWarps = layoutThreads / 32;

__global__ __launch_bounds__(layoutThreads)
void k_packet_layout(const EncodeStream* streams, PayloadOffsets* offsets,
                     int slices, int planes, PacketHeader header, uint8_t* dst,
                     size_t capacity, uint32_t* result)
{
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;

    __shared__ unsigned long long sWarp[layoutWarps];
    __shared__ unsigned long long sCarry;
    __shared__ unsigned long long sDcEnd;
    __shared__ int sBad;

    if (tid == 0) {
        result[0] = 0;
        result[1] = 0;
        sCarry = (unsigned long long)header.length;
        sDcEnd = (unsigned long long)header.length;   // if there are no slices
        sBad = 0;
    }
    __syncthreads();

    // Two of the serial version's three early returns, hoisted: a header that
    // does not fit, and any stream that overflowed its arena. The third -- the
    // packet outgrowing the caller's buffer -- can only be known from the
    // total, so it is checked at the end.
    const int nStreams = slices * planes;
    int bad = ((size_t)header.length > capacity || planes > MAX_PLANES) ? 1 : 0;
    for (int i = tid; i < nStreams; i += layoutThreads)
        if (streams[i].lengths[2]) bad = 1;
    if (bad) atomicOr(&sBad, 1);
    __syncthreads();
    if (sBad) return;

    for (int i = tid; i < header.length; i += layoutThreads) dst[i] = header.data[i];

    const int sections = 2 * slices;        // the DC sections, then the AC ones

    for (int base = 0; base < sections; base += layoutThreads) {
        const int sec = base + tid;
        const int ac = sec >= slices;
        const int slice = sec - (ac ? slices : 0);

        // This section's own length field, then its planes. The loops below run
        // to MAX_PLANES rather than to `planes` so that the bound is a compile
        // time constant and the unrolled copies index `len` with a constant:
        // written against the runtime count instead, the array lands on the
        // stack and every read of it goes to local memory.
        uint32_t len[MAX_PLANES] = {0, 0, 0, 0};
        unsigned long long v = 0;
        if (sec < sections) {
            v = 4;
#pragma unroll
            for (int p = 0; p < MAX_PLANES; ++p) {
                const uint32_t bytes = p < planes ? streams[slice * planes + p].lengths[ac] : 0u;
                len[p] = bytes;
                v += bytes;
            }
        }

        // Block-wide inclusive scan of v, carried across chunks in sCarry.
        unsigned long long x = v;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const unsigned long long y = __shfl_up_sync(0xffffffffu, x, d);
            if (lane >= d) x += y;
        }
        if (lane == 31) sWarp[warp] = x;
        __syncthreads();
        if (tid == 0) {
            unsigned long long run = sCarry;
            for (int w = 0; w < layoutWarps; ++w) {
                const unsigned long long t = sWarp[w];
                sWarp[w] = run;
                run += t;
            }
            sCarry = run;
        }
        __syncthreads();
        // Exclusive prefix: the chunk's carry, this warp's base within it, and
        // the lanes before this one.
        const unsigned long long pos = sWarp[warp] + (x - v);

        if (sec < sections) {
            // The four-byte field holds the section's payload length, which is
            // its own term less the four bytes of the field itself.
            const uint32_t sectionLen = (uint32_t)(v - 4);
            if (pos + 4 <= capacity) {
#pragma unroll
                for (int b = 0; b < 4; ++b)
                    dst[pos + b] = (uint8_t)(sectionLen >> (8 * b));
            }
            unsigned long long at = pos + 4;
#pragma unroll
            for (int p = 0; p < MAX_PLANES; ++p) {
                if (p < planes) {
                    const int i = slice * planes + p;
                    if (ac) offsets[i].ac = (size_t)at;
                    else    offsets[i].dc = (size_t)at;
                    at += len[p];
                }
            }
            // The DC section ends where the first AC section starts, which is
            // what a 1/8 preview needs.
            if (sec == slices - 1) sDcEnd = at;
        }
        __syncthreads();      // sWarp and sCarry are reused by the next chunk
    }

    if (tid == 0 && sCarry <= capacity) {
        result[0] = (uint32_t)sCarry;
        result[1] = (uint32_t)sDcEnd;
    }
}

void launch_pack_packet(const EncodeStream* streams, PayloadOffsets* offsets, int slices,
                        int planes, PacketHeader header, uint8_t* dst, int capacity,
                        uint32_t* result, void* stream)
{
    k_packet_layout<<<1, layoutThreads, 0, (cudaStream_t)stream>>>(
        streams, offsets, slices, planes, header, dst, capacity, result);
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
    const int warps = 8;                      // 256 threads, 2304 B of staging
    const int blocks = (count + warps - 1) / warps;
    const size_t shBytes = (size_t)warps * VMX_WARP_SH_WORDS * sizeof(uint32_t);
    k_entropy_encode<<<blocks, warps * 32, shBytes, (cudaStream_t)stream>>>(streams, count);
}

void launch_entropy_decode(const DecodeStream* streams, int slices, void* stream)
{
    if (slices <= 0) return;
    k_entropy_decode<<<dim3(slices, 2), 1, 0, (cudaStream_t)stream>>>(streams);
}

} // namespace cuda
} // namespace vmx

/*
 * nvVMX -- GPU implementation of the VMX1 codec used by Open Media
 * Transport (OMT).
 *
 * The API mirrors libvmx so it can drop in behind libomt, FFmpeg or an
 * application without changes to call sites.
 *
 * MIT licensed. Bitstream definition derived from libvmx (MIT, Copyright (c)
 * 2025 Open Media Transport Contributors).
 */
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VMXCUDA_API __attribute__((visibility("default")))

typedef struct VMXCUDA VMXCUDA;

/* Profiles: 0 = default (HQ), 33 = LQ, 66 = SQ, 99 = HQ,
 *           133 = OMT LQ, 166 = OMT SQ, 199 = OMT HQ */
enum { VMXCUDA_PROFILE_DEFAULT = 0, VMXCUDA_PROFILE_LQ = 33, VMXCUDA_PROFILE_SQ = 66,
       VMXCUDA_PROFILE_HQ = 99, VMXCUDA_PROFILE_OMT_LQ = 133,
       VMXCUDA_PROFILE_OMT_SQ = 166, VMXCUDA_PROFILE_OMT_HQ = 199 };

/* Colour space: 0 = undefined (BT.601 below 720p, BT.709 above), 601, 709 */
enum { VMXCUDA_COLORSPACE_UNDEFINED = 0, VMXCUDA_COLORSPACE_BT601 = 601,
       VMXCUDA_COLORSPACE_BT709 = 709 };

/* Backends */
enum { VMXCUDA_BACKEND_AUTO = 0, VMXCUDA_BACKEND_CPU = 1, VMXCUDA_BACKEND_CUDA = 2 };

/* Error codes, matching libvmx plus GPU specific ones */
enum { VMXCUDA_OK = 0, VMXCUDA_ERR_UNKNOWN = 1, VMXCUDA_ERR_INVALID_FORMAT = 2,
       VMXCUDA_ERR_INVALID_SLICE_COUNT = 3, VMXCUDA_ERR_BUFFER_OVERFLOW = 4,
       VMXCUDA_ERR_INVALID_INSTANCE = 5, VMXCUDA_ERR_INVALID_PARAMETERS = 6,
       VMXCUDA_ERR_NOT_IMPLEMENTED = 7, VMXCUDA_ERR_CUDA = 8,
       VMXCUDA_ERR_QUEUE_FULL = 9, VMXCUDA_ERR_QUEUE_EMPTY = 10 };

/* Pixel formats accepted by the encoders / produced by the decoders. */
enum { VMXCUDA_FMT_BGRA = 0, VMXCUDA_FMT_BGRX = 1, VMXCUDA_FMT_UYVY = 2,
       VMXCUDA_FMT_UYVA = 3, VMXCUDA_FMT_YUY2 = 4, VMXCUDA_FMT_NV12 = 5,
       VMXCUDA_FMT_YV12 = 6, VMXCUDA_FMT_P216 = 7, VMXCUDA_FMT_PA16 = 8 };

/* life cycle ------------------------------------------------------------- */

/* Create an instance with 4 planes (alpha capable). */
VMXCUDA_API VMXCUDA* vmx_cuda_create(int width, int height, int profile, int colorSpace);

/* Create an instance with an explicit plane count: 3 (no alpha) or 4. */
VMXCUDA_API VMXCUDA* vmx_cuda_create_ex(int width, int height, int profile,
                                        int colorSpace, int planes);

VMXCUDA_API void vmx_cuda_destroy(VMXCUDA* instance);

/* Select VMXCUDA_BACKEND_*. AUTO picks CUDA when a device is present. */
VMXCUDA_API int vmx_cuda_set_backend(VMXCUDA* instance, int backend);
VMXCUDA_API int vmx_cuda_get_backend(VMXCUDA* instance);
VMXCUDA_API int vmx_cuda_device_count(void);

/* Page-locked host memory, for the frame buffers passed to the encoders and
 * filled by the decoders. A pageable buffer forces the driver to stage every
 * transfer through a pinned buffer of its own, which makes the library's
 * uploads and downloads block; a page-locked one does not. Measured worth
 * 12-15% on encode and about 7% on decode for a caller that is otherwise
 * synchronous -- see docs/benchmarks. Returns NULL without a usable device, or
 * for a zero size, so a caller that cannot get one should fall back to its own
 * allocation rather than fail. Free only with vmx_cuda_host_free(). Both are
 * independent of any instance; allocating is slow enough (milliseconds for a
 * frame) that it belongs in a caller's setup, not its frame loop. */
VMXCUDA_API void* vmx_cuda_host_alloc(size_t bytes);
VMXCUDA_API void  vmx_cuda_host_free(void* buffer);
VMXCUDA_API const char* vmx_cuda_backend_name(int backend);

/* parameters ------------------------------------------------------------- */

/* Set the sample range before loading high-depth planar frames. */
VMXCUDA_API void vmx_cuda_set_high_depth(VMXCUDA* instance, int enabled);
VMXCUDA_API void vmx_cuda_set_quality(VMXCUDA* instance, int quality);
VMXCUDA_API int  vmx_cuda_get_quality(VMXCUDA* instance);
VMXCUDA_API void vmx_cuda_get_encoding_parameters(VMXCUDA* instance, int* frameMin,
                                                 int* frameMax, int* minQuality,
                                                 int* dcShift);
VMXCUDA_API void vmx_cuda_set_encoding_parameters(VMXCUDA* instance, int frameMin,
                                                 int frameMax, int minQuality,
                                                 int dcShift);

/* encode ----------------------------------------------------------------- */

/* One call per frame. `interlaced` is honoured for 480/576/1080 only, as in
 * libvmx. Alpha is encoded when the instance has 4 planes and the input
 * format carries it. */
VMXCUDA_API int vmx_cuda_encode_bgra(VMXCUDA*, const uint8_t* src, int stride, int interlaced);
VMXCUDA_API int vmx_cuda_encode_bgrx(VMXCUDA*, const uint8_t* src, int stride, int interlaced);
VMXCUDA_API int vmx_cuda_encode_uyvy(VMXCUDA*, const uint8_t* src, int stride, int interlaced);
VMXCUDA_API int vmx_cuda_encode_uyva(VMXCUDA*, const uint8_t* src, int stride, int interlaced);
VMXCUDA_API int vmx_cuda_encode_yuy2(VMXCUDA*, const uint8_t* src, int stride, int interlaced);
VMXCUDA_API int vmx_cuda_encode_nv12(VMXCUDA*, const uint8_t* srcY, int strideY,
                                     const uint8_t* srcUV, int strideUV, int interlaced);
VMXCUDA_API int vmx_cuda_encode_yv12(VMXCUDA*, const uint8_t* srcY, int strideY,
                                     const uint8_t* srcU, int strideU,
                                     const uint8_t* srcV, int strideV, int interlaced);
VMXCUDA_API int vmx_cuda_encode_p216(VMXCUDA*, const uint8_t* src, int stride, int interlaced);
VMXCUDA_API int vmx_cuda_encode_pa16(VMXCUDA*, const uint8_t* src, int stride, int interlaced);

/* Encode from planar buffers previously filled through vmx_cuda_plane_ptr().
 * The host buffers are uploaded to the GPU when a GPU backend is active. */
VMXCUDA_API int vmx_cuda_encode_planar(VMXCUDA*, int interlaced);

/* Copy the decoded planes from the GPU back into the host planar buffers so
 * they can be read through vmx_cuda_plane_ptr(). Not needed for the packed
 * decoders (vmx_cuda_decode_bgra etc.), which already work on the GPU. */
VMXCUDA_API int vmx_cuda_download_planes(VMXCUDA*);

/* Encode from the caller's own planar 4:2:2 buffers, at their sample width,
 * without a host pass over the image: the planes go to the GPU as they are and
 * the samples are widened there. bytesPerSample is 1 or 2 and strides are in
 * bytes. data[p] describes plane p (Y, U, V, A) for p below the instance's
 * plane count; data[3] may be NULL to encode without alpha. Samples are
 * zero-extended into the internal 16-bit planes, so this is
 * vmx_cuda_encode_planar() without the caller's own conversion loop. The host
 * planes behind vmx_cuda_plane_ptr() are left untouched.
 * Prefer this to plane_ptr + vmx_cuda_encode_planar for 8-bit input, where the
 * widening pass and the doubled upload are pure overhead. */
VMXCUDA_API int vmx_cuda_encode_from_planes(VMXCUDA*, int bytesPerSample,
                                            const uint8_t* const* data, const int* stride,
                                            int interlaced);

/* After vmx_cuda_load, write the decoded planes into the caller's own planar
 * buffers at their sample width, narrowing on the GPU: the counterpart of
 * vmx_cuda_encode_from_planes, and of vmx_cuda_download_planes() followed by a
 * conversion loop. bytesPerSample is 1 or 2, strides are in bytes, data[3] may
 * be NULL. Samples above clampTo are clamped to it; clampTo <= 0 clamps
 * nothing. The output is ready on return. */
VMXCUDA_API int vmx_cuda_decode_to_planes(VMXCUDA*, int bytesPerSample,
                                          uint8_t* const* data, const int* stride,
                                          int clampTo);

/* Compressed frame ------------------------------------------------------- */

/* Encode one progressive packed host frame directly into caller-owned CUDA memory.
 * Supports BGRA, BGRX, UYVY, UYVA, YUY2, P216 and PA16. Returns after the
 * complete VMX1 packet is ready. bytes receives its size, or zero on error.
 * This call replaces the encode + save pair and updates rate control once.
 * Use the returned device packet directly. Host slice/preview buffers are
 * only populated by the host-output encoding API. */
VMXCUDA_API int vmx_cuda_encode_to_device(VMXCUDA*, int format, const uint8_t* src,
                                          int stride, uint8_t* devicePacket, int capacity,
                                          int* bytes);

/* After vmx_cuda_load, produce BGRA or BGRX in caller-owned CUDA memory.
 * Allocate at least stride * height bytes. Output is ready on return.
 * Both device-output functions require memory on the codec's CUDA device. */
VMXCUDA_API int vmx_cuda_decode_rgb_to_device(VMXCUDA*, int format, uint8_t* devicePixels,
                                              int stride);

/* The planar decode outputs into caller-owned CUDA memory, so a decoded frame
 * can feed a hardware encoder or a CUDA filter without touching the host.
 * Takes the planes vmx_cuda_decode_to_planes() takes, at the caller's own
 * sample width: bytesPerSample is 1 or 2, strides are in bytes, data[p] may be
 * null to skip a plane, and clampTo <= 0 clamps nothing. The planes are ready
 * on return, and must be on the codec's CUDA device. CUDA backend only. */
VMXCUDA_API int vmx_cuda_decode_planes_to_device(VMXCUDA*, int bytesPerSample,
                                                 uint8_t* const* data, const int* stride,
                                                 int clampTo);

/* Serialise the encoded frame. Returns bytes written, 0 on failure. A buffer of
 * width*height*4 bytes is always sufficient. */
VMXCUDA_API int vmx_cuda_save(VMXCUDA*, uint8_t* dst, int maxLen);

/* Bytes of the compressed frame needed to decode a 1/8 preview. */
VMXCUDA_API int vmx_cuda_preview_length(VMXCUDA*);

/* Parse a compressed frame. */
VMXCUDA_API int vmx_cuda_load(VMXCUDA*, const uint8_t* data, int dataLen);

/* decode ----------------------------------------------------------------- */

VMXCUDA_API int vmx_cuda_decode_bgra(VMXCUDA*, uint8_t* dst, int stride);
VMXCUDA_API int vmx_cuda_decode_bgrx(VMXCUDA*, uint8_t* dst, int stride);
VMXCUDA_API int vmx_cuda_decode_uyvy(VMXCUDA*, uint8_t* dst, int stride);
VMXCUDA_API int vmx_cuda_decode_uyva(VMXCUDA*, uint8_t* dst, int stride);
VMXCUDA_API int vmx_cuda_decode_yuy2(VMXCUDA*, uint8_t* dst, int stride);
VMXCUDA_API int vmx_cuda_decode_p216(VMXCUDA*, uint8_t* dst, int stride);
VMXCUDA_API int vmx_cuda_decode_pa16(VMXCUDA*, uint8_t* dst, int stride);

/* 1/8 resolution preview: width/8 (rounded up to even) x height/8. */
VMXCUDA_API int vmx_cuda_decode_preview_bgra(VMXCUDA*, uint8_t* dst, int stride);
VMXCUDA_API int vmx_cuda_decode_preview_uyvy(VMXCUDA*, uint8_t* dst, int stride);

/* frames in flight ------------------------------------------------------- */

/* The calls above return only once the device has finished with the frame, so
 * the GPU idles through the host's share of the work and the host waits
 * through the GPU's. These queue a frame and collect it later instead: the
 * host can prepare the next one while the device is still working, and a
 * frame in flight owns its own stream, planes, coefficients and staging.
 *
 * Depth 1, the default, costs no extra memory and queues nothing; raising it
 * allocates that many frames' working set, which is tens of megabytes at
 * 1080p and a few hundred at 2160p. CUDA backend only.
 *
 * Submission order is retrieval order. A submit with the queue already full
 * returns VMXCUDA_ERR_QUEUE_FULL and a retrieve with nothing in it returns
 * VMXCUDA_ERR_QUEUE_EMPTY, so a caller drives them as a pipeline:
 *
 *   while (frames) {
 *       if (vmx_cuda_encode_in_flight(v) < vmx_cuda_queue_depth(v))
 *           vmx_cuda_encode_submit_packed(v, fmt, next_frame(), stride, 0);
 *       else
 *           vmx_cuda_encode_retrieve(v, packet, cap, &bytes);
 *   }
 *
 * The synchronous calls must not be used while frames are in flight; they
 * return VMXCUDA_ERR_QUEUE_FULL if they are. Rate control (see
 * vmx_cuda_set_encoding_parameters) reacts to a frame's size when it is
 * retrieved, so with a deeper queue it lags by that many frames. */
VMXCUDA_API int vmx_cuda_set_queue_depth(VMXCUDA*, int depth);
VMXCUDA_API int vmx_cuda_queue_depth(VMXCUDA*);

/* Encode. The packed formats are those vmx_cuda_encode_to_device() takes;
 * _planes mirrors vmx_cuda_encode_from_planes() and _planar the instance's own
 * host planes. The source is read during the submit and may be reused as soon
 * as it returns. */
VMXCUDA_API int vmx_cuda_encode_submit_packed(VMXCUDA*, int format, const uint8_t* src,
                                              int stride, int interlaced);
VMXCUDA_API int vmx_cuda_encode_submit_planes(VMXCUDA*, int bytesPerSample,
                                              const uint8_t* const* data, const int* stride,
                                              int interlaced);
VMXCUDA_API int vmx_cuda_encode_submit_planar(VMXCUDA*, int interlaced);
/* Encode a frame that is already in CUDA memory on the codec's device, so the
 * image never makes the host round trip. Takes the same formats as
 * vmx_cuda_encode_submit_packed(), plus NV12 and YV12, with one pointer per
 * plane: for a single-plane packed format only data[0] is read, and for the
 * multi-plane ones a null data[1] means the planes are packed one after
 * another behind data[0].
 *
 * `stream` is the CUDA stream the caller produced the frame on; the frame's
 * own stream waits for the work already queued there before reading it. Pass
 * NULL for the default stream. The frame must stay valid and unwritten until
 * vmx_cuda_encode_retrieve() has returned its packet.
 *
 * There is no synchronous form: set the queue depth to 1 and submit, then
 * retrieve, which waits for the frame and costs nothing extra. */
VMXCUDA_API int vmx_cuda_encode_submit_device(VMXCUDA*, int format,
                                              const uint8_t* const* data, const int* stride,
                                              int interlaced, void* stream);
VMXCUDA_API int vmx_cuda_encode_submit_device_planes(VMXCUDA*, int bytesPerSample,
                                                     const uint8_t* const* data,
                                                     const int* stride, int interlaced,
                                                     void* stream);

/* Waits for the oldest frame and writes its packet to dst. A packet larger
 * than maxLen returns VMXCUDA_ERR_BUFFER_OVERFLOW and stays in the queue, so
 * a retry with a larger buffer collects it. */
VMXCUDA_API int vmx_cuda_encode_retrieve(VMXCUDA*, uint8_t* dst, int maxLen, int* bytes);
VMXCUDA_API int vmx_cuda_encode_in_flight(VMXCUDA*);

/* Decode. The destination is given at submit, so the whole frame including
 * its output conversion is queued in one go; retrieve waits for it and hands
 * the image over. The packet is read during the submit, the destination is
 * written by the time retrieve returns. */
VMXCUDA_API int vmx_cuda_decode_submit_packed(VMXCUDA*, const uint8_t* data, int dataLen,
                                              int format, uint8_t* dst, int stride);
VMXCUDA_API int vmx_cuda_decode_submit_to_device(VMXCUDA*, const uint8_t* data, int dataLen,
                                                 int format, uint8_t* devicePixels, int stride);
VMXCUDA_API int vmx_cuda_decode_submit_to_planes(VMXCUDA*, const uint8_t* data, int dataLen,
                                                 int bytesPerSample, uint8_t* const* planes,
                                                 const int* stride, int clampTo);
/* As above, with the planes in CUDA memory on the codec's device. */
VMXCUDA_API int vmx_cuda_decode_submit_planes_to_device(VMXCUDA*, const uint8_t* data,
                                                        int dataLen, int bytesPerSample,
                                                        uint8_t* const* planes,
                                                        const int* stride, int clampTo);
VMXCUDA_API int vmx_cuda_decode_retrieve(VMXCUDA*);
VMXCUDA_API int vmx_cuda_decode_in_flight(VMXCUDA*);

/* zero copy -------------------------------------------------------------- */

/* Planar 16-bit buffers used internally. 8-bit content occupies 0..255,
 * 10-bit content is stored as libvmx does (10-bit value << 6). The pointer is
 * stable for the lifetime of the instance. */
VMXCUDA_API uint16_t* vmx_cuda_plane_ptr(VMXCUDA*, int plane);
VMXCUDA_API int vmx_cuda_plane_stride(VMXCUDA*, int plane);

/* Quality of the most recently encoded frame, for diagnostics. */
VMXCUDA_API int vmx_cuda_last_frame_bytes(VMXCUDA*);

/* Diagnostics: copy the GPU-side planes and quantised coefficients back into
 * the host staging buffers so a test can compare stages between backends.
 * Only meaningful immediately after an encode. Not needed in normal use. */
VMXCUDA_API int vmx_cuda_debug_download(VMXCUDA*);

#ifdef __cplusplus
}
#endif

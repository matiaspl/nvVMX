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
       VMXCUDA_ERR_NOT_IMPLEMENTED = 7, VMXCUDA_ERR_CUDA = 8 };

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

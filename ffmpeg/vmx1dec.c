/*
 * vmx1 decoder for FFmpeg.
 *
 * Packet layout is the raw OMT/VMX1 frame: a small header followed by the
 * per-slice DC and AC bitstreams. Dimensions have to come from the container
 * or from extradata (see vmx1_parse_extradata).
 *
 * extradata (8-byte dimensions, optional stream metadata):
 *   'V' 'M' 'X' '1' | u16 width | u16 height | u8 profile | u8 AVColorSpace | u8 planes | u8 depth
 */
#include "config.h"
#include "libavutil/imgutils.h"
#include "hwconfig.h"
#if CONFIG_FFNVCODEC
#include "libavutil/hwcontext_cuda_internal.h"
#endif
#include "libavutil/intreadwrite.h"
#include "libavutil/opt.h"

#include "avcodec.h"
#include "codec_internal.h"
#include "decode.h"
#include "internal.h"
#include "vmx1.h"

static int vmx1_parse_extradata(VMX1Context* s, AVCodecContext* avctx)
{
    const uint8_t* e = avctx->extradata;
    int n = avctx->extradata_size;
    if (!e || n < 8) return 0;
    if (memcmp(e, "VMX1", 4)) return 0;
    int w = AV_RL16(e + 4);
    int h = AV_RL16(e + 6);
    if (w > 0 && h > 0) {
        if (!avctx->width) avctx->width = w;
        if (!avctx->height) avctx->height = h;
    }
    if (n >= 9) s->profile = e[8];
    if (n >= 12) {
        if ((e[10] != 3 && e[10] != 4) || (e[11] != 8 && e[11] != 10) ||
            (e[10] == 4 && e[11] == 10))
            return AVERROR_INVALIDDATA;
        if (e[9] < AVCOL_SPC_NB) avctx->colorspace = e[9];
        s->planes = e[10];
        s->ten_bit = e[11] == 10;
        avctx->pix_fmt = s->ten_bit ? AV_PIX_FMT_YUV422P10 :
                         s->planes == 4 ? AV_PIX_FMT_YUVA422P : AV_PIX_FMT_YUV422P;
    }
    return 0;
}

#if CONFIG_FFNVCODEC
static AVCUDADeviceContext *vmx_cuda_context(AVCodecContext *avctx)
{
    AVHWDeviceContext *device = (AVHWDeviceContext *)avctx->hw_device_ctx->data;
    return device->hwctx;
}

static int vmx1_push_context(AVCodecContext *avctx)
{
    AVCUDADeviceContext *cu = vmx_cuda_context(avctx);
    return cu->internal->cuda_dl->cuCtxPushCurrent(cu->cuda_ctx) == CUDA_SUCCESS ? 0 : AVERROR_EXTERNAL;
}

static int vmx1_pop_context(AVCodecContext *avctx)
{
    CUcontext previous;
    AVCUDADeviceContext *cu = vmx_cuda_context(avctx);
    return cu->internal->cuda_dl->cuCtxPopCurrent(&previous) == CUDA_SUCCESS ? 0 : AVERROR_EXTERNAL;
}

static const AVCodecHWConfigInternal *const vmx1_hw_configs[] = {
    &(const AVCodecHWConfigInternal) {
        .public = {
            .pix_fmt = AV_PIX_FMT_CUDA,
            .methods = AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX,
            .device_type = AV_HWDEVICE_TYPE_CUDA,
        },
    },
    NULL,
};
#endif

static av_cold int vmx1_decode_init(AVCodecContext* avctx)
{
    VMX1Context* s = avctx->priv_data;
    int ret = vmx1_parse_extradata(s, avctx);
    if (ret < 0) return ret;

    if (avctx->width <= 0 || avctx->height <= 0) {
        av_log(avctx, AV_LOG_ERROR,
               "vmx1: dimensions must be provided by the container or extradata\n");
        return AVERROR_INVALIDDATA;
    }
    if (avctx->width % 2) {
        av_log(avctx, AV_LOG_ERROR, "vmx1: width must be even\n");
        return AVERROR_INVALIDDATA;
    }

    s->width = avctx->width;
    s->height = avctx->height;
    if (!s->planes) {
        s->ten_bit = avctx->pix_fmt == AV_PIX_FMT_P216 || avctx->pix_fmt == AV_PIX_FMT_YUV422P10;
        s->planes = (avctx->pix_fmt == AV_PIX_FMT_YUVA422P || avctx->pix_fmt == AV_PIX_FMT_BGRA) ? 4 : 3;
    }
    if (avctx->pix_fmt == AV_PIX_FMT_P216 || avctx->pix_fmt == AV_PIX_FMT_NONE || avctx->pix_fmt == AV_PIX_FMT_CUDA)
        avctx->pix_fmt = s->ten_bit ? AV_PIX_FMT_YUV422P10 :
                         s->planes == 4 ? AV_PIX_FMT_YUVA422P : AV_PIX_FMT_YUV422P;

#if CONFIG_FFNVCODEC
    if (avctx->hw_device_ctx && !s->ten_bit && s->backend != VMXCUDA_BACKEND_CPU &&
        ((AVHWDeviceContext *)avctx->hw_device_ctx->data)->type == AV_HWDEVICE_TYPE_CUDA) {
        enum AVPixelFormat choices[] = { AV_PIX_FMT_CUDA, avctx->pix_fmt, AV_PIX_FMT_NONE };
        ret = ff_get_format(avctx, choices);
        if (ret < 0) return ret;
        avctx->pix_fmt = ret;
        if (avctx->pix_fmt == AV_PIX_FMT_CUDA) {
            AVHWFramesContext *frames;
            avctx->hw_frames_ctx = av_hwframe_ctx_alloc(avctx->hw_device_ctx);
            if (!avctx->hw_frames_ctx) return AVERROR(ENOMEM);
            frames = (AVHWFramesContext *)avctx->hw_frames_ctx->data;
            frames->format = AV_PIX_FMT_CUDA;
            frames->sw_format = s->planes == 4 ? AV_PIX_FMT_BGRA : AV_PIX_FMT_BGR0;
            avctx->sw_pix_fmt = frames->sw_format;
            frames->width = s->width;
            frames->height = s->height;
            if ((ret = av_hwframe_ctx_init(avctx->hw_frames_ctx)) < 0) return ret;
            if ((ret = vmx1_push_context(avctx)) < 0) return ret;
            s->backend = VMXCUDA_BACKEND_CUDA;
        }
    }
#endif
    if (!s->profile) s->profile = VMXCUDA_PROFILE_HQ;

    s->colorspace = avctx->colorspace == AVCOL_SPC_BT709 ? VMXCUDA_COLORSPACE_BT709 :
                    avctx->colorspace == AVCOL_SPC_BT470BG || avctx->colorspace == AVCOL_SPC_SMPTE170M ?
                    VMXCUDA_COLORSPACE_BT601 : VMXCUDA_COLORSPACE_UNDEFINED;
    s->inst = vmx_cuda_create_ex(avctx->width, avctx->height, s->profile, s->colorspace, s->planes);
#if CONFIG_FFNVCODEC
    if (avctx->pix_fmt == AV_PIX_FMT_CUDA && vmx1_pop_context(avctx) < 0)
        return AVERROR_EXTERNAL;
#endif
    if (!s->inst) {
        av_log(avctx, AV_LOG_ERROR, "vmx1: could not create codec instance\n");
        return AVERROR(ENOMEM);
    }
    if (s->backend >= 0 && vmx_cuda_set_backend(s->inst, s->backend) != VMXCUDA_OK)
        return AVERROR_EXTERNAL;
    vmx_cuda_set_high_depth(s->inst, s->ten_bit);
    return 0;
}

/* Copy the planar 16-bit internal planes into an FFmpeg frame. */
static int vmx1_copy_planar(AVCodecContext* avctx, AVFrame* frame)
{
    VMX1Context* s = avctx->priv_data;
    const int planes = s->planes == 4 ? 4 : 3;

    for (int p = 0; p < planes; p++) {
        const uint16_t* src = vmx_cuda_plane_ptr(s->inst, p);
        if (!src) return AVERROR(EINVAL);
        const int stride = vmx_cuda_plane_stride(s->inst, p);
        const int w = (p == 1 || p == 2) ? s->width / 2 : s->width;
        uint8_t* dst = frame->data[p];
        if (s->ten_bit) {
            for (int y = 0; y < s->height; y++) {
                uint16_t* d = (uint16_t*)(dst + (size_t)y * frame->linesize[p]);
                const uint16_t* sp = src + (size_t)y * stride;
                for (int x = 0; x < w; x++) d[x] = FFMIN(sp[x], 1023);
            }
        } else {
            for (int y = 0; y < s->height; y++) {
                uint8_t* d = dst + (size_t)y * frame->linesize[p];
                const uint16_t* sp = src + (size_t)y * stride;
                for (int x = 0; x < w; x++) d[x] = (uint8_t)sp[x];
            }
        }
    }
    return 0;
}

static int vmx1_decode(AVCodecContext* avctx, AVFrame* frame, int* got_frame,
                       AVPacket* pkt)
{
    VMX1Context* s = avctx->priv_data;
    int ret;

    if (!pkt->size) return 0;

#if CONFIG_FFNVCODEC
    if (avctx->pix_fmt == AV_PIX_FMT_CUDA) {
        if ((ret = ff_get_buffer(avctx, frame, 0)) < 0) return ret;
        if ((ret = vmx1_push_context(avctx)) < 0) return ret;
        ret = vmx_cuda_load(s->inst, pkt->data, pkt->size);
        if (ret == VMXCUDA_OK)
            ret = vmx_cuda_decode_rgb_to_device(s->inst, s->planes == 4 ? VMXCUDA_FMT_BGRA : VMXCUDA_FMT_BGRX,
                                                frame->data[0], frame->linesize[0]);
        if (vmx1_pop_context(avctx) < 0 || ret != VMXCUDA_OK) return AVERROR_EXTERNAL;
        goto frame_ready;
    }
#endif
    ret = vmx_cuda_load(s->inst, pkt->data, pkt->size);
    if (ret != VMXCUDA_OK) {
        av_log(avctx, AV_LOG_ERROR, "vmx1: bad frame (%d)\n", ret);
        return AVERROR_INVALIDDATA;
    }

    if ((ret = ff_get_buffer(avctx, frame, 0)) < 0) return ret;

    switch (avctx->pix_fmt) {
    case AV_PIX_FMT_YUV422P:
    case AV_PIX_FMT_YUVA422P:
    case AV_PIX_FMT_YUV422P10:
        /* planar output reads the host-side planes */
        if ((ret = vmx_cuda_download_planes(s->inst)) != VMXCUDA_OK) return AVERROR_EXTERNAL;
        ret = vmx1_copy_planar(avctx, frame);
        break;
    case AV_PIX_FMT_UYVY422:
        ret = vmx_cuda_decode_uyvy(s->inst, frame->data[0], frame->linesize[0]);
        break;
    case AV_PIX_FMT_YUYV422:
        ret = vmx_cuda_decode_yuy2(s->inst, frame->data[0], frame->linesize[0]);
        break;
    case AV_PIX_FMT_BGRA:
        ret = vmx_cuda_decode_bgra(s->inst, frame->data[0], frame->linesize[0]);
        break;
    case AV_PIX_FMT_BGR0:
        ret = vmx_cuda_decode_bgrx(s->inst, frame->data[0], frame->linesize[0]);
        break;
    default:
        av_log(avctx, AV_LOG_ERROR, "vmx1: unsupported output format %d\n", avctx->pix_fmt);
        ret = AVERROR(EINVAL);
        break;
    }
    if (ret != VMXCUDA_OK) return AVERROR_EXTERNAL;

#if CONFIG_FFNVCODEC
frame_ready:
#endif
    frame->pict_type = AV_PICTURE_TYPE_I;
    frame->flags |= AV_FRAME_FLAG_KEY;
    *got_frame = 1;
    return pkt->size;
}

static av_cold int vmx1_decode_close(AVCodecContext* avctx)
{
    VMX1Context* s = avctx->priv_data;
#if CONFIG_FFNVCODEC
    if (s->inst && avctx->pix_fmt == AV_PIX_FMT_CUDA) {
        if (vmx1_push_context(avctx) < 0) return AVERROR_EXTERNAL;
        vmx_cuda_destroy(s->inst);
        s->inst = NULL;
        return vmx1_pop_context(avctx);
    }
#endif
    vmx_cuda_destroy(s->inst);
    s->inst = NULL;
    return 0;
}

#define OFFSET(x) offsetof(VMX1Context, x)
#define VD AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_DECODING_PARAM
static const AVOption vmx1_decode_options[] = {
    { "profile", "VMX profile (33 LQ, 66 SQ, 99 HQ, 133/166/199 OMT)", OFFSET(profile),
      AV_OPT_TYPE_INT, { .i64 = VMXCUDA_PROFILE_HQ }, 0, 255, VD },
    { "backend", "cpu or cuda", OFFSET(backend), AV_OPT_TYPE_INT,
      { .i64 = VMXCUDA_BACKEND_CUDA }, -1, VMXCUDA_BACKEND_CUDA, VD, "backend" },
    { "cpu", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = VMXCUDA_BACKEND_CPU }, 0, 0, VD, "backend" },
    { "cuda", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = VMXCUDA_BACKEND_CUDA }, 0, 0, VD, "backend" },
    { NULL }
};

static const AVClass vmx1_decode_class = {
    .class_name = "vmx_cuda",
    .item_name = av_default_item_name,
    .option = vmx1_decode_options,
    .version = LIBAVUTIL_VERSION_INT,
};

static const FFCodecDefault vmx1_decode_defaults[] = { { NULL } };

const FFCodec ff_vmx_cuda_decoder = {
    .p.name         = "vmx_cuda",
    .p.wrapper_name = "cuda",
    CODEC_LONG_NAME("nvVMX decoder for Open Media Transport VMX1"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_VMX1,
    .p.capabilities = AV_CODEC_CAP_DR1,
    .priv_data_size = sizeof(VMX1Context),
    .init           = vmx1_decode_init,
    FF_CODEC_DECODE_CB(vmx1_decode),
    .close          = vmx1_decode_close,
    .defaults       = vmx1_decode_defaults,
    .p.priv_class   = &vmx1_decode_class,
#if CONFIG_FFNVCODEC
    .hw_configs = vmx1_hw_configs,
#endif
    .caps_internal  = FF_CODEC_CAP_INIT_CLEANUP,
};

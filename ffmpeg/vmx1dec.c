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
    /* A ten-bit stream only has a CUDA path through the planar output: the
     * packed one is 8-bit BGRA and would throw the depth away. */
    s->hw_planar = s->cuda_format == 2 || (s->cuda_format == 0 && s->ten_bit);
    if (avctx->hw_device_ctx && (s->hw_planar || !s->ten_bit) &&
        s->backend != VMXCUDA_BACKEND_CPU &&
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
            frames->sw_format = s->hw_planar
                                    ? (s->ten_bit      ? AV_PIX_FMT_YUV422P10
                                       : s->planes == 4 ? AV_PIX_FMT_YUVA422P
                                                        : AV_PIX_FMT_YUV422P)
                                : s->planes == 4 ? AV_PIX_FMT_BGRA
                                                 : AV_PIX_FMT_BGR0;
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

    /* Frames in flight. The destination is handed over at submit, so a queued
     * frame owns its output buffer until it is collected. */
    s->depth = 0;
    if (s->async_depth > 1 && s->backend != VMXCUDA_BACKEND_CPU) {
        int want = FFMIN(s->async_depth, VMX1_MAX_DEPTH);
#if CONFIG_FFNVCODEC
        if (avctx->pix_fmt == AV_PIX_FMT_CUDA && vmx1_push_context(avctx) < 0)
            return AVERROR_EXTERNAL;
#endif
        if (vmx_cuda_set_queue_depth(s->inst, want) == VMXCUDA_OK) s->depth = want;
#if CONFIG_FFNVCODEC
        if (avctx->pix_fmt == AV_PIX_FMT_CUDA && vmx1_pop_context(avctx) < 0)
            return AVERROR_EXTERNAL;
#endif
        if (!s->depth)
            av_log(avctx, AV_LOG_WARNING,
                   "vmx1: frames in flight unavailable, decoding one at a time\n");
    }
    if ((ret = vmx1_queue_init(s, 1)) < 0) return ret;
    return 0;
}

/* Write the decoded planes into an FFmpeg frame at its own sample width. The
 * narrowing, and the 10-bit clamp, happen on the GPU, so no host pass over the
 * image is needed. */
static int vmx1_store_planar(AVCodecContext* avctx, AVFrame* frame)
{
    VMX1Context* s = avctx->priv_data;
    uint8_t* data[4] = { frame->data[0], frame->data[1], frame->data[2],
                         s->planes == 4 ? frame->data[3] : NULL };
    const int stride[4] = { frame->linesize[0], frame->linesize[1], frame->linesize[2],
                            s->planes == 4 ? frame->linesize[3] : 0 };

    return vmx_cuda_decode_to_planes(s->inst, s->ten_bit ? 2 : 1, data, stride,
                                     s->ten_bit ? 1023 : 0) == VMXCUDA_OK
               ? 0
               : AVERROR_EXTERNAL;
}

/* Decode one packet straight into `frame`, waiting for it. */
static int vmx1_decode_one(AVCodecContext* avctx, AVFrame* frame, const AVPacket* pkt)
{
    VMX1Context* s = avctx->priv_data;
    int ret;

#if CONFIG_FFNVCODEC
    if (avctx->pix_fmt == AV_PIX_FMT_CUDA) {
        if ((ret = ff_get_buffer(avctx, frame, 0)) < 0) return ret;
        if ((ret = vmx1_push_context(avctx)) < 0) return ret;
        ret = vmx_cuda_load(s->inst, pkt->data, pkt->size);
        if (ret == VMXCUDA_OK && s->hw_planar) {
            uint8_t* data[4] = { frame->data[0], frame->data[1], frame->data[2],
                                 s->planes == 4 ? frame->data[3] : NULL };
            const int stride[4] = { frame->linesize[0], frame->linesize[1],
                                    frame->linesize[2],
                                    s->planes == 4 ? frame->linesize[3] : 0 };
            ret = vmx_cuda_decode_planes_to_device(s->inst, s->ten_bit ? 2 : 1, data, stride,
                                                   s->ten_bit ? 1023 : 0);
        } else if (ret == VMXCUDA_OK) {
            ret = vmx_cuda_decode_rgb_to_device(s->inst,
                      s->planes == 4 ? VMXCUDA_FMT_BGRA : VMXCUDA_FMT_BGRX,
                      frame->data[0], frame->linesize[0]);
        }
        if (vmx1_pop_context(avctx) < 0 || ret != VMXCUDA_OK) return AVERROR_EXTERNAL;
        return 0;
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
        ret = vmx1_store_planar(avctx, frame);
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
        return AVERROR(EINVAL);
    }
    return ret == VMXCUDA_OK ? 0 : AVERROR_EXTERNAL;
}

/* Queue one packet with the frame the device will write it into. */
static int vmx1_submit_packet(AVCodecContext* avctx, const AVPacket* pkt, AVFrame* dst)
{
    VMX1Context* s = avctx->priv_data;
    int ret;

#if CONFIG_FFNVCODEC
    if (avctx->pix_fmt == AV_PIX_FMT_CUDA) {
        if ((ret = vmx1_push_context(avctx)) < 0) return ret;
        if (s->hw_planar) {
            uint8_t* data[4] = { dst->data[0], dst->data[1], dst->data[2],
                                 s->planes == 4 ? dst->data[3] : NULL };
            const int stride[4] = { dst->linesize[0], dst->linesize[1], dst->linesize[2],
                                    s->planes == 4 ? dst->linesize[3] : 0 };
            ret = vmx_cuda_decode_submit_planes_to_device(s->inst, pkt->data, pkt->size,
                                                          s->ten_bit ? 2 : 1, data, stride,
                                                          s->ten_bit ? 1023 : 0);
        } else {
            ret = vmx_cuda_decode_submit_to_device(s->inst, pkt->data, pkt->size,
                      s->planes == 4 ? VMXCUDA_FMT_BGRA : VMXCUDA_FMT_BGRX,
                      dst->data[0], dst->linesize[0]);
        }
        if (vmx1_pop_context(avctx) < 0 || ret != VMXCUDA_OK) return AVERROR_EXTERNAL;
        return 0;
    }
#endif
    switch (avctx->pix_fmt) {
    case AV_PIX_FMT_YUV422P:
    case AV_PIX_FMT_YUVA422P:
    case AV_PIX_FMT_YUV422P10: {
        uint8_t* data[4] = { dst->data[0], dst->data[1], dst->data[2],
                             s->planes == 4 ? dst->data[3] : NULL };
        const int stride[4] = { dst->linesize[0], dst->linesize[1], dst->linesize[2],
                                s->planes == 4 ? dst->linesize[3] : 0 };
        ret = vmx_cuda_decode_submit_to_planes(s->inst, pkt->data, pkt->size,
                                               s->ten_bit ? 2 : 1, data, stride,
                                               s->ten_bit ? 1023 : 0);
        break;
    }
    case AV_PIX_FMT_UYVY422:
    case AV_PIX_FMT_YUYV422:
    case AV_PIX_FMT_BGRA:
    case AV_PIX_FMT_BGR0: {
        const int fmt = avctx->pix_fmt == AV_PIX_FMT_UYVY422 ? VMXCUDA_FMT_UYVY :
                        avctx->pix_fmt == AV_PIX_FMT_YUYV422 ? VMXCUDA_FMT_YUY2 :
                        avctx->pix_fmt == AV_PIX_FMT_BGRA    ? VMXCUDA_FMT_BGRA :
                                                               VMXCUDA_FMT_BGRX;
        ret = vmx_cuda_decode_submit_packed(s->inst, pkt->data, pkt->size, fmt,
                                            dst->data[0], dst->linesize[0]);
        break;
    }
    default:
        av_log(avctx, AV_LOG_ERROR, "vmx1: unsupported output format %d\n", avctx->pix_fmt);
        return AVERROR(EINVAL);
    }
    if (ret != VMXCUDA_OK) {
        av_log(avctx, AV_LOG_ERROR, "vmx1: bad frame (%d)\n", ret);
        return AVERROR_INVALIDDATA;
    }
    return 0;
}

static int vmx1_collect(AVCodecContext* avctx)
{
    VMX1Context* s = avctx->priv_data;
    int ret = VMXCUDA_OK;

#if CONFIG_FFNVCODEC
    if (avctx->pix_fmt == AV_PIX_FMT_CUDA) {
        int push = vmx1_push_context(avctx);
        if (push < 0) return push;
        ret = vmx_cuda_decode_retrieve(s->inst);
        if (vmx1_pop_context(avctx) < 0) return AVERROR_EXTERNAL;
        return ret == VMXCUDA_OK ? 0 : AVERROR_EXTERNAL;
    }
#endif
    ret = vmx_cuda_decode_retrieve(s->inst);
    return ret == VMXCUDA_OK ? 0 : AVERROR_EXTERNAL;
}

static int vmx1_receive_frame(AVCodecContext* avctx, AVFrame* frame)
{
    VMX1Context* s = avctx->priv_data;
    int ret;

    if (!s->depth) {
        if ((ret = ff_decode_get_packet(avctx, s->pkt)) < 0) return ret;
        ret = s->pkt->size ? vmx1_decode_one(avctx, frame, s->pkt) : AVERROR(EAGAIN);
        av_packet_unref(s->pkt);
        if (ret < 0) return ret;
        frame->pict_type = AV_PICTURE_TYPE_I;
        frame->flags |= AV_FRAME_FLAG_KEY;
        return 0;
    }

    /* Keep the queue full; only then is the oldest frame worth waiting for. */
    while (!s->draining && vmx_cuda_decode_in_flight(s->inst) < s->depth) {
        AVFrame* dst;
        ret = ff_decode_get_packet(avctx, s->pkt);
        if (ret == AVERROR_EOF) { s->draining = 1; break; }
        if (ret == AVERROR(EAGAIN)) break;
        if (ret < 0) return ret;
        if (!s->pkt->size) { av_packet_unref(s->pkt); continue; }
        dst = s->queue[s->qtail];
        av_frame_unref(dst);
        if ((ret = ff_get_buffer(avctx, dst, 0)) < 0) {
            av_packet_unref(s->pkt);
            return ret;
        }
        ret = vmx1_submit_packet(avctx, s->pkt, dst);
        av_packet_unref(s->pkt);
        if (ret < 0) { av_frame_unref(dst); return ret; }
        dst->pict_type = AV_PICTURE_TYPE_I;
        dst->flags |= AV_FRAME_FLAG_KEY;
        s->qtail = (s->qtail + 1) % s->depth;
    }
    if (!vmx_cuda_decode_in_flight(s->inst))
        return s->draining ? AVERROR_EOF : AVERROR(EAGAIN);
    if (!s->draining && vmx_cuda_decode_in_flight(s->inst) < s->depth)
        return AVERROR(EAGAIN);

    if ((ret = vmx1_collect(avctx)) < 0) return ret;
    av_frame_move_ref(frame, s->queue[s->qhead]);
    s->qhead = (s->qhead + 1) % s->depth;
    return 0;
}

static void vmx1_decode_flush(AVCodecContext* avctx)
{
    VMX1Context* s = avctx->priv_data;

    /* Collect and discard whatever the device still holds: the frames behind
     * it belong to the stream position being left. */
    while (s->depth && vmx_cuda_decode_in_flight(s->inst)) {
        if (vmx1_collect(avctx) < 0) break;
        av_frame_unref(s->queue[s->qhead]);
        s->qhead = (s->qhead + 1) % s->depth;
    }
    s->qhead = s->qtail = 0;
    s->draining = 0;
}

static av_cold int vmx1_decode_close(AVCodecContext* avctx)
{
    VMX1Context* s = avctx->priv_data;
    vmx1_queue_free(s);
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
    { "async_depth", "frames in flight (1 = one at a time, no added delay)",
      OFFSET(async_depth), AV_OPT_TYPE_INT, { .i64 = 3 }, 1, VMX1_MAX_DEPTH, VD },
    { "cuda_format", "what a CUDA output frame holds", OFFSET(cuda_format),
      AV_OPT_TYPE_INT, { .i64 = 0 }, 0, 2, VD, "cuda_format" },
    { "auto", "planar YUV for a ten-bit stream, packed RGB otherwise", 0,
      AV_OPT_TYPE_CONST, { .i64 = 0 }, 0, 0, VD, "cuda_format" },
    { "rgb", "8-bit BGRA or BGR0", 0, AV_OPT_TYPE_CONST, { .i64 = 1 }, 0, 0, VD,
      "cuda_format" },
    { "planar", "the stream's own planar YUV", 0, AV_OPT_TYPE_CONST, { .i64 = 2 }, 0, 0, VD,
      "cuda_format" },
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
    .p.capabilities = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY,
    .priv_data_size = sizeof(VMX1Context),
    .init           = vmx1_decode_init,
    FF_CODEC_RECEIVE_FRAME_CB(vmx1_receive_frame),
    .close          = vmx1_decode_close,
    .flush          = vmx1_decode_flush,
    .defaults       = vmx1_decode_defaults,
    .p.priv_class   = &vmx1_decode_class,
#if CONFIG_FFNVCODEC
    .hw_configs = vmx1_hw_configs,
#endif
    .caps_internal  = FF_CODEC_CAP_INIT_CLEANUP,
};

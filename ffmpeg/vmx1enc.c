/*
 * vmx1 encoder for FFmpeg.
 *
 * One packet per frame, no delay. The codec id is AV_CODEC_ID_VMX1 (the OMT
 * FourCC). Packed formats go straight to vmx_cuda_encode_*; planar 4:2:2 input
 * is written into the codec's planar buffers, which avoids a colour conversion
 * when the source is already YUV.
 */
#include "libavutil/imgutils.h"
#include "libavutil/mem.h"
#include "libavutil/intreadwrite.h"
#include "libavutil/opt.h"

#include "avcodec.h"
#include "codec_internal.h"
#include "encode.h"
#include "internal.h"
#include "vmx1.h"

#include <string.h>

static av_cold int vmx1_encode_init(AVCodecContext* avctx)
{
    VMX1Context* s = avctx->priv_data;

    if (avctx->width < 16 || avctx->height < 16) {
        av_log(avctx, AV_LOG_ERROR, "vmx1: minimum size is 16x16\n");
        return AVERROR(EINVAL);
    }
    if (avctx->width % 2) {
        av_log(avctx, AV_LOG_ERROR, "vmx1: width must be even\n");
        return AVERROR(EINVAL);
    }
    if (avctx->width > 7680 || avctx->height > 4320) {
        av_log(avctx, AV_LOG_ERROR, "vmx1: maximum size is 7680x4320\n");
        return AVERROR(EINVAL);
    }

    s->width = avctx->width;
    s->height = avctx->height;
    s->ten_bit = avctx->pix_fmt == AV_PIX_FMT_P216 || avctx->pix_fmt == AV_PIX_FMT_YUV422P10;

    switch (avctx->pix_fmt) {
    case AV_PIX_FMT_YUVA422P:
    case AV_PIX_FMT_BGRA:
        s->planes = 4;
        break;
    case AV_PIX_FMT_YUV422P:
    case AV_PIX_FMT_YUV422P10:
    case AV_PIX_FMT_UYVY422:
    case AV_PIX_FMT_YUYV422:
    case AV_PIX_FMT_BGR0:
    case AV_PIX_FMT_P216:
        s->planes = 3;
        break;
    default:
        av_log(avctx, AV_LOG_ERROR, "vmx1: unsupported input format %d\n", avctx->pix_fmt);
        return AVERROR(EINVAL);
    }

    if (!s->profile) s->profile = VMXCUDA_PROFILE_HQ;
    int colorspace = VMXCUDA_COLORSPACE_UNDEFINED;
    if (avctx->colorspace == AVCOL_SPC_BT709) colorspace = VMXCUDA_COLORSPACE_BT709;
    else if (avctx->colorspace == AVCOL_SPC_BT470BG || avctx->colorspace == AVCOL_SPC_SMPTE170M)
        colorspace = VMXCUDA_COLORSPACE_BT601;

    s->inst = vmx_cuda_create_ex(avctx->width, avctx->height, s->profile, colorspace,
                                 s->planes);
    if (!s->inst) {
        av_log(avctx, AV_LOG_ERROR, "vmx1: could not create codec instance\n");
        return AVERROR(ENOMEM);
    }
    if (s->backend >= 0 && vmx_cuda_set_backend(s->inst, s->backend) != VMXCUDA_OK) {
        av_log(avctx, AV_LOG_ERROR, "vmx1: requested backend unavailable\n");
        return AVERROR_EXTERNAL;
    }
    vmx_cuda_set_quality(s->inst, s->quality);

    avctx->extradata = av_mallocz(12 + AV_INPUT_BUFFER_PADDING_SIZE);
    if (!avctx->extradata) return AVERROR(ENOMEM);
    avctx->extradata_size = 12;
    memcpy(avctx->extradata, "VMX1", 4);
    AV_WL16(avctx->extradata + 4, s->width);
    AV_WL16(avctx->extradata + 6, s->height);
    avctx->extradata[8] = s->profile;
    avctx->extradata[9] = avctx->colorspace;
    avctx->extradata[10] = s->planes;
    avctx->extradata[11] = s->ten_bit ? 10 : 8;
    avctx->bits_per_raw_sample = s->ten_bit ? 10 : 8;
    return 0;
}

/* Fill the codec's planar buffers from planar YUV input. */
static int vmx1_fill_planar(VMX1Context* s, const AVFrame* frame)
{
    const int p216 = frame->format == AV_PIX_FMT_P216;
    const int planes = s->planes == 4 ? 4 : 3;

    for (int p = 0; p < planes; p++) {
        uint16_t* dst = vmx_cuda_plane_ptr(s->inst, p);
        const int stride = vmx_cuda_plane_stride(s->inst, p);
        const int w = (p == 1 || p == 2) ? s->width / 2 : s->width;
        const int input_plane = p216 && p > 0 ? 1 : p;
        const uint8_t* src = frame->data[input_plane];
        if (s->ten_bit) {
            for (int y = 0; y < s->height; y++) {
                const uint16_t* sp = (const uint16_t*)(src + (ptrdiff_t)y * frame->linesize[input_plane]);
                uint16_t* dp = dst + (size_t)y * stride;
                for (int x = 0; x < w; x++) {
                    int index = p216 && p > 0 ? 2 * x + p - 1 : x;
                    dp[x] = p216 ? sp[index] >> 6 : sp[index];
                }
            }
        } else {
            for (int y = 0; y < s->height; y++) {
                const uint8_t* sp = src + (ptrdiff_t)y * frame->linesize[input_plane];
                uint16_t* dp = dst + (size_t)y * stride;
                for (int x = 0; x < w; x++) dp[x] = sp[x];
            }
        }
    }
    return 0;
}

static int vmx1_encode(AVCodecContext* avctx, AVPacket* pkt, const AVFrame* frame,
                       int* got_packet)
{
    VMX1Context* s = avctx->priv_data;
    int ret = 0;

    switch (frame->format) {
    case AV_PIX_FMT_YUV422P:
    case AV_PIX_FMT_YUVA422P:
    case AV_PIX_FMT_YUV422P10:
    case AV_PIX_FMT_P216:
        ret = vmx1_fill_planar(s, frame);
        if (!ret) ret = vmx_cuda_encode_planar(s->inst, (frame->flags & AV_FRAME_FLAG_INTERLACED) ? 1 : 0);
        break;
    case AV_PIX_FMT_UYVY422:
        ret = vmx_cuda_encode_uyvy(s->inst, frame->data[0], frame->linesize[0],
                                   (frame->flags & AV_FRAME_FLAG_INTERLACED) ? 1 : 0);
        break;
    case AV_PIX_FMT_YUYV422:
        ret = vmx_cuda_encode_yuy2(s->inst, frame->data[0], frame->linesize[0],
                                   (frame->flags & AV_FRAME_FLAG_INTERLACED) ? 1 : 0);
        break;
    case AV_PIX_FMT_BGRA:
        ret = vmx_cuda_encode_bgra(s->inst, frame->data[0], frame->linesize[0],
                                   (frame->flags & AV_FRAME_FLAG_INTERLACED) ? 1 : 0);
        break;
    case AV_PIX_FMT_BGR0:
        ret = vmx_cuda_encode_bgrx(s->inst, frame->data[0], frame->linesize[0],
                                   (frame->flags & AV_FRAME_FLAG_INTERLACED) ? 1 : 0);
        break;
    default:
        return AVERROR(EINVAL);
    }
    if (ret != VMXCUDA_OK) {
        av_log(avctx, AV_LOG_ERROR, "vmx1: encode failed (%d)\n", ret);
        return AVERROR_EXTERNAL;
    }

    if ((ret = ff_get_encode_buffer(avctx, pkt, (size_t)avctx->width * avctx->height * 4,
                                    0)) < 0)
        return ret;

    int n = vmx_cuda_save(s->inst, pkt->data, pkt->size);
    if (n <= 0) {
        av_log(avctx, AV_LOG_ERROR, "vmx1: frame does not fit the output buffer\n");
        return AVERROR(ENOMEM);
    }
    av_shrink_packet(pkt, n);

    pkt->flags |= AV_PKT_FLAG_KEY;
    *got_packet = 1;
    return 0;
}

static av_cold int vmx1_encode_close(AVCodecContext* avctx)
{
    VMX1Context* s = avctx->priv_data;
    vmx_cuda_destroy(s->inst);
    s->inst = NULL;
    return 0;
}

#define OFFSET(x) offsetof(VMX1Context, x)
#define VE AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_ENCODING_PARAM
static const AVOption vmx1_encode_options[] = {
    { "quality", "VMX quality 0..100 (snapped to the preset table)", OFFSET(quality),
      AV_OPT_TYPE_INT, { .i64 = 80 }, 0, 100, VE },
    { "profile", "VMX profile (33 LQ, 66 SQ, 99 HQ, 133/166/199 OMT)", OFFSET(profile),
      AV_OPT_TYPE_INT, { .i64 = VMXCUDA_PROFILE_HQ }, 0, 255, VE },
    { "backend", "cpu or cuda", OFFSET(backend), AV_OPT_TYPE_INT,
      { .i64 = VMXCUDA_BACKEND_CUDA }, -1, VMXCUDA_BACKEND_CUDA, VE, "backend" },
    { "cpu", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = VMXCUDA_BACKEND_CPU }, 0, 0, VE, "backend" },
    { "cuda", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = VMXCUDA_BACKEND_CUDA }, 0, 0, VE, "backend" },
    { NULL }
};

static const AVClass vmx1_encode_class = {
    .class_name = "vmx_cuda",
    .item_name = av_default_item_name,
    .option = vmx1_encode_options,
    .version = LIBAVUTIL_VERSION_INT,
};

static const FFCodecDefault vmx1_encode_defaults[] = { { NULL } };

const FFCodec ff_vmx_cuda_encoder = {
    .p.name         = "vmx_cuda",
    .p.wrapper_name = "cuda",
    CODEC_LONG_NAME("nvVMX encoder for Open Media Transport VMX1"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_VMX1,
    .p.capabilities = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    .p.priv_class   = &vmx1_encode_class,
    .priv_data_size = sizeof(VMX1Context),
    .init           = vmx1_encode_init,
    FF_CODEC_ENCODE_CB(vmx1_encode),
    .close          = vmx1_encode_close,
    .defaults       = vmx1_encode_defaults,
    CODEC_PIXFMTS(AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUVA422P, AV_PIX_FMT_YUV422P10,
                  AV_PIX_FMT_UYVY422, AV_PIX_FMT_YUYV422, AV_PIX_FMT_BGRA,
                  AV_PIX_FMT_BGR0, AV_PIX_FMT_P216),
    .caps_internal  = FF_CODEC_CAP_INIT_CLEANUP,
};

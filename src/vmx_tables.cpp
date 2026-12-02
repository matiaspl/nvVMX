/*
 * Tables shared with the VMX1 bitstream definition.
 *
 * Values are taken from libvmx (MIT, Copyright (c) 2025 Open Media Transport
 * Contributors) so that quantisation, preset selection and colour conversion
 * behave identically. See LICENSE-libvmx.txt.
 */
#include "vmx_internal.h"

namespace vmx {

const BitrateRow BITRATE_TABLE[36] = {
    {PROFILE_HQ, 4320, 1320, 0, 80, 8},
    {PROFILE_OMT_HQ, 4320, 1200, 0, OMT_MINQ, 8},
    {PROFILE_SQ, 4320, 660, 3, 60, 8},
    {PROFILE_OMT_SQ, 4320, 600, 3, OMT_MINQ, 8},
    {PROFILE_LQ, 4320, 440, 3, 60, 8},
    {PROFILE_OMT_LQ, 4320, 400, 3, OMT_MINQ, 8},

    {PROFILE_HQ, 2160, 800, 0, 80, 4},
    {PROFILE_OMT_HQ, 2160, 600, 0, OMT_MINQ, 4},
    {PROFILE_SQ, 2160, 400, 3, 60, 4},
    {PROFILE_OMT_SQ, 2160, 300, 3, OMT_MINQ, 4},
    {PROFILE_LQ, 2160, 266, 3, 60, 4},
    {PROFILE_OMT_LQ, 2160, 200, 3, OMT_MINQ, 4},

    {PROFILE_HQ, 1440, 504, 0, 80, 4},
    {PROFILE_OMT_HQ, 1440, 450, 0, OMT_MINQ, 4},
    {PROFILE_SQ, 1440, 252, 3, 60, 4},
    {PROFILE_OMT_SQ, 1440, 300, 0, OMT_MINQ, 4},
    {PROFILE_LQ, 1440, 168, 3, 60, 4},
    {PROFILE_OMT_LQ, 1440, 120, 3, OMT_MINQ, 4},

    {PROFILE_HQ, 1080, 260, 0, 80, 2},
    {PROFILE_OMT_HQ, 1080, 260, 0, OMT_MINQ, 2},
    {PROFILE_SQ, 1080, 130, 3, 60, 2},
    {PROFILE_OMT_SQ, 1080, 200, 0, OMT_MINQ, 2},
    {PROFILE_LQ, 1080, 86, 3, 60, 2},
    {PROFILE_OMT_LQ, 1080, 86, 3, OMT_MINQ, 2},

    {PROFILE_HQ, 720, 136, 0, 80, 2},
    {PROFILE_OMT_HQ, 720, 136, 0, OMT_MINQ, 2},
    {PROFILE_SQ, 720, 68, 3, 60, 2},
    {PROFILE_OMT_SQ, 720, 68, 3, OMT_MINQ, 2},
    {PROFILE_LQ, 720, 45, 3, 60, 2},
    {PROFILE_OMT_LQ, 720, 45, 3, OMT_MINQ, 2},

    {PROFILE_HQ, 0, 72, 0, 80, 2},
    {PROFILE_OMT_HQ, 0, 72, 0, OMT_MINQ, 2},
    {PROFILE_SQ, 0, 36, 3, 60, 2},
    {PROFILE_OMT_SQ, 0, 36, 3, OMT_MINQ, 2},
    {PROFILE_LQ, 0, 24, 3, 60, 2},
    {PROFILE_OMT_LQ, 0, 24, 3, OMT_MINQ, 2},
};

const int QUALITY[QUALITY_COUNT] = { 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18,
                                     20, 22, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64 };

const uint16_t DEFAULT_QUANT_MATRIX[64] = {
    16, 16, 19, 22, 26, 27, 29, 34,
    16, 16, 22, 24, 27, 29, 34, 37,
    19, 22, 26, 27, 29, 34, 34, 38,
    22, 22, 26, 27, 29, 34, 37, 40,
    22, 26, 27, 29, 32, 35, 40, 48,
    26, 27, 29, 32, 35, 40, 48, 58,
    26, 27, 29, 34, 38, 46, 56, 69,
    27, 29, 35, 38, 46, 56, 69, 83
};

const uint8_t ZIGZAG[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

const ShortRGB RGB_YUV_709[3] = { {47, 157, 16}, {-26, -86, 112}, {112, -102, -10} };
const ShortRGB RGB_YUV_601[3] = { {66, 129, 25}, {-38, -74, 112}, {112, -94, -18} };

const short YUV_RGB_709[5] = { 19077, 29372, 3494, 8731, 17305 };
const short YUV_RGB_601[5] = { 19077, 26149, 6419, 13320, 16525 };

int quality_index_for(int quality)
{
    // Mirrors VMX_SetQualityInternal: first preset whose scalar reaches 100-q,
    // with the reported quality snapping to 100 - QUALITY[i].
    int q = quality;
    if (q > MAXQ) q = MAXQ;
    int target = 100 - q;
    for (int i = 0; i < QUALITY_COUNT; i++) {
        if (QUALITY[i] >= target) return i;
    }
    return QUALITY_COUNT - 1;
}

int quality_value_for_index(int index)
{
    if (index < 0) index = 0;
    if (index >= QUALITY_COUNT) index = QUALITY_COUNT - 1;
    return 100 - QUALITY[index];
}

} // namespace vmx

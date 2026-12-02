#!/bin/sh
# Add the VMX1 encoder/decoder to an FFmpeg source tree.
#
#   ./ffmpeg/apply.sh /path/to/ffmpeg
#
# The script is idempotent: re-running it will not duplicate entries. It copies
# vmx1.h / vmx1enc.c / vmx1dec.c into libavcodec, adds the codec id, the codec
# descriptor and the encoder/decoder registrations, then you build FFmpeg as
# usual with --enable-libnvvmx pointing at the installed nvvmx library.
set -e

root=${1:-}
if [ -z "$root" ] || [ ! -f "$root/configure" ]; then
    echo "usage: $0 /path/to/ffmpeg" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)

for f in vmx1.h vmx1enc.c vmx1dec.c; do
    cp "$here/$f" "$root/libavcodec/$f"
done

# --- codec id --------------------------------------------------------------
if ! grep -q "AV_CODEC_ID_VMX1" "$root/libavcodec/codec_id.h"; then
    python3 - "$root/libavcodec/codec_id.h" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
marker = "    AV_CODEC_ID_FIRST_UNKNOWN = 0x18000,"
assert marker in s, "codec_id.h: FIRST_UNKNOWN marker not found"
s = s.replace(marker, marker + "\n    AV_CODEC_ID_VMX1 = MKBETAG('V','M','X','1'),")
open(p, "w").write(s)
PY
fi

# --- codec descriptor ------------------------------------------------------
if ! grep -q "AV_CODEC_ID_VMX1" "$root/libavcodec/codec_desc.c"; then
    # codec_descriptors[] is searched with a binary search, so the table must
    # stay sorted by id. AV_CODEC_ID_VMX1 is larger than every existing id, so
    # the entry goes at the end of the array.
    python3 - "$root/libavcodec/codec_desc.c" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
marker = "static const AVCodecDescriptor codec_descriptors[] = {"
assert marker in s, "codec_desc.c: descriptor table not found"
start = s.index(marker)
end = s.index("\n};", start)
entry = ("\n    {\n"
         "        .id     = AV_CODEC_ID_VMX1,\n"
         "        .type   = AVMEDIA_TYPE_VIDEO,\n"
         "        .name   = \"vmx1\",\n"
         "        .long_name = NULL_IF_CONFIG_SMALL(\"Open Media Transport VMX1\"),\n"
         "        .props  = AV_CODEC_PROP_INTRA_ONLY | AV_CODEC_PROP_LOSSY,\n"
         "    },")
s = s[:end] + entry + s[end:]
open(p, "w").write(s)
PY
fi

# Upgrade registrations from earlier versions of this patch before adding entries.
python3 - "$root" <<'PYUPGRADE'
from pathlib import Path
import sys
root = Path(sys.argv[1])
for path, prefix in [("libavcodec/allcodecs.c", "ff_"), ("configure", ""),
                     ("libavcodec/Makefile", "CONFIG_")]:
    p = root / path
    original = p.read_text()
    updated = original.replace("vmxcuda", "nvvmx")
    for role in ("encoder", "decoder"):
        for old in ("vmx1", "vmx1_cuda", "nvvmx"):
            before, after = f"{old}_{role}", f"vmx_cuda_{role}"
            if prefix == "CONFIG_":
                before, after = before.upper(), after.upper()
            updated = updated.replace(prefix + before, prefix + after)
    if updated != original:
        p.write_text(updated)
PYUPGRADE

# --- declare the codec symbols (configure scans these) ---
if ! grep -q "ff_vmx_cuda_decoder" "$root/libavcodec/allcodecs.c"; then
    python3 - "$root/libavcodec/allcodecs.c" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
marker = "extern const FFCodec ff_vp9_decoder;"
assert marker in s, "allcodecs.c: vp9 decoder marker not found"
s = s.replace(marker, marker +
              "\nextern const FFCodec ff_vmx_cuda_decoder;"
              "\nextern const FFCodec ff_vmx_cuda_encoder;", 1)
open(p, "w").write(s)
PY
fi

# Register the video FourCC for AVI muxing and demuxing.
python3 - "$root/libavformat/riff.c" <<'PYRIFF'
import sys
p = sys.argv[1]
s = open(p).read()
if "AV_CODEC_ID_VMX1" not in s:
    marker = "const AVCodecTag ff_codec_bmp_tags[] = {"
    assert marker in s, "riff.c: video tag table not found"
    s = s.replace(marker, marker + "\n    { AV_CODEC_ID_VMX1, MKTAG('V', 'M', 'X', '1') },", 1)
    open(p, "w").write(s)
PYRIFF

# --- configure: --enable-libnvvmx ---------------------------------------
# Each insertion is guarded separately so the script is idempotent even if it
# was interrupted half way through.
python3 - "$root/configure" <<'PY2'
import sys
p = sys.argv[1]
s = open(p).read()
changed = False

if "    libnvvmx\n" not in s:
    marker = 'EXTERNAL_LIBRARY_LIST="\n'
    assert marker in s, "configure: EXTERNAL_LIBRARY_LIST not found"
    s = s.replace(marker, marker + "    libnvvmx\n", 1)
    changed = True

if "vmx_cuda_encoder_deps=" not in s:
    anchor = "vp9_d3d11va_hwaccel_deps="
    assert anchor in s, "configure: codec dependency section not found"
    s = s.replace(anchor, 'vmx_cuda_encoder_deps="libnvvmx"\nvmx_cuda_decoder_deps="libnvvmx"\n' + anchor, 1)
    changed = True

if "enabled libnvvmx" not in s:
    anchor = "enabled libvpx "
    assert anchor in s, "configure: libvpx anchor not found"
    block = ("enabled libnvvmx        && {\n"
             "    check_lib libnvvmx nvvmx.h vmx_cuda_create -lnvvmx ||\n"
             "        die \"ERROR: libnvvmx not found\"\n"
             "}\n\n")
    s = s.replace(anchor, block + anchor, 1)
    changed = True

if "libnvvmx_extralibs" not in s:
    anchor = 'avcodec_extralibs="'
    assert anchor in s, "configure: avcodec_extralibs not found"
    s = s.replace(anchor, anchor + "libnvvmx_extralibs ", 1)
    changed = True

if changed:
    open(p, "w").write(s)
PY2

# --- build ----------------------------------------------------------------
if ! grep -q "vmx1enc.o" "$root/libavcodec/Makefile"; then
    cat >> "$root/libavcodec/Makefile" <<'EOF'

# Open Media Transport VMX1 (nvVMX). Both codecs need the external library.
OBJS-$(CONFIG_VMX_CUDA_DECODER)            += vmx1dec.o
OBJS-$(CONFIG_VMX_CUDA_ENCODER)            += vmx1enc.o
EXTRALIBS-$(CONFIG_VMX_CUDA_DECODER)       += $(libnvvmx_extralibs)
EXTRALIBS-$(CONFIG_VMX_CUDA_ENCODER)       += $(libnvvmx_extralibs)
EOF
fi

if ! grep -q "vmx_cuda_encoder" "$root/libavcodec/codec_list.c" 2>/dev/null; then
    echo "note: codec_list.c is generated by configure; rerun configure"
fi

echo "vmx1: applied to $root"
echo "next: ./configure --enable-libnvvmx --enable-encoder=vmx_cuda --enable-decoder=vmx_cuda ..."

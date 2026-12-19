#!/bin/bash
# Benchmark nvVMX on a CUDA machine, reporting the GPU time per frame next to
# the wall time, so a host-bound case can be told from a GPU-bound one.
#
#   tools/gpu_bench.sh [workdir]        (default workdir: ./gpu_bench)
#
# For each case it reports, for encode and decode separately:
#   - throughput, as the median of several runs, with the spread
#   - the per-frame wall time with the fixed cost of a run removed, and that
#     cost, since creating a CUDA context takes a few tenths of a second and a
#     short run would otherwise charge it to the codec
#   - GPU kernel time and copy time per frame, from an nsys trace of one run
#   - the kernels' share of that steady-state wall time
#   - the busiest kernels of that trace, per frame, which is what says where
#     the GPU time actually goes
# and, for the FFmpeg cases, what FFmpeg needs just to read and pass the source
# frames, which at 2160p is a large part of the total.
#
# Kernels and copies overlap, and overlap more with frames in flight, so a
# share near or above 100% means the case is GPU-bound; a low share means the
# GPU is waiting for the host.
#
# Each stage is measured twice: one frame at a time, and with GPU_BENCH_DEPTH
# frames in flight. The profiler pass is only run on the second, since that is
# the one worth looking at; with GPU_BENCH_DEPTH=1 only the first is run.
#
# This script measures an existing build; it builds nothing. Before running it:
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVMXCUDA_WITH_CUDA=ON ...
#   cmake --build build -j
# The FFmpeg cases additionally need an FFmpeg built with ffmpeg/apply.sh and
# --enable-libnvvmx; point GPU_BENCH_FFMPEG at its binary. Without it, only the
# library cases run.
#
# Needs: an NVIDIA driver and a usable device; nsys for the GPU times (from
# PATH, or next to nvcc, or under /opt/nvidia/nsight-systems).
#
# Environment:
#   GPU_BENCH_FFMPEG=/path/to/ffmpeg   patched FFmpeg for the FFmpeg cases
#   GPU_BENCH_BUILD=build              the nvVMX build directory
#   GPU_BENCH_CASES="1080p_yuv422p ..." run only these cases
#   GPU_BENCH_REPS=3                   timed runs per measurement (min 1)
#   GPU_BENCH_DEPTH=3                  frames in flight for the second row (1 = skip it)
#   GPU_BENCH_FRAMES_1080=300          frames per 1080p case
#   GPU_BENCH_FRAMES_2160=150          frames per 2160p case
#   GPU_BENCH_NO_NSYS=1                skip the profiler passes
#   GPU_BENCH_SCRATCH=/dev/shm         where source frames are staged
set -u

here=$(cd "$(dirname "$0")/.." && pwd)
work=${1:-$PWD/gpu_bench}
mkdir -p "$work"
work=$(cd "$work" && pwd)
report=$work/report.txt
logs=$work/logs
mkdir -p "$logs"
: > "$report"

build=${GPU_BENCH_BUILD:-$here/build}
reps=${GPU_BENCH_REPS:-3}
frames_1080=${GPU_BENCH_FRAMES_1080:-300}
frames_2160=${GPU_BENCH_FRAMES_2160:-150}
ffmpeg_bin=${GPU_BENCH_FFMPEG:-}
depth=${GPU_BENCH_DEPTH:-3}
[ "$reps" -ge 1 ] 2>/dev/null || reps=1
[ "$depth" -ge 1 ] 2>/dev/null || depth=1

say() { printf '%s\n' "$*" | tee -a "$report"; }

# ---------------------------------------------------------------- environment

vmxcli=$build/vmxcli
[ -x "$vmxcli" ] || { echo "no $vmxcli: build the project first" >&2; exit 2; }
if ! "$vmxcli" roundtrip --width 64 --height 64 >/dev/null 2>&1; then
    echo "$vmxcli does not run" >&2; exit 2
fi
backend=$("$vmxcli" roundtrip --width 64 --height 64 2>/dev/null |
          sed -n 's/.*"backend":"\([a-z]*\)".*/\1/p')
if [ "$backend" != cuda ]; then
    echo "the library reports backend '$backend': build with -DVMXCUDA_WITH_CUDA=ON on a CUDA host" >&2
    exit 2
fi

nsys=${NSYS:-}
if [ -z "$nsys" ] && [ -z "${GPU_BENCH_NO_NSYS:-}" ]; then
    nsys=$(command -v nsys || true)
    if [ -z "$nsys" ]; then
        for c in "$(command -v nvcc)" /usr/local/cuda*/bin/nvcc; do
            [ -n "$c" ] && [ -x "$(dirname "$c")/nsys" ] && { nsys=$(dirname "$c")/nsys; break; }
        done
    fi
    [ -n "$nsys" ] || nsys=$(ls -1 /opt/nvidia/nsight-systems/*/target-linux-x64/nsys 2>/dev/null | tail -1)
fi
[ -n "${GPU_BENCH_NO_NSYS:-}" ] && nsys=

# Source frames are large; stage them on a tmpfs when one has room.
scratch=${GPU_BENCH_SCRATCH:-/dev/shm}
if [ ! -d "$scratch" ] || [ ! -w "$scratch" ]; then scratch=$work; fi
shm=$scratch/nvvmx-bench.$$
mkdir -p "$shm"
cleanup() { rm -rf "$shm"; }
trap cleanup EXIT INT TERM

gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
say "nvVMX GPU benchmark -- $(date -u '+%Y-%m-%d %H:%M UTC')"
say "  gpu:     ${gpu:-unknown}"
say "  build:   $build"
say "  nsys:    ${nsys:-none (GPU times skipped)}"
say "  ffmpeg:  ${ffmpeg_bin:-none (library cases only)}"
say "  scratch: $scratch ($(df -h "$scratch" 2>/dev/null | awk 'NR==2 {print $4}') free)"
say "  runs:    $reps timed per measurement, median reported"
if [ "$depth" -gt 1 ]; then
    say "  flight:  one frame at a time, then $depth frames in flight"
else
    say "  flight:  one frame at a time"
fi
say ""

if [ -n "$ffmpeg_bin" ] && ! "$ffmpeg_bin" -hide_banner -h encoder=vmx_cuda >/dev/null 2>&1; then
    say "note: $ffmpeg_bin has no vmx_cuda encoder; skipping the FFmpeg cases"
    say ""
    ffmpeg_bin=
fi

# ---------------------------------------------------------------- measurement

# median FILE -> the median of the numbers in FILE, and the min and max
median() {
    sort -g "$1" | awk '{ v[NR] = $1 }
        END { if (NR == 0) { print "0 0 0"; exit }
              m = (NR % 2) ? v[(NR+1)/2] : (v[NR/2] + v[NR/2+1]) / 2
              printf "%.1f %.1f %.1f\n", m, v[1], v[NR] }'
}

# timed FRAMES CMD... -> median throughput over $reps runs, as $t_fps and
# $t_ms per frame, the median elapsed seconds as $t_secs, and a spread string
# in $t_spread. Returns 1 if any run failed.
timed() {
    local frames=$1; shift
    local f=$shm/times s=$shm/secs; : > "$f"; : > "$s"
    local r t0 t1
    for r in $(seq 1 "$reps"); do
        t0=$(date +%s.%N)
        "$@" >"$logs/run.log" 2>&1 || return 1
        t1=$(date +%s.%N)
        awk -v a="$t0" -v b="$t1" -v n="$frames" 'BEGIN { printf "%.4f\n", n / (b - a) }' >> "$f"
        awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.4f\n", b - a }' >> "$s"
    done
    local lo hi
    read -r t_fps lo hi < <(median "$f")
    read -r t_secs _ _ < <(median "$s")
    t_ms=$(awk -v v="$t_fps" 'BEGIN { printf "%.3f", 1000 / v }')
    if [ "$reps" -gt 1 ]; then
        t_spread=$(awk -v lo="$lo" -v hi="$hi" -v m="$t_fps" \
                       'BEGIN { printf " [%.1f-%.1f, %.1f%%]", lo, hi, 100 * (hi - lo) / m }')
    else
        t_spread=""
    fi
    return 0
}

# steady FRAMES ONE_SECS N_SECS -> the per-frame wall time in ms with the fixed
# cost of a run removed, and that fixed cost. A CUDA context costs a few tenths
# of a second to create, which a short run would otherwise charge to the codec
# (nvProRes item 2: separate startup from steady state).
steady() {
    awk -v n="$1" -v one="$2" -v all="$3" 'BEGIN {
        if (n > 1 && all > one) printf "%.3f %.2f", 1000 * (all - one) / (n - 1), one
        else printf "%.3f %.2f", 1000 * all / n, 0 }'
}

# nsys_total REPORT FILE -> the sum of a report's "Total Time (ns)" column
nsys_total() {
    "$nsys" stats -q --force-export=true -r "$1" -f csv "$2" 2>/dev/null |
        python3 -c 'import csv, sys
print(sum(float(r["Total Time (ns)"]) for r in csv.DictReader(sys.stdin)))' 2>/dev/null || echo 0
}

# top_kernels REPORT FRAMES -> the busiest kernels of a trace, as
# "name A.AAA ms, name B.BBB ms, ..." per frame. This is what says which kernel
# to work on, so it is printed for every case.
top_kernels() {
    "$nsys" stats -q --force-export=true -r cuda_gpu_kern_sum -f csv "$1" 2>/dev/null |
        python3 -c 'import csv, re, sys
rows = sorted(csv.DictReader(sys.stdin), key=lambda r: -float(r["Total Time (ns)"]))
f = float(sys.argv[1])
out = []
for r in rows[:4]:
    # the demangled name, without its template and parameter clutter
    n = re.sub(r"\(.*", "", r["Name"]).split("<")[0].split("::")[-1].strip()
    out.append("%s %.3f ms" % (n or "?", float(r["Total Time (ns)"]) / 1e6 / f))
print(", ".join(out))' "$2" 2>/dev/null || echo ""
}

# gpu_time FRAMES WALL_MS CMD... -> "kernels X ms (N% of wall), copies Y ms"
# from one profiled run of the same command, and the busiest kernels in
# $shm/top (it runs in a command substitution, so it cannot set a variable in
# the caller). WALL_MS comes from a run without the profiler, so the share is
# not distorted by its overhead.
gpu_time() {
    local frames=$1 wall=$2; shift 2
    : > "$shm/top"
    [ -n "$nsys" ] || { printf "n/a (no nsys)"; return; }
    local rep=$logs/nsys
    rm -f "$rep.nsys-rep" "$rep.sqlite"
    if ! "$nsys" profile -t cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node \
            -o "$rep" -f true --stats=false "$@" >"$logs/nsys.log" 2>&1; then
        printf "failed (see logs/nsys.log)"; return
    fi
    local kern copy
    kern=$(nsys_total cuda_gpu_kern_sum "$rep.nsys-rep")
    copy=$(nsys_total cuda_gpu_mem_time_sum "$rep.nsys-rep")
    top_kernels "$rep.nsys-rep" "$frames" > "$shm/top"
    rm -f "$rep.nsys-rep" "$rep.sqlite"
    case $kern in 0|0.0|"") printf "failed (no kernels in the trace)"; return ;; esac
    awk -v k="$kern" -v c="$copy" -v f="$frames" -v w="$wall" 'BEGIN {
        k = k / 1e6 / f; c = c / 1e6 / f
        if (w > 0) printf "kernels %.3f ms (%.0f%% of wall), copies %.3f ms", k, 100 * k / w, c
        else printf "kernels %.3f ms, copies %.3f ms", k, c }'
}

# say_gpu INDENT FRAMES WALL_MS CMD... -> the gpu_time line, then the kernels
say_gpu() {
    local indent=$1; shift
    local line top
    line=$(gpu_time "$@")
    say "${indent}${line}"
    top=$(cat "$shm/top" 2>/dev/null)
    [ -n "$top" ] && say "${indent}busiest: ${top}"
    return 0
}

# ---------------------------------------------------------------------- cases
#
# name:w:h:ffmpeg-pix_fmt:vmxcli-fmt:planes
#
# The library and FFmpeg rows of a case feed the codec differently: the FFmpeg
# row uses the planar pixel format named by the case, the library row uses the
# packed format vmxcli accepts for the same plane count, which the row states.
# (vmxcli bench has no UYVA path, so the 4-plane rows use BGRA, which adds an
# RGB to YUV conversion the planar path does not do.)
cases="
1080p_yuv422p:1920:1080:yuv422p:uyvy:3
1080p_yuva422p:1920:1080:yuva422p:bgra:4
1080p_yuv422p10:1920:1080:yuv422p10le:p216:3
2160p_yuv422p:3840:2160:yuv422p:uyvy:3
2160p_yuva422p:3840:2160:yuva422p:bgra:4
2160p_yuv422p10:3840:2160:yuv422p10le:p216:3
"

want() {
    [ -z "${GPU_BENCH_CASES:-}" ] && return 0
    case " $GPU_BENCH_CASES " in *" $1 "*) return 0 ;; *) return 1 ;; esac
}

run_library_case() {   # name w h vmxcli-fmt planes frames
    local name=$1 w=$2 h=$3 fmt=$4 planes=$5 n=$6
    local d
    for d in $(flight_list); do
        library_row "$w" "$h" "$fmt" "$planes" "$n" "$d"
    done
}

# flight_list -> the queue depths to measure, one at a time first
flight_list() {
    if [ "$depth" -gt 1 ]; then printf '0 %s\n' "$depth"; else printf '0\n'; fi
}

# flight_label DEPTH -> how a row says how many frames were in flight
flight_label() {
    if [ "$1" = 0 ]; then printf 'one at a time'; else printf '%s in flight' "$1"; fi
}

library_row() {        # w h vmxcli-fmt planes frames depth
    local w=$1 h=$2 fmt=$3 planes=$4 n=$5 d=$6
    local bench=("$vmxcli" bench --width "$w" --height "$h" --frames "$n"
                 --fmt "$fmt" --planes "$planes" --backend cuda --depth "$d")
    local ef=$shm/ef df=$shm/df em=$shm/em dm=$shm/dm
    : > "$ef"; : > "$df"; : > "$em"; : > "$dm"
    local r out
    for r in $(seq 1 "$reps"); do
        if ! out=$("${bench[@]}" 2>"$logs/run.log"); then
            say "  library         failed (see logs/run.log)"
            return
        fi
        # vmxcli bench times each stage itself, so these exclude process
        # startup and the generation of the source frames.
        printf '%s' "$out" | sed -n 's/.*"enc_fps":\([0-9.]*\).*/\1/p' >> "$ef"
        printf '%s' "$out" | sed -n 's/.*"dec_fps":\([0-9.]*\).*/\1/p' >> "$df"
        printf '%s' "$out" | sed -n 's/.*"enc_ms":\([0-9.]*\).*/\1/p' >> "$em"
        printf '%s' "$out" | sed -n 's/.*"dec_ms":\([0-9.]*\).*/\1/p' >> "$dm"
    done
    local enc dec encms decms lo hi both
    read -r enc lo hi < <(median "$ef")
    local espread=""
    [ "$reps" -gt 1 ] && espread=$(awk -v lo="$lo" -v hi="$hi" 'BEGIN { printf " [%.1f-%.1f]", lo, hi }')
    read -r dec lo hi < <(median "$df")
    local dspread=""
    [ "$reps" -gt 1 ] && dspread=$(awk -v lo="$lo" -v hi="$hi" 'BEGIN { printf " [%.1f-%.1f]", lo, hi }')
    read -r encms _ _ < <(median "$em")
    read -r decms _ _ < <(median "$dm")
    both=$(awk -v a="$encms" -v b="$decms" 'BEGIN { printf "%.3f", a + b }')
    say "  library ($(printf '%-5s' "$fmt")) $(flight_label "$d"): enc ${enc} fps${espread}, dec ${dec} fps${dspread}"
    # Only the busiest row is worth a profiler pass.
    if [ "$d" != 0 ] || [ "$depth" = 1 ]; then
        say_gpu "                  " "$n" "$both" "${bench[@]}"
        say "                  (one process encodes and decodes every frame, so the GPU time"
        say "                   covers both and the share is of ${both} ms, encode plus decode)"
    fi
}

run_ffmpeg_case() {    # name w h pix_fmt frames
    local name=$1 w=$2 h=$3 pf=$4 n=$5
    local raw=$shm/src.yuv clip=$shm/clip.avi
    local need_mb=$(( (w * h * 4 * n) / 1048576 + 256 ))
    local free_mb
    free_mb=$(df -Pm "$scratch" | awk 'NR==2 {print $4}')
    if [ "$free_mb" -lt "$need_mb" ]; then
        say "  ffmpeg          skipped: needs ~${need_mb} MB in $scratch, ${free_mb} MB free"
        return
    fi
    if ! "$ffmpeg_bin" -hide_banner -loglevel error -y -f lavfi \
            -i "testsrc2=size=${w}x${h}:rate=50" -frames:v "$n" -pix_fmt "$pf" \
            -f rawvideo "$raw" >"$logs/source.log" 2>&1; then
        say "  ffmpeg          skipped: could not make a $pf source (see logs/source.log)"
        return
    fi

    local base=("$ffmpeg_bin" -hide_banner -loglevel error -y)
    local inargs=(-f rawvideo -pix_fmt "$pf" -s "${w}x${h}" -r 50 -i "$raw")
    local ms fixed one d ad

    # What FFmpeg needs just to read and pass these frames, steady state.
    local floor="n/a"
    if timed 1 "${base[@]}" "${inargs[@]}" -c:v wrapped_avframe -frames:v 1 -f null -; then
        one=$t_secs
        if timed "$n" "${base[@]}" "${inargs[@]}" -c:v wrapped_avframe -f null -; then
            read -r ms fixed < <(steady "$n" "$one" "$t_secs")
            floor=$(awk -v m="$ms" 'BEGIN { printf "%.1f fps", 1000 / m }')
        fi
    fi

    for d in $(flight_list); do
        ad=$([ "$d" = 0 ] && echo 1 || echo "$d")
        local enc=(-c:v vmx_cuda -quality 80 -async_depth "$ad")
        if timed 1 "${base[@]}" "${inargs[@]}" "${enc[@]}" -frames:v 1 -f null -; then
            one=$t_secs
        else
            one=0
        fi
        if timed "$n" "${base[@]}" "${inargs[@]}" "${enc[@]}" -f null -; then
            read -r ms fixed < <(steady "$n" "$one" "$t_secs")
            say "  ffmpeg encode   $(flight_label "$d"): ${t_fps} fps over ${n} frames${t_spread};" \
                "${ms} ms/frame steady after ${fixed} s startup; source floor ${floor}"
            [ "$d" != 0 ] || [ "$depth" = 1 ] &&
                say_gpu "                  " "$n" "$ms" "${base[@]}" "${inargs[@]}" "${enc[@]}" -f null -
        else
            say "  ffmpeg encode   $(flight_label "$d"): failed (see logs/run.log)"
        fi
    done

    local enc=(-c:v vmx_cuda -quality 80 -async_depth 1)
    if ! "${base[@]}" "${inargs[@]}" "${enc[@]}" "$clip" >"$logs/clip.log" 2>&1; then
        say "  ffmpeg decode   skipped: could not write a clip (see logs/clip.log)"
        rm -f "$raw"; return
    fi
    rm -f "$raw"
    for d in $(flight_list); do
        ad=$([ "$d" = 0 ] && echo 1 || echo "$d")
        local dec=(-c:v vmx_cuda -async_depth "$ad" -i "$clip")
        if timed 1 "${base[@]}" "${dec[@]}" -frames:v 1 -f null -; then
            one=$t_secs
        else
            one=0
        fi
        if timed "$n" "${base[@]}" "${dec[@]}" -f null -; then
            read -r ms fixed < <(steady "$n" "$one" "$t_secs")
            say "  ffmpeg decode   $(flight_label "$d"): ${t_fps} fps over ${n} frames${t_spread};" \
                "${ms} ms/frame steady after ${fixed} s startup"
            [ "$d" != 0 ] || [ "$depth" = 1 ] &&
                say_gpu "                  " "$n" "$ms" "${base[@]}" "${dec[@]}" -f null -
        else
            say "  ffmpeg decode   $(flight_label "$d"): failed (see logs/run.log)"
        fi
    done
    rm -f "$clip"
}

for spec in $cases; do
    IFS=: read -r name w h pf fmt planes <<< "$spec"
    want "$name" || continue
    case $h in 2160) n=$frames_2160 ;; *) n=$frames_1080 ;; esac
    say "$name ($pf, $n frames)"
    run_library_case "$name" "$w" "$h" "$fmt" "$planes" "$n"
    [ -n "$ffmpeg_bin" ] && run_ffmpeg_case "$name" "$w" "$h" "$pf" "$n"
    say ""
done

say "report: $report"

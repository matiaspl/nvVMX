#!/bin/sh
# Build and run tests/device_reader_test.cpp: the device bit reader checked on
# the host, without a CUDA toolkit or a GPU.
#
# Uses tests/cuda_stub/cuda_runtime.h in place of the real runtime, so the
# __device__ functions in src/cuda/vmx_device.cuh compile and run as plain host
# code. Keep it out of CMake: a CUDA build's own include path would pull in the
# real cuda_runtime.h and the functions would no longer be runnable here.
set -e
root=$(dirname "$0")/..
cxx=${CXX:-c++}
out=${TMPDIR:-/tmp}/vmx_device_reader_test.$$
trap 'rm -f "$out"' EXIT
"$cxx" -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter \
    -I "$root/tests/cuda_stub" -I "$root/src" -I "$root/src/cuda" \
    -o "$out" "$root/tests/device_reader_test.cpp"
"$out"

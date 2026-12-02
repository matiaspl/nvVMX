#!/bin/sh
# Syntax-check the CUDA sources without a CUDA toolkit or GPU.
#
# Uses clang's CUDA front end (which understands <<<...>>>) in host-only mode
# with -nocudainc/-nocudalib, plus tests/cuda_stub/cuda_runtime.h for the
# runtime API surface. Catches typos and type errors; does not need nvcc.
set -e
root=$(dirname "$0")/..
cxx=${CXX:-clang++}
status=0
for f in "$root"/src/cuda/*.cu; do
  echo "checking $(basename "$f")"
  if ! "$cxx" -std=c++17 -x cuda --cuda-host-only -nocudainc -nocudalib \
      -fsyntax-only -Wall -Wextra -Wno-unused-parameter -Wno-unknown-cuda-version \
      -I "$root/tests/cuda_stub" -I "$root/src" -I "$root/src/cuda" "$f"; then
    status=1
  fi
done
echo "checking backend host code"
if ! "$cxx" -std=c++17 -fsyntax-only -Wall -Wextra -Wno-unused-parameter \
    -I "$root/tests/cuda_stub" -I "$root/src" -I "$root/src/cuda" -I "$root/include" \
    "$root/src/cuda/vmx_backend_cuda.cpp"; then
  status=1
fi
[ $status -eq 0 ] && echo "cuda sources: syntax OK"
exit $status

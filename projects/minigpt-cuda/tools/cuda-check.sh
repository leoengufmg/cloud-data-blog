#!/usr/bin/env bash
# Compile-checks every .cu file without a GPU or nvcc: clang++ + official NVIDIA headers from PyPI.
# Usage: bash projects/minigpt-cuda/tools/cuda-check.sh   (from the repo root or anywhere)
# Exit code != 0 if any file fails. Device code is fully compiled to PTX for sm_75 and sm_86.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
SHIM="${CUDA_SHIM:-/opt/cuda-shim}"
command -v clang++ >/dev/null || { echo "ERROR: clang++ not found (install clang)"; exit 2; }
if [ ! -f "$SHIM/bin/ptxas" ] || [ ! -f "$SHIM/include/cuda_runtime.h" ]; then
  echo "Setting up CUDA headers in $SHIM ..."
  pip install --break-system-packages -q nvidia-cuda-runtime-cu12 nvidia-cuda-nvcc-cu12 \
      nvidia-curand-cu12 nvidia-cuda-cccl-cu12 2>&1 | grep -v -i warning || true
  NV="$(python3 -c 'import nvidia,os;print(os.path.dirname(nvidia.__path__[0]))')/nvidia"
  mkdir -p "$SHIM"/{bin,nvvm,lib64,include}
  for pkg in cuda_runtime curand cuda_cccl cuda_nvcc; do
    [ -d "$NV/$pkg/include" ] && cp -rf "$NV/$pkg/include/." "$SHIM/include/"
  done
  cp "$NV"/cuda_nvcc/bin/ptxas "$SHIM/bin/"; cp -r "$NV"/cuda_nvcc/nvvm/* "$SHIM/nvvm/"
  cp "$NV"/cuda_runtime/lib/* "$SHIM/lib64/"; echo "CUDA Version 12.9" > "$SHIM/version.txt"
fi
FLAGS=(-x cuda --cuda-path="$SHIM" -std=c++17 -I"$HERE/src" -I"$HERE/ref" -Wall -Wno-unknown-cuda-version)
fail=0
[ -f "$SHIM/bin/ptxas" ] || { echo "ERROR: CUDA shim setup failed"; exit 2; }
for f in $(find "$HERE" -path "$HERE/build" -prune -o -name '*.cu' -print | sort); do
  if clang++ "${FLAGS[@]}" --cuda-gpu-arch=sm_75 --cuda-device-only -S -o /dev/null "$f" \
     && clang++ "${FLAGS[@]}" --cuda-gpu-arch=sm_86 --cuda-device-only -S -o /dev/null "$f" \
     && clang++ "${FLAGS[@]}" --cuda-host-only -fsyntax-only "$f"; then
    echo "OK   ${f#$HERE/}"
  else
    echo "FAIL ${f#$HERE/}"; fail=1
  fi
done
exit $fail

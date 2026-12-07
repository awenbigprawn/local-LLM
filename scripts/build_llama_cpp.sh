#!/usr/bin/env bash
# Build llama.cpp with CUDA for the RTX A3000 (Ampere, compute capability 8.6).
# Uses all CPU cores by default; set JOBS=N to limit.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${SRC:-$ROOT/vendor/llama.cpp}"   # override to build another checkout
JOBS="${JOBS:-$(nproc)}"

# The llama.cpp commit this setup was tested with (2026-12-07; Qwen4 needs a build from
# December 2026 or later). Set LLAMA_CPP_COMMIT=master to build the newest code instead.
COMMIT="${LLAMA_CPP_COMMIT:-8387d233a5c1024f236c53ce6d9dea8087deb535}"

if [ ! -d "$SRC/.git" ]; then
    git init -q "$SRC"
    git -C "$SRC" remote add origin https://github.com/ggml-org/llama.cpp
fi
if [ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null)" != "$COMMIT" ]; then
    git -C "$SRC" fetch -q --depth 1 origin "$COMMIT"
    git -C "$SRC" checkout -q --detach FETCH_HEAD
fi
echo "llama.cpp at $(git -C "$SRC" log -1 --format='%h %cd' --date=short)"

# CUDA 12.0's nvcc does not accept gcc 13, so use gcc-12 as the host compiler.
cmake -S "$SRC" -B "$SRC/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=gcc-12 \
    -DCMAKE_CXX_COMPILER=g++-12 \
    -DCMAKE_CUDA_HOST_COMPILER=g++-12 \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF

nice -n 10 cmake --build "$SRC/build" --config Release -j "$JOBS" \
    --target llama-server llama-cli llama-mtmd-cli llama-bench

echo "Built binaries in $SRC/build/bin:"
ls "$SRC/build/bin"

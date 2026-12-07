#!/usr/bin/env bash
# Start an OpenAI-compatible API server + web chat UI at http://$HOST:$PORT
# Extra arguments are passed straight to llama-server, e.g. scripts/serve.sh --ctx-size 32768
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck source=../config.env
source config.env

BIN="vendor/llama.cpp/build/bin/llama-server"
[ -x "$BIN" ] || { echo "llama-server not found; run scripts/build_llama_cpp.sh first" >&2; exit 1; }
[ -f "$MODEL_FILE" ] || { echo "Model not found; run scripts/download_model.sh $MODEL first" >&2; exit 1; }

args=(
    --model "$MODEL_FILE"
    --alias "$MODEL_NAME"
    --host "$HOST" --port "$PORT"
    --ctx-size "$CTX_SIZE"
    --n-gpu-layers "$GPU_LAYERS"
    --threads "$THREADS" --threads-batch "$THREADS"
    --flash-attn on
    --jinja
    --reasoning "$REASONING"
    --temp "$TEMP" --top-p "$TOP_P" --top-k "$TOP_K" --min-p "$MIN_P"
    --presence-penalty "$PRESENCE_PENALTY"
    "${MODEL_ARGS[@]}"
)
[ -n "${MMPROJ_FILE:-}" ] && [ -f "$MMPROJ_FILE" ] && args+=(--mmproj "$MMPROJ_FILE")

exec "$BIN" "${args[@]}" "$@"

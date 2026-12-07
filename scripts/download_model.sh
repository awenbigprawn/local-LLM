#!/usr/bin/env bash
# Download GGUF weights (and the vision projector) from Hugging Face, pinned to a fixed
# repo revision and checked against known SHA256 sums, so a fresh clone gets the exact
# files this setup was tested with.
# Usage: scripts/download_model.sh [MODEL] [QUANT]
#   scripts/download_model.sh                      Qwen3.5-9B, Q6_K (~8 GB)
#   scripts/download_model.sh qwen4-35b-a3b        Qwen4-35B-A3B, UD-Q4_K_XL (~37 GB)
#   scripts/download_model.sh qwen3.5-9b Q8_0      another quant (no checksum on record)
# Safe to rerun: partial downloads resume, finished files are only re-checked.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${1:-qwen3.5-9b}"

# Known-good files (sha256 from the Hugging Face API at the pinned revision).
declare -A SHA256=(
    [Qwen3.5-9B-Q6_K.gguf]=91898433cf5ce0a8f45516a4cc3e9343b6e01d052d01f684309098c66a326c59
    [qwen3.5-9b/mmproj-F16.gguf]=f70dc3509053962b0d0d3ee8a7eacebf5d60aa560cad78254ae8698516ae029f
    [Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf]=c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8
    [Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf]=419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
    [qwen4-35b-a3b/mmproj-F16.gguf]=3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6
)

case "$MODEL" in
    qwen3.5-9b)
        REPO="unsloth/Qwen3.5-9B-GGUF"
        REVISION=3885219b6810b007914f3a7950a8d1b469d598a5   # main on 2026-12-07
        QUANT="${2:-Q6_K}"
        FILES=("Qwen3.5-9B-$QUANT.gguf" "mmproj-F16.gguf")
        ;;
    qwen4-35b-a3b)
        # Unsloth splits every quant into 2 shards; the last one is the n-gram
        # embedding table ("engram"), which llama.cpp reads from disk on demand.
        REPO="unsloth/Qwen4-35B-A3B-GGUF"
        REVISION=85a51187d937d87d799be9a10fa30732ee31432c   # main on 2026-12-07
        QUANT="${2:-UD-Q4_K_XL}"
        FILES=("$QUANT/Qwen4-35B-A3B-$QUANT-00001-of-00002.gguf"
               "$QUANT/Qwen4-35B-A3B-$QUANT-00002-of-00002.gguf"
               "mmproj-F16.gguf")
        ;;
    *) echo "unknown model '$MODEL' (qwen3.5-9b | qwen4-35b-a3b)" >&2; exit 1 ;;
esac

DEST="$ROOT/models/$MODEL"
BASE="https://huggingface.co/$REPO/resolve/$REVISION"
mkdir -p "$DEST"

for file in "${FILES[@]}"; do
    name="$(basename "$file")"
    want="${SHA256[$name]:-${SHA256[$MODEL/$name]:-}}"
    echo ">> $name"
    # -C - resumes a partial download (and does nothing for a complete one).
    curl -fL --retry 5 -C - -o "$DEST/$name" "$BASE/$file?download=true"
    if [ -n "$want" ]; then
        echo "   checking sha256 ..."
        echo "$want  $DEST/$name" | sha256sum -c --quiet - \
            || { echo "checksum mismatch for $name: delete it and rerun" >&2; exit 1; }
    else
        echo "   (no checksum on record for this quant; not verified)"
    fi
done

echo "Done. Files in $DEST:"
ls -lh "$DEST"

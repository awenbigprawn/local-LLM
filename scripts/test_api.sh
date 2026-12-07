#!/usr/bin/env bash
# Send one chat request to the running server (start it with scripts/serve.sh).
# Usage: scripts/test_api.sh ["your prompt"]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=../config.env
source "$ROOT/config.env"

PROMPT="${1:-用一句话介绍你自己。}"

payload=$(python3 -c 'import json,sys; print(json.dumps({
    "messages": [{"role": "user", "content": sys.argv[1]}],
    "chat_template_kwargs": {"enable_thinking": False},
}))' "$PROMPT")

curl -s "http://$HOST:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "$payload" \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); print(r["choices"][0]["message"]["content"]); print("\n[tokens]", r.get("usage"), "\n[speed]", r.get("timings", {}).get("predicted_per_second"), "tok/s")'

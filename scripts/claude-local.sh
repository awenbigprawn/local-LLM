#!/usr/bin/env bash
# Claude Code's terminal UI, driven by the local Qwen model instead of Anthropic's.
#
# Isolated from your normal `claude`: its own config dir (services/claude-code/:
# settings, login state, history, transcripts), no plugins/hooks/CLAUDE.md/auto-memory
# from ~/.claude, and every request goes to llama-server on this machine. Telemetry,
# error reporting and auto-update are off.
#
# Usage: scripts/claude-local.sh [--readonly] [any claude options...]
#   Runs in the directory you call it from. Tools: Read, Bash, Edit (Claude Code asks
#   before every command or file change) plus the PDF and web tools of chat.sh.
#   --readonly leaves only Read and the PDF/web tools.
#   /model switches between the downloaded models of config.env's MODELS (the server runs
#   in router mode; a switch takes ~5-20 s). It starts with config.env's MODEL.
set -euo pipefail

CALLER_DIR="$PWD"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck source=../config.env
source config.env
# shellcheck source=services.sh
source scripts/services.sh

command -v claude >/dev/null || { echo "claude (Claude Code) is not installed" >&2; exit 1; }

builtin_tools="Bash,Read,Edit"  # the --bare tool set: small prompt, suits a small local model
passthrough=()
for a in "$@"; do
    if [ "$a" = --readonly ]; then builtin_tools="Read"; else passthrough+=("$a"); fi
done

ensure_llama_server --router
if ! curl -sf "$URL/v1/models" | grep -q '"status"'; then
    echo "Note: a single-model llama-server is already running on $URL; /model can't switch." >&2
    echo "      Stop it (pkill -x llama-server) and start claude-local.sh again to get /model." >&2
fi
web=off
[ "${WEB_MODE:-ask}" != off ] && ensure_searxng && web=on

# --- isolated Claude Code config
CONF="$ROOT/services/claude-code"
mkdir -p "$CONF"

# The /model list: every downloaded model, as "name<TAB>description" lines.
picker=$(for m in "${MODELS[@]}"; do
    (MODEL="$m"; source config.env; if [ -f "$MODEL_FILE" ]; then printf '%s\t%s\n' "$MODEL_NAME" "$MODEL_DESC"; fi)
done)

# Skip the first-run screens, and accept the dummy API key without asking.
# Write mcp.json: the PDF library and web tools (scripts/mcp_server.py).
# Write launch-settings.json for --settings: no auto/bypass permission modes, the /model list.
mapfile -t lib_args < <(library_args)
.venv/bin/python - "$CONF" "$ROOT" "$URL" "$web" "$SEARXNG_URL" "$picker" "${lib_args[@]}" <<'EOF'
import json, os, sys
conf, root, url, web, searxng, picker, *libs = sys.argv[1:]
state_file = f"{conf}/.claude.json"
state = json.load(open(state_file)) if os.path.exists(state_file) else {"theme": "dark"}
state["hasCompletedOnboarding"] = True
keys = state.setdefault("customApiKeyResponses", {"approved": [], "rejected": []})
keys["approved"] = sorted(set(keys.get("approved", [])) | {"local"})
keys["rejected"] = [k for k in keys.get("rejected", []) if k != "local"]
json.dump(state, open(state_file, "w"), indent=2)

out = f"{conf}/mcp.json"
args = [f"{root}/scripts/mcp_server.py", "--url", url, "--web", web, "--searxng", searxng]
for i in range(1, len(libs), 2):  # ["--library", dir, ...]; relative dirs are relative to the workspace
    args += ["--library", libs[i] if libs[i].startswith("/") else f"{root}/{libs[i]}"]
json.dump({"mcpServers": {"local": {"command": f"{root}/.venv/bin/python", "args": args}}},
          open(out, "w"), indent=2)

rows = [line.split("\t", 1) for line in picker.splitlines() if line]
json.dump({
    "disableAutoMode": "disable",
    "permissions": {"disableAutoMode": "disable", "disableBypassPermissionsMode": "disable"},
    "modelPicker": {"replaceBuiltInOptions": True,
                    "options": [{"model": n, "label": n, "description": d} for n, d in rows]},
}, open(f"{conf}/launch-settings.json", "w"), ensure_ascii=False, indent=2)
EOF

# PDF tools are read-only: no confirmation. Web tools: confirm each call unless WEB_MODE=on.
allowed="mcp__local__list_pdfs,mcp__local__open_pdf,mcp__local__list_sections,mcp__local__search_book,mcp__local__read_pages,mcp__local__read_section"
[ "${WEB_MODE:-ask}" = on ] && allowed+=",mcp__local__web_search,mcp__local__fetch_page"

# Start from a clean slate: no Anthropic credentials/providers, and nothing inherited
# from a Claude Code session this may have been launched from.
for v in $(compgen -e); do
    case "$v" in ANTHROPIC_* | CLAUDE_* | CLAUDECODE) unset "$v" ;; esac
done
export CLAUDE_CONFIG_DIR="$CONF"
export ANTHROPIC_BASE_URL="$URL"
export ANTHROPIC_API_KEY="local"            # llama-server doesn't check it
# Start on config.env's MODEL; /model offers the others (launch-settings.json). Every alias
# Claude Code might fall back on, background requests included, points at a model we serve.
export ANTHROPIC_MODEL="$MODEL_NAME" CLAUDE_CODE_ALLOW_OTHER_MODELS=1
export ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL_NAME" ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL_NAME"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$MODEL_NAME" ANTHROPIC_DEFAULT_FABLE_MODEL="$MODEL_NAME"
export ANTHROPIC_SMALL_FAST_MODEL="$MODEL_NAME" CLAUDE_CODE_SUBAGENT_MODEL="$MODEL_NAME"
export CLAUDE_CODE_MAX_CONTEXT_TOKENS="$CTX_SIZE"
export CLAUDE_CODE_MAX_OUTPUT_TOKENS=16384
export CLAUDE_CODE_ATTRIBUTION_HEADER=0     # keeps the prompt identical between turns -> cache hits
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 DISABLE_TELEMETRY=1 DISABLE_ERROR_REPORTING=1
export DISABLE_AUTOUPDATER=1 CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY=1
export CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL=1  # else it clones the plugin catalog from GitHub
export CLAUDE_CODE_DISABLE_TERMINAL_TITLE=1

cd "$CALLER_DIR"
claude --bare \
    --permission-mode default \
    --settings "$CONF/launch-settings.json" \
    --setting-sources project,local \
    --strict-mcp-config --mcp-config "$CONF/mcp.json" \
    --tools "$builtin_tools" \
    --allowedTools "$allowed" \
    --append-system-prompt "你是在用户电脑上通过 llama.cpp 本地运行的 Qwen 模型（不是 Claude），用户可以用 /model 在几个本地模型之间切换。用户用中文提问时用中文回答。" \
    "${passthrough[@]}"

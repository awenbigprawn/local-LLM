#!/usr/bin/env bash
# Interactive terminal chat. Starts llama-server (and, if web search is enabled,
# the local SearXNG container) when they are not already running, and stops
# whatever it started again on exit.
# Usage: scripts/chat.sh [--think off] [--tools off] [--web on|off]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck source=../config.env
source config.env
# shellcheck source=services.sh
source scripts/services.sh

PY=".venv/bin/python"
[ -x "$PY" ] || { echo "Missing .venv; run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2; exit 1; }

ensure_llama_server

web_mode="${WEB_MODE:-ask}"
for ((i = 1; i <= $#; i++)); do  # a --web flag on the command line wins over config.env
    [ "${!i}" = "--web" ] && { j=$((i + 1)); web_mode="${!j:-$web_mode}"; }
done
[ "$web_mode" != off ] && { ensure_searxng || true; }

think="$([ "$REASONING" = off ] && echo off || echo on)"
mapfile -t lib_args < <(library_args)

"$PY" scripts/chat.py --url "$URL" --think "$think" "${lib_args[@]}" \
    --web "$web_mode" --searxng "$SEARXNG_URL" "$@"

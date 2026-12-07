#!/usr/bin/env bash
# Local SearXNG meta-search engine (Docker) used by the model's web_search tool.
# It queries Google, Bing, DuckDuckGo, Brave, Wikipedia... and merges the results.
# Listens on 127.0.0.1 only.
# Usage: scripts/searxng.sh start | stop | status
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck source=../config.env
source config.env

NAME=local-llm-searxng
# Pinned image (tested 2026-12-07, SearXNG 2026.11.23-a7163d091). Use :latest for the newest.
IMAGE=docker.io/searxng/searxng@sha256:a7fc607aa6723f5a8982105bcc5ffba4d1b9fc7c6922a31a88d6e4cba49ef12a
PORT="${SEARXNG_PORT:-8888}"
CONF_DIR="$ROOT/services/searxng"

write_settings() {
    mkdir -p "$CONF_DIR"
    [ -f "$CONF_DIR/settings.yml" ] && return
    # Generated once; the secret key is random per machine.
    cat > "$CONF_DIR/settings.yml" <<EOF
use_default_settings: true
general:
  instance_name: "local-llm"
search:
  safe_search: 0
  formats: [html, json]   # json is what the chat client uses
server:
  secret_key: "$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')"
  limiter: false          # single local user, no bot protection needed
  image_proxy: false
  public_instance: false
EOF
}

case "${1:-status}" in
    start)
        write_settings
        if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
            echo "SearXNG already running on http://127.0.0.1:$PORT"
            exit 0
        fi
        docker rm -f "$NAME" >/dev/null 2>&1 || true
        docker run -d --name "$NAME" \
            -p "127.0.0.1:$PORT:8080" \
            -v "$CONF_DIR:/etc/searxng" \
            "$IMAGE" >/dev/null
        for _ in $(seq 60); do
            curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null && break
            sleep 0.5
        done
        curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null \
            || { echo "SearXNG did not come up; see: docker logs $NAME" >&2; exit 1; }
        echo "SearXNG running on http://127.0.0.1:$PORT"
        ;;
    stop)
        docker rm -f "$NAME" >/dev/null 2>&1 && echo "SearXNG stopped" || echo "SearXNG was not running"
        ;;
    status)
        if curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null; then
            echo "running on http://127.0.0.1:$PORT"
        else
            echo "not running"
            exit 1
        fi
        ;;
    *)
        echo "usage: $0 start|stop|status" >&2
        exit 2
        ;;
esac

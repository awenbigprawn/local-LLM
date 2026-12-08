# Shared by chat.sh and claude-local.sh (sourced, not run): start llama-server and
# SearXNG when they are not running, and stop on exit only what was started here.
# Expects config.env to be sourced and the current directory to be the workspace.

SVC_ROOT="$PWD"  # absolute, so stop_services still works after a cd
URL="http://$HOST:$PORT"
SEARXNG_URL="http://127.0.0.1:${SEARXNG_PORT:-8888}"
SERVER_PID=""
STARTED_SEARXNG=""

stop_services() {
    [ -n "$SERVER_PID" ] && { kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null || true; }
    [ -n "$STARTED_SEARXNG" ] && "$SVC_ROOT/scripts/searxng.sh" stop >/dev/null
    return 0
}
trap stop_services EXIT

# Arguments go to serve.sh (claude-local.sh passes --router). A server that is already
# running is used as it is.
ensure_llama_server() {
    curl -sf "$URL/health" >/dev/null && return
    echo "Starting llama-server (log: logs/server.log) ..."
    "$SVC_ROOT/scripts/serve.sh" "$@" >"$SVC_ROOT/logs/server.log" 2>&1 &
    SERVER_PID=$!
    until curl -sf "$URL/health" >/dev/null; do
        kill -0 "$SERVER_PID" 2>/dev/null || { echo "Server failed to start; see logs/server.log" >&2; exit 1; }
        sleep 0.5
    done
}

# Returns non-zero if web search can't be used.
ensure_searxng() {
    curl -sf "$SEARXNG_URL/healthz" >/dev/null && return
    echo "Starting SearXNG for web search ..."
    if "$SVC_ROOT/scripts/searxng.sh" start >/dev/null; then
        STARTED_SEARXNG=1
    else
        echo "SearXNG failed to start; web search disabled (see: docker logs local-llm-searxng)" >&2
        return 1
    fi
}

# Print the --library arguments for LIBRARY_DIRS (':'-separated), one per line.
library_args() {
    local d dirs
    IFS=':' read -ra dirs <<< "${LIBRARY_DIRS:-}"
    for d in "${dirs[@]}"; do [ -n "$d" ] && printf '%s\n' --library "$d"; done
    return 0
}

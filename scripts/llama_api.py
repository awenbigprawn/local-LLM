"""Which model to name in requests to llama-server.

scripts/serve.sh runs either one model, or (--router, used by claude-local.sh for /model)
several behind one URL. A router rejects requests that don't say which model they are for,
so every script names the one that is loaded right now: when the user switches models (/model
in Claude Code), the scripts follow instead of switching back.
"""

import json
import time
import urllib.parse
import urllib.request

_RANK = {"loaded": 0, "loading": 1}  # anything else (unloaded, ...) after these
_cache = {}  # url -> (time, model id); a few seconds, so token counting etc. doesn't ask every time


def server_model(url):
    """Id of the model the server at url runs (the loaded one, for a router).

    Raises urllib.error.URLError / OSError when no server is reachable."""
    hit = _cache.get(url)
    if hit and time.monotonic() - hit[0] < 2:
        return hit[1]
    with urllib.request.urlopen(f"{url}/v1/models", timeout=10) as r:
        models = json.load(r)["data"]
    models.sort(key=lambda m: _RANK.get((m.get("status") or {}).get("value", "loaded"), 2))
    _cache[url] = (time.monotonic(), models[0]["id"])
    return models[0]["id"]


def props_url(url):
    """GET /props of that model (a router answers /props without ?model= about itself)."""
    return f"{url}/props?model={urllib.parse.quote(server_model(url), safe='')}"

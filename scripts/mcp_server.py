"""MCP server (stdio) exposing the PDF library and web tools to Claude Code.

scripts/claude-local.sh starts Claude Code against the local model and plugs this in,
so the same tools as scripts/chat.sh are available there (as mcp__local__<name>).
Minimal MCP implementation (JSON-RPC 2.0, one message per line); no extra packages.
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

PROTOCOL_VERSION = "2025-06-18"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server (for OCR of scanned pages)")
    ap.add_argument("--library", action="append", default=[], help="PDF folder the model may read (repeatable)")
    ap.add_argument("--chapter-tokens", type=int, default=12000)
    ap.add_argument("--web", choices=["on", "off"], default="on")
    ap.add_argument("--searxng", default="http://127.0.0.1:8888")
    args = ap.parse_args()

    # stdout carries the protocol. Point fd 1 at stderr so that any print() -- here, in
    # pdf2md, or in its worker processes -- can't corrupt it.
    proto = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    import library
    import web

    log = lambda msg: print(msg, file=sys.stderr, flush=True)
    lib = library.Library(args.library, args.url, args.chapter_tokens, log=log)
    handlers = {t["function"]["name"]: lib.call for t in library.TOOLS}
    specs = list(library.TOOLS)
    instructions = [lib.system_prompt().replace("当前没有打开的书。", "").strip()]
    if args.web == "on":
        w = web.Web(args.searxng)
        handlers.update({t["function"]["name"]: w.call for t in web.TOOLS})
        specs += web.TOOLS
        instructions.append(web.SYSTEM_PROMPT)
    instructions.append("读 PDF 请用这里的工具，不要用 Read 直接读 PDF 文件。")

    tools = [{"name": s["function"]["name"], "description": s["function"]["description"],
              "inputSchema": s["function"]["parameters"]} for s in specs]
    # Claude Code moves tool results over ~50K characters to a file and shows the model only
    # a 2 KB preview. A chapter is longer than that, so raise the limit for the reading tools
    # (their size is already bounded: chapter_tokens, MAX_READ_PAGES, web.PAGE_CHARS).
    for t in tools:
        if t["name"] in ("read_section", "read_pages", "fetch_page"):
            t["_meta"] = {"anthropic/maxResultSizeChars": 200_000}

    def reply(mid, result=None, error=None):
        msg = {"jsonrpc": "2.0", "id": mid}
        msg.update({"error": error} if error else {"result": result})
        proto.write(json.dumps(msg, ensure_ascii=False) + "\n")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            reply(None, error={"code": -32700, "message": "parse error"})
            continue
        method, mid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if mid is None:  # notification (initialized, cancelled, ...): nothing to answer
            continue
        if method == "initialize":
            reply(mid, {"protocolVersion": params.get("protocolVersion", PROTOCOL_VERSION),
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "local-llm-tools", "version": "1.0"},
                        "instructions": "\n\n".join(instructions)})
        elif method == "ping":
            reply(mid, {})
        elif method == "tools/list":
            reply(mid, {"tools": tools})
        elif method == "tools/call":
            name = params.get("name")
            if name not in handlers:
                reply(mid, error={"code": -32602, "message": f"unknown tool {name}"})
                continue
            text, _label = handlers[name](name, params.get("arguments") or {})
            reply(mid, {"content": [{"type": "text", "text": text}],
                        "isError": text.startswith("错误：")})
        else:
            reply(mid, error={"code": -32601, "message": f"method not found: {method}"})


if __name__ == "__main__":
    main()

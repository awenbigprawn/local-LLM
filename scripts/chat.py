"""Terminal chat client for the local llama-server (OpenAI-compatible API).

Uses prompt_toolkit for input, so editing wrapped lines of Chinese text works
correctly. Run it through scripts/chat.sh, which starts the server if needed.

PDFs can reach the model two ways:
  * by hand: /pdf attaches a short PDF, or splits a long one into chapters that
    you load with /read and /next;
  * by the model itself: with tools on (default), it can list, open, search and read
    PDFs in the library folders (LIBRARY_DIRS in config.env). See library.py.
When the context fills up, the oldest document text is dropped first, while the
conversation about it is kept.
"""

import argparse
import datetime
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, PathCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings

import library
import web
from llama_api import props_url, server_model
from library import Library, short_path
from web import Web

DIM, CYAN, YELLOW, RESET = "\033[2m", "\033[36m", "\033[33m", "\033[0m"
HELP = """\
Enter 发送 · Alt+Enter 换行 · Ctrl+C 打断生成
/pdf <文件> [页码]   读取 PDF（Tab 补全路径）；太长的 PDF 会自动按章节拆分
/toc                 显示章节列表
/read <序号> [问题]  载入某一部分；/next [问题] 载入下一部分（不写问题直接回车 = 讲解这部分）
/tools on|off        模型自己查阅资料库 PDF 的能力（默认开）
/web ask|on|off      联网搜索：ask = 每次先问你（默认），on = 不再询问，off = 关闭
/clear 清空对话 · /think on|off 思考开关 · /system <文字> 系统提示 · /exit 退出"""

ANSWER_RESERVE = 8192  # tokens kept free for the reply (thinking can be long)
MAX_TOOL_ROUNDS = 10  # tool calls the model may chain before it must answer
DEFAULT_QUESTION = "请详细讲解这部分内容：先概括主旨，再逐条解释关键概念和要点。"
PAGES_RE = re.compile(r"^[\d,，\-]+$")


def say(msg):
    print(f"{DIM}{msg}{RESET}")


# ---------------------------------------------------------------- server API

def api(url, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"{url}{path}", data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def count_tokens(url, text):
    if not text:
        return 0
    return len(api(url, "/tokenize", {"content": text, "model": server_model(url)})["tokens"])


def stream_chat(url, messages, thinking, tools=None):
    """POST a streaming chat request. Yields ('reasoning'|'content', text),
    ('tool_call', partial-call-dict) and finally ('timings', dict)."""
    body = {
        "model": server_model(url),
        "messages": messages,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("timings"):
                yield "timings", chunk["timings"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("reasoning_content"):
                    yield "reasoning", delta["reasoning_content"]
                if delta.get("content"):
                    yield "content", delta["content"]
                for call in delta.get("tool_calls") or []:
                    yield "tool_call", call


# ---------------------------------------------------------------- input

def parse_pdf_arg(arg):
    """'/pdf ~/a b.pdf 1-3' -> (Path('~/a b.pdf'), '1-3'). Paths may contain spaces or be
    quoted (drag-and-drop into the terminal adds quotes)."""
    arg = arg.strip()
    head, _, last = arg.rpartition(" ")
    candidates = [(arg, None)] + ([(head, last)] if head and PAGES_RE.match(last) else [])
    for raw, pages in candidates:
        path = Path(os.path.expanduser(raw.strip().strip("'\"")))
        if path.is_file():
            return path, pages
    raise FileNotFoundError(f"找不到文件：{arg}")


class PdfPathCompleter(Completer):
    """Tab-complete file paths after '/pdf ' (directories and .pdf files only)."""

    def __init__(self):
        self.paths = PathCompleter(
            expanduser=True,
            file_filter=lambda p: os.path.isdir(p) or p.lower().endswith(".pdf"),
        )

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if text.startswith("/pdf "):
            sub = text[5:].lstrip().strip("'\"")
            yield from self.paths.get_completions(Document(sub, len(sub)), complete_event)


def build_session(history_file):
    kb = KeyBindings()

    @kb.add("enter")
    def _(event):
        event.current_buffer.validate_and_handle()

    @kb.add("escape", "enter")
    def _(event):
        event.current_buffer.insert_text("\n")

    return PromptSession(
        history=FileHistory(str(history_file)),
        key_bindings=kb,
        completer=PdfPathCompleter(),
        complete_while_typing=False,
        multiline=True,
        prompt_continuation="  ",
    )


# ---------------------------------------------------------------- chat state

class Chat:
    def __init__(self, url, thinking, library_dirs=(), tools=True, web_mode="ask",
                 searxng_url="http://127.0.0.1:8888"):
        self.url = url
        self.thinking = thinking
        self.tools_on = tools
        self.web_mode = web_mode  # ask | on | off
        self.web = Web(searxng_url)
        self.system_prompt = None  # the user's own, from /system
        # Messages are stored with extra bookkeeping keys:
        #   doc / doc_label  large document text (user attachment or tool result) that may be
        #                    dropped later; the label stays so the model knows what was there
        #   ntok             cached token count of the rendered message
        self.messages = []
        self.pending = []  # [(label, text)] documents to send with the next user message
        self.pos = None  # 0-based index of the last section loaded by hand
        with urllib.request.urlopen(props_url(url), timeout=10) as r:
            props = json.load(r)
        self.n_ctx = props.get("default_generation_settings", {}).get("n_ctx") or props.get("n_ctx")
        self.model_name = server_model(url)
        # Size of one chapter file: ~40% of the usable context, so the current part, part of
        # the previous one and the discussion fit together. 64K context -> 20K per part.
        self.chapter_tokens = min(20000, int((self.n_ctx - ANSWER_RESERVE) * 0.4))
        self.library = Library(library_dirs, url, self.chapter_tokens, log=say)
        self._tools_tokens = {}  # tool-name tuple -> token count of their JSON schemas
        if self.web_mode != "off" and not self.web.available():
            say("联网搜索不可用：SearXNG 没有运行（scripts/searxng.sh start）")
            self.web_mode = "off"

    # ----- tools

    def tool_specs(self):
        specs = list(library.TOOLS) if self.tools_on else []
        if self.web_mode != "off":
            specs += web.TOOLS
        return specs

    def tool_owner(self, name):
        if name in {t["function"]["name"] for t in web.TOOLS}:
            return self.web
        return self.library

    @property
    def book(self):
        return self.library.book

    # ----- context accounting

    @staticmethod
    def to_api(m):
        """Stored message -> the dict sent to the server."""
        if m["role"] == "tool":
            content = m["doc"] if m["doc"] is not None else (
                f"[此工具结果（{m['doc_label']}）已移出上下文以节省空间；需要时可再次调用工具]")
            return {"role": "tool", "tool_call_id": m["tool_call_id"], "content": content}
        if m["role"] == "assistant":
            out = {"role": "assistant", "content": m["content"]}
            if m.get("tool_calls"):
                out["tool_calls"] = m["tool_calls"]
            if m.get("reasoning_content"):
                out["reasoning_content"] = m["reasoning_content"]
            return out
        content = m["content"]
        if m.get("doc_label"):
            doc = m["doc"] or f"[{m['doc_label']} 的原文已移出上下文以节省空间，之前关于它的讨论仍保留]"
            content = f"{doc}\n\n{content}"
        return {"role": "user", "content": content}

    def tokens(self, m):
        if m.get("ntok") is None:
            api_m = self.to_api(m)
            text = api_m["content"] + json.dumps(api_m.get("tool_calls", ""), ensure_ascii=False)
            m["ntok"] = count_tokens(self.url, text) + 8  # + chat-template overhead
        return m["ntok"]

    def system_text(self):
        today = datetime.date.today()
        parts = [f"今天是 {today.isoformat()}（星期{'一二三四五六日'[today.weekday()]}）。"]
        if self.tools_on:
            parts.append(self.library.system_prompt())
        if self.web_mode != "off":
            parts.append(web.SYSTEM_PROMPT)
        if self.system_prompt:
            parts.append(self.system_prompt)
        return "\n\n".join(parts)

    def budget(self):
        specs = self.tool_specs()
        key = tuple(t["function"]["name"] for t in specs)
        if key not in self._tools_tokens:
            self._tools_tokens[key] = count_tokens(self.url, json.dumps(specs, ensure_ascii=False)) if specs else 0
        tools = self._tools_tokens[key]
        return self.n_ctx - ANSWER_RESERVE - count_tokens(self.url, self.system_text()) - tools

    def total(self):
        return sum(self.tokens(m) for m in self.messages)

    def used(self):
        return self.total() + sum(count_tokens(self.url, t) for _, t in self.pending)

    def make_room(self, needed=0):
        """Drop the oldest document text, then the oldest turns, until the conversation
        plus `needed` tokens fits. Nothing since the latest user message is touched.
        Returns False if it still doesn't fit."""
        budget = self.budget() - needed
        total = self.total()
        last_user = max((i for i, m in enumerate(self.messages) if m["role"] == "user"), default=0)
        dropped_docs = []
        for m in self.messages[:last_user]:
            if total <= budget:
                break
            if m.get("doc") and m.get("droppable", True):
                total -= self.tokens(m)
                m["doc"], m["ntok"] = None, None
                total += self.tokens(m)
                dropped_docs.append(m["doc_label"])
        # Then whole turns, oldest first. Cut only right before a user message, so a
        # tool call is never separated from its result.
        dropped_turns = 0
        while total > budget:
            users = [i for i, m in enumerate(self.messages) if m["role"] == "user"]
            if len(users) < 2:
                break
            cut = users[1]
            total -= sum(self.tokens(m) for m in self.messages[:cut])
            del self.messages[:cut]
            dropped_turns += cut
        if dropped_docs:
            say(f"上下文快满了，已移出较早的原文：{'、'.join(dropped_docs)}（相关问答保留）")
        if dropped_turns:
            say(f"已移出最早的 {dropped_turns} 条对话")
        return total <= budget

    # ----- documents, by hand

    def attach(self, label, text):
        tokens = count_tokens(self.url, text)
        if tokens > self.budget():
            say(f"这部分约 {tokens:,} tokens，超过上下文可用空间（{self.budget():,}）。"
                f"请指定更少的页码，或用 pdf2md.py --split --max-tokens 拆得更细")
            return False
        self.pending.append((label, f'<document source="{label}">\n{text}</document>'))
        say(f"已载入 {label}，约 {tokens:,} tokens")
        return True

    def cmd_pdf(self, arg):
        import pdf2md  # imported lazily: pymupdf is slow to load

        path, pages = parse_pdf_arg(arg)
        book_dir = pdf2md.book_dir(path)
        if not pages:
            cached = pdf2md.load_book(book_dir, path, self.chapter_tokens)
            if cached:
                say(f"使用已拆分的章节：{book_dir}")
                return self.open_book(cached)

        say(f"正在转换 {path.name} ...")
        md, info = pdf2md.convert(path, pages, ocr_url=self.url, log=say)
        tokens = count_tokens(self.url, md)
        fits = tokens <= self.budget() - self.used()
        say(f"第 {info['pages']} 页（共 {info['page_count']} 页），约 {tokens:,} tokens")

        if not pages and not fits:
            say(f"太长了，按章节拆分到 {book_dir} ...")
            index = pdf2md.split_book(path, book_dir, self.chapter_tokens, ocr_url=self.url, log=say,
                                      page_texts=info["page_texts"])
            return self.open_book(index)

        md_path = path.with_suffix(".md") if not pages else path.with_name(f"{path.stem}_p{info['pages']}.md")
        try:
            md_path.write_text(md, encoding="utf-8")
            say(f"已保存 {md_path}")
        except OSError as e:
            say(f"无法保存 .md：{e}")
        if not fits:
            say(f"超出剩余上下文（约 {max(self.budget() - self.used(), 0):,} tokens），请指定更少的页码或先 /clear")
            return None
        label = f"《{info['file']}》第 {info['pages']} 页"
        if self.attach(label, md):
            say("请输入问题（直接回车 = 讲解全文）")

    def open_book(self, index):
        self.library.set_book(index)
        self.pos = None
        self.cmd_toc()
        say("用 /read <序号> 载入某一部分，或 /next 从头开始；也可以直接提问，模型会自己查书")

    def cmd_toc(self):
        if not self.book:
            return say("还没有打开拆分过的 PDF，先用 /pdf <文件>")
        b = self.book
        source = {"bookmarks": "", "headings": "（无书签，章节按正文标题识别）"}.get(
            b.get("toc_source"), "（无书签，按页数切分）")
        say(f"《{b['pdf']}》共 {b['page_count']} 页，{len(b['sections'])} 个部分{source}，文件在 {b['dir']}")
        for i, s in enumerate(b["sections"]):
            mark = "▶" if i == self.pos else " "
            say(f"{mark}{i + 1:>3}. {s['title']}  [第 {s['pages']} 页 · 约 {s['tokens']:,} tokens]")

    def cmd_read(self, i):
        """Load section i (0-based) of the open book. Returns True if loaded."""
        if not self.book:
            say("还没有打开拆分过的 PDF，先用 /pdf <文件>")
            return False
        sections = self.book["sections"]
        if not 0 <= i < len(sections):
            say(f"没有第 {i + 1} 部分（共 {len(sections)} 部分）")
            return False
        s = sections[i]
        text = (Path(self.book["dir"]) / s["file"]).read_text("utf-8")
        label = f"《{self.book['pdf']}》第 {i + 1}/{len(sections)} 部分「{s['title']}」（第 {s['pages']} 页）"
        if not self.attach(label, text):
            return False
        self.pos = i
        return True

    # ----- talking

    def run_tool(self, call):
        name = call["function"]["name"]
        args = call["function"].get("arguments") or "{}"
        try:
            shown = ", ".join(f"{k}={v!r}" for k, v in json.loads(args).items())
        except (json.JSONDecodeError, AttributeError):
            shown = args
        print(f"{YELLOW}[调用 {name}({shown})]{RESET}")
        owner = self.tool_owner(name)
        if owner is self.web and not self.approve_web(name, args):
            text, label = "用户拒绝了这次联网请求。请不联网回答，或说明需要联网才能回答。", None
        else:
            text, label = owner.call(name, args)
        tokens = count_tokens(self.url, text)
        if not self.make_room(tokens + 16):
            text = (f"错误：结果约 {tokens:,} tokens，上下文放不下（可用约 {max(self.budget() - self.total(), 0):,}）。"
                    "请改用 read_pages 读更少的页，或用 search_book 先定位。")
            label, tokens = None, count_tokens(self.url, text)
        first_line = text.split("\n", 1)[0][:80]
        say(f"  → {first_line}{'…' if len(text) > len(first_line) else ''}（{tokens:,} tokens）")
        # Only large reads are droppable; small results (lists, search hits) stay.
        self.messages.append({"role": "tool", "tool_call_id": call["id"], "doc": text,
                              "doc_label": label or name, "droppable": bool(label), "ntok": None})

    def approve_web(self, name, args):
        """In 'ask' mode, show the exact query / URL and let the user decide."""
        if self.web_mode == "on":
            return True
        try:
            a = json.loads(args)
            what = f"搜索：{a.get('query')}" if name == "web_search" else f"打开网页：{a.get('url')}"
        except (json.JSONDecodeError, AttributeError):
            what = f"{name}({args})"
        while True:
            try:
                ans = input(f"{YELLOW}  模型想联网 → {what}\n  允许吗？[y]允许 [n]拒绝 [a]本次都允许 > {RESET}").strip().lower()
            except (EOFError, KeyboardInterrupt):
                ans = "n"
            if ans in ("y", "yes", "", "是"):
                return True
            if ans in ("n", "no", "否"):
                return False
            if ans == "a":
                self.web_mode = "on"
                say("本次会话中的联网请求将不再询问（/web ask 可恢复询问）")
                return True

    def complete(self):
        """One model call: stream the output. Returns (answer, reasoning, tool_calls), or None on error."""
        system = self.system_text()
        request = ([{"role": "system", "content": system}] if system else [])
        request += [self.to_api(m) for m in self.messages]
        answer, reasoning, calls, mode, timings = [], [], {}, None, {}
        try:
            for kind, value in stream_chat(self.url, request, self.thinking, self.tool_specs() or None):
                if kind == "timings":
                    timings = value
                    continue
                if kind == "tool_call":
                    c = calls.setdefault(value.get("index", 0), {"id": "", "type": "function",
                                                                "function": {"name": "", "arguments": ""}})
                    c["id"] = value.get("id") or c["id"]
                    fn = value.get("function") or {}
                    c["function"]["name"] += fn.get("name") or ""
                    c["function"]["arguments"] += fn.get("arguments") or ""
                    continue
                if kind != mode:  # switch between thinking and answer sections
                    if kind == "reasoning":
                        print(f"{DIM}[思考]\n", end="")
                    else:
                        print(f"{RESET}\n" if mode == "reasoning" else "", end="")
                        print(CYAN, end="")
                    mode = kind
                (answer if kind == "content" else reasoning).append(value)
                print(value, end="", flush=True)
        except KeyboardInterrupt:
            print(f"{RESET}\n{DIM}[已中断]{RESET}")
            return "".join(answer), "".join(reasoning), []
        except urllib.error.HTTPError as e:
            print(f"{RESET}服务器返回错误 {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")
            return None
        except urllib.error.URLError as e:
            print(f"{RESET}连接服务器失败: {e}")
            return None
        if mode:
            print(RESET)
        if timings:
            say(f"[{timings.get('predicted_n', 0)} tokens · {timings.get('predicted_per_second', 0):.1f} tok/s"
                f" · 上下文 {self.total():,}/{self.n_ctx:,}]")
        tool_calls = [c for _, c in sorted(calls.items()) if c["function"]["name"]]
        for i, c in enumerate(tool_calls):
            c["id"] = c["id"] or f"call_{len(self.messages)}_{i}"
        return "".join(answer), "".join(reasoning), tool_calls

    def send(self, question):
        msg = {"role": "user", "content": question, "doc": None, "doc_label": None}
        if self.pending:
            msg["doc_label"] = "、".join(label for label, _ in self.pending)
            msg["doc"] = "\n\n".join(text for _, text in self.pending)
            self.pending.clear()
        self.messages.append(msg)
        if not self.make_room():
            say("这条消息本身就超过了上下文长度，未发送")
            self.messages.pop()
            return
        start = len(self.messages) - 1  # make_room may have removed older turns

        for round_ in range(MAX_TOOL_ROUNDS + 1):
            result = self.complete()
            if result is None:  # server error: forget this whole turn
                del self.messages[start:]
                return
            answer, reasoning, tool_calls = result
            if round_ == MAX_TOOL_ROUNDS and tool_calls:
                say(f"模型连续调用工具超过 {MAX_TOOL_ROUNDS} 次，已停止")
                tool_calls = []
            if not tool_calls:
                if answer:
                    self.messages.append({"role": "assistant", "content": answer})
                elif len(self.messages) == start + 1:
                    self.messages.pop()  # nothing came back; don't keep a dangling user turn
                break
            self.messages.append({"role": "assistant", "content": answer, "tool_calls": tool_calls,
                                  "reasoning_content": reasoning})
            for call in tool_calls:
                self.run_tool(call)
        print()

    def prompt_text(self):
        if self.book and self.pos is not None:
            return f"[{self.pos + 1}/{len(self.book['sections'])}] > "
        return "> "

    def library_desc(self):
        return "、".join(short_path(r) for r in self.library.roots) or "未配置（见 config.env 的 LIBRARY_DIRS）"

    def handle_command(self, text):
        """Run a /command. Returns a question to send right away, or None."""
        cmd, _, arg = text.partition(" ")
        arg = arg.strip()
        if cmd == "/pdf" and arg:
            self.cmd_pdf(arg)
        elif cmd == "/toc":
            self.cmd_toc()
        elif cmd in ("/read", "/next"):
            if cmd == "/next":
                i, question = (0 if self.pos is None else self.pos + 1), arg
            else:
                num, _, question = arg.partition(" ")
                if not num.isdigit():
                    say("用法：/read <序号> [问题]，序号见 /toc")
                    return None
                i = int(num) - 1
            if self.cmd_read(i):
                if question.strip():
                    return question.strip()
                say("请输入问题（直接回车 = 讲解这部分）")
        elif cmd == "/web" and arg in ("ask", "on", "off"):
            if arg != "off" and not self.web.available():
                say("SearXNG 没有运行，先在另一个终端运行 scripts/searxng.sh start")
            else:
                self.web_mode = arg
                say({"ask": "联网搜索：开，每次先询问你", "on": "联网搜索：开，不再询问",
                     "off": "联网搜索：关"}[arg])
        elif cmd == "/tools" and arg in ("on", "off"):
            self.tools_on = arg == "on"
            say(f"工具 {'开，资料库：' + self.library_desc() if self.tools_on else '关'}")
        elif cmd == "/clear":
            self.messages.clear()
            self.pending.clear()
            say("已清空对话历史" + ("（当前的书和章节进度保留）" if self.book else ""))
        elif cmd == "/think" and arg in ("on", "off"):
            self.thinking = arg == "on"
            say(f"思考模式 {'开' if self.thinking else '关'}")
        elif cmd == "/system":
            self.system_prompt = arg or None
            say(f"系统提示已{'设置' if self.system_prompt else '清除'}")
        else:
            say(HELP)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--think", choices=["on", "off"], default="on")
    ap.add_argument("--tools", choices=["on", "off"], default="on")
    ap.add_argument("--library", action="append", default=[], help="资料库文件夹，可多次指定")
    ap.add_argument("--web", choices=["ask", "on", "off"], default="ask")
    ap.add_argument("--searxng", default="http://127.0.0.1:8888")
    ap.add_argument("--history-file", type=Path, default=Path("logs/chat_input_history"))
    args = ap.parse_args()

    chat = Chat(args.url, args.think == "on", args.library, args.tools == "on", args.web, args.searxng)
    session = build_session(args.history_file)
    say(f"{chat.model_name} · 思考模式 {'开' if chat.thinking else '关'} · 上下文 {chat.n_ctx:,} tokens"
        f" · 工具 {'开，资料库：' + chat.library_desc() if chat.tools_on else '关'}"
        f" · 联网 {dict(ask='开（每次询问）', on='开', off='关')[chat.web_mode]}\n{HELP}\n")

    while True:
        try:
            text = session.prompt(chat.prompt_text()).strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text in ("/exit", "/quit"):
            break
        if text.startswith("/"):
            try:
                text = chat.handle_command(text)
            except Exception as e:  # bad path, corrupt PDF, server error ...
                say(f"出错了：{e}")
                text = None
            print()
            if not text:
                continue
        elif not text:
            if not chat.pending:
                continue
            text = DEFAULT_QUESTION
        chat.send(text)


if __name__ == "__main__":
    sys.exit(main())

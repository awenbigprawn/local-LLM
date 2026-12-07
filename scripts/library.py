"""Read-only PDF tools the model can call on its own (OpenAI-style function calling).

Scope: the model can only see PDFs inside the configured library folders (LIBRARY_DIRS
in config.env), plus whichever book the user opened with /pdf. Nothing here writes to
those folders: books the model opens are split into cache/books/ inside the workspace.
"""

import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOOKS_CACHE = ROOT / "cache" / "books"
TOOL_OCR_LIMIT = 10  # scanned pages the model may OCR on its own (~10 s each); more -> ask the user
MAX_LIST = 200
MAX_HITS = 15
MAX_READ_PAGES = 15
SNIPPET = 80  # characters of context on each side of a search hit
PAGE_MARK = re.compile(r"<!-- 第 (\d+) 页 -->\n\n")


def _fn(name, description, properties=None, required=()):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": list(required)},
    }}


TOOLS = [
    _fn("list_pdfs", "列出用户资料库文件夹里的 PDF 文件。可用 query 按文件名筛选。",
        {"query": {"type": "string", "description": "文件名中包含的关键词，可留空"}}),
    _fn("open_pdf", "打开资料库中的一个 PDF，使它成为当前的书，返回它的章节目录。",
        {"path": {"type": "string", "description": "list_pdfs 返回的路径"}}, ["path"]),
    _fn("list_sections", "列出当前这本书的章节（序号、标题、页码、长度）。"),
    _fn("search_book", "在当前这本书的全文里搜索关键词，返回出现的页码、所在章节和上下文片段。",
        {"query": {"type": "string", "description": "要搜索的词或短语"}}, ["query"]),
    _fn("read_pages", f"读取当前这本书指定页码范围的原文，一次最多 {MAX_READ_PAGES} 页。",
        {"first": {"type": "integer", "description": "起始页码（从 1 开始）"},
         "last": {"type": "integer", "description": "结束页码（含）"}}, ["first", "last"]),
    _fn("read_section", "读取当前这本书某一部分（章节）的完整原文。内容较长，只在需要通读一章时使用。",
        {"n": {"type": "integer", "description": "list_sections 中的部分序号（不是书里的章号：第一章可能是第 2 部分）"}}, ["n"]),
]

SYSTEM_PROMPT = """你运行在用户自己的电脑上，可以调用工具读取用户 PDF 资料库里的文件（只读）。
工具：list_pdfs 列出资料库里的 PDF；open_pdf 打开一本；list_sections 看章节；search_book 全文搜索；read_pages 读几页原文；read_section 读整章原文。
使用原则：
1. 用户问到书或文档里的内容时，先用工具找到并阅读原文再回答，不要凭记忆或猜测回答书中的内容。
2. 回答书中内容时注明页码，例如（第 35 页）。工具没有返回的内容不要编造；查不到就如实说明。
3. 一般先用 search_book 定位，再用 read_pages 读相关的几页；需要通读或讲解整章时才用 read_section。
4. 闲聊、常识问题或与资料无关的问题，不需要调用工具。
资料库文件夹：{roots}
{book}"""


def book_page_texts(book_dir):
    """{page_number (1-based): text} parsed from a split's 全文.md."""
    full = (Path(book_dir) / "全文.md").read_text("utf-8")
    parts = PAGE_MARK.split(full)  # ['', '1', text1, '2', text2, ...]
    return {int(n): t.strip() for n, t in zip(parts[1::2], parts[2::2])}


def find_book(pdf, url, chapter_tokens=None, log=print, max_ocr_pages=None):
    """Index of the book's split (pdf2md), making one if needed.

    Looks for a split next to the PDF (made with /pdf or pdf2md --split), then in
    cache/books/. chapter_tokens=None accepts a split of any chapter size. A split made
    with another size is re-planned from its already extracted text (seconds, not minutes).
    """
    import pdf2md

    pdf = Path(pdf).resolve()
    key = hashlib.sha1(str(pdf).encode()).hexdigest()[:8]
    cached = BOOKS_CACHE / f"{pdf.stem[:40]}-{key}"
    beside = pdf2md.book_dir(pdf)
    index = (pdf2md.load_book(beside, pdf, chapter_tokens)
             or pdf2md.load_book(cached, pdf, chapter_tokens, retry_skipped=False))
    if index:
        return index
    for d in (beside, cached):
        other = pdf2md.load_book(d, pdf, None, retry_skipped=False)
        if other and not other.get("skipped_pages"):
            texts = {n - 1: t for n, t in book_page_texts(d).items()}
            log(f"按新的章节大小重新划分 {pdf.name} ...")
            return pdf2md.split_book(pdf, d, chapter_tokens or pdf2md.DEFAULT_CHAPTER_TOKENS,
                                     ocr_url=url, log=log, page_texts=texts)
    log(f"正在转换 {pdf.name} ...")
    return pdf2md.split_book(pdf, cached, chapter_tokens or pdf2md.DEFAULT_CHAPTER_TOKENS,
                             ocr_url=url, log=log, max_ocr_pages=max_ocr_pages)


class ToolError(Exception):
    """A problem the model should be told about (bad path, no book open, ...)."""


def short_path(path):
    home = str(Path.home())
    s = str(path)
    return "~" + s[len(home):] if s.startswith(home) else s


class Library:
    def __init__(self, roots, url, chapter_tokens, log=print):
        self.roots = []
        for r in roots:
            p = Path(os.path.expanduser(r))
            p = (p if p.is_absolute() else ROOT / p).resolve()
            if p.is_dir():
                self.roots.append(p)
        self.url = url
        self.chapter_tokens = chapter_tokens
        self.log = log
        self.book = None
        self._pages = None  # {page_number: text} of the current book, loaded on demand

    # ----- state

    def set_book(self, index):
        self.book, self._pages = index, None

    def system_prompt(self):
        roots = "、".join(short_path(r) for r in self.roots) or "（未配置）"
        if self.book:
            b = self.book
            book = f"当前打开的书：《{b['pdf']}》，共 {b['page_count']} 页，{len(b['sections'])} 个部分。"
        else:
            book = "当前没有打开的书。"
        return SYSTEM_PROMPT.format(roots=roots, book=book)

    # ----- paths

    def _in_library(self, path):
        rp = path.resolve()
        return any(rp == r or rp.is_relative_to(r) for r in self.roots)

    def _resolve_pdf(self, raw):
        raw = os.path.expanduser(str(raw).strip().strip("'\""))
        candidates = [Path(raw)] if os.path.isabs(raw) else [r / raw for r in self.roots]
        for path in candidates:
            if path.suffix.lower() == ".pdf" and path.is_file() and self._in_library(path):
                return path.resolve()
        # The model often mangles the folder part (e.g. "/library/x.pdf"): accept a unique file name.
        name = Path(raw).name.lower()
        same = [p for r in self.roots for p in r.rglob("*")
                if p.name.lower() == name and p.suffix.lower() == ".pdf" and p.is_file() and self._in_library(p)]
        if len(same) == 1:
            return same[0].resolve()
        raise ToolError(f"资料库里没有这个 PDF：{raw}。请先用 list_pdfs 查看可用的文件。")

    def _require_book(self):
        if not self.book:
            raise ToolError("当前没有打开的书。请先用 list_pdfs 找到文件，再用 open_pdf 打开。")
        return self.book

    def _page_texts(self):
        if self._pages is None:
            self._pages = book_page_texts(self.book["dir"])
        return self._pages

    def _section_of(self, page):
        for i, s in enumerate(self.book["sections"], 1):
            if s["start"] + 1 <= page <= s["end"] + 1:
                return i, s["title"]
        return None, ""

    # ----- tools (each returns (text_for_model, label or None); label marks a large, droppable result)

    def list_pdfs(self, query=""):
        if not self.roots:
            raise ToolError("没有配置资料库文件夹（config.env 里的 LIBRARY_DIRS）。")
        q = (query or "").strip().lower()
        found = []
        for root in self.roots:
            for path in sorted(root.rglob("*")):
                if (path.suffix.lower() == ".pdf" and path.is_file() and self._in_library(path)
                        and (not q or q in path.name.lower())):
                    found.append(path)
        if not found:
            return ("资料库里没有" + (f"文件名包含“{query}”的 " if q else " ") + "PDF。", None)
        lines = [f"{short_path(p)}（{p.stat().st_size / 1e6:.1f} MB）" for p in found[:MAX_LIST]]
        more = f"\n……另有 {len(found) - MAX_LIST} 个未列出，请用 query 缩小范围。" if len(found) > MAX_LIST else ""
        return (f"共 {len(found)} 个 PDF：\n" + "\n".join(lines) + more, None)

    def open_pdf(self, path):
        pdf = self._resolve_pdf(path)
        index = find_book(pdf, self.url, self.chapter_tokens, self.log, max_ocr_pages=TOOL_OCR_LIMIT)
        self.set_book(index)
        text = f"已打开《{index['pdf']}》。\n" + self.list_sections()[0]
        if index.get("skipped_pages"):
            text += (f"\n注意：第 {index['skipped_pages']} 页是扫描图片，文字尚未识别，这些页的内容缺失。"
                     f"如果需要，请告诉用户在终端输入 /pdf {short_path(pdf)} 来完整识别。")
        return text, None

    def list_sections(self):
        b = self._require_book()
        lines = [f"{i}. {s['title']}（第 {s['pages']} 页，约 {s['tokens']:,} tokens）"
                 for i, s in enumerate(b["sections"], 1)]
        return (f"《{b['pdf']}》共 {b['page_count']} 页，{len(lines)} 个部分"
                f"（左边的序号是部分编号，read_section 用它；它不等于书里的章号）：\n" + "\n".join(lines), None)

    def search_book(self, query):
        self._require_book()
        q = (query or "").strip()
        if not q:
            raise ToolError("query 不能为空。")
        pages = self._page_texts()

        def hits_for(terms, need_all):
            hits = []
            for pno, text in pages.items():
                low = text.lower()
                found = [low.find(t) for t in terms]
                if (all if need_all else any)(i >= 0 for i in found):
                    first = min(i for i in found if i >= 0)
                    hits.append((pno, sum(low.count(t) for t in terms), first))
            return hits

        terms = [q.lower()]
        hits = hits_for(terms, True)
        mode = ""
        if not hits and len(q.split()) > 1:
            terms = [t.lower() for t in q.split()]
            hits = hits_for(terms, True) or hits_for(terms, False)
            mode = "（未找到完整短语，以下按单个词匹配）"
        if not hits:
            return f"全书没有找到“{q}”。可以换个说法或更短的关键词再试。", None

        top = sorted(sorted(hits, key=lambda h: -h[1])[:MAX_HITS])  # most hits, shown in page order
        lines = []
        for pno, count, pos in top:
            text = pages[pno]
            snippet = " ".join(text[max(0, pos - SNIPPET):pos + SNIPPET].split())
            sec, title = self._section_of(pno)
            lines.append(f"- 第 {pno} 页（第 {sec} 部分「{title}」，出现 {count} 次）：…{snippet}…")
        more = f"\n（共 {len(hits)} 页有匹配，只列出最多的 {MAX_HITS} 页）" if len(hits) > MAX_HITS else ""
        return f"“{q}”出现在 {len(hits)} 页{mode}：\n" + "\n".join(lines) + more, None

    def read_pages(self, first, last):
        b = self._require_book()
        first, last = int(first), int(last)
        if first > last:
            first, last = last, first
        if not 1 <= first <= last <= b["page_count"]:
            raise ToolError(f"页码超出范围（全书 1–{b['page_count']} 页）。")
        if last - first + 1 > MAX_READ_PAGES:
            raise ToolError(f"一次最多读 {MAX_READ_PAGES} 页，请缩小范围或用 read_section。")
        pages = self._page_texts()
        body = "\n\n".join(f"<!-- 第 {p} 页 -->\n\n{pages.get(p, '')}" for p in range(first, last + 1))
        label = f"《{b['pdf']}》第 {first}-{last} 页"
        return f"{label}原文：\n\n{body}", label

    def read_section(self, n):
        b = self._require_book()
        n = int(n)
        if not 1 <= n <= len(b["sections"]):
            raise ToolError(f"没有第 {n} 部分（共 {len(b['sections'])} 部分）。")
        s = b["sections"][n - 1]
        text = (Path(b["dir"]) / s["file"]).read_text("utf-8")
        return text, f"《{b['pdf']}》第 {n} 部分「{s['title']}」"

    # ----- dispatch

    def call(self, name, arguments):
        """Run a tool call from the model. Returns (text, label); errors become text for the model."""
        try:
            args = json.loads(arguments or "{}") if isinstance(arguments, str) else (arguments or {})
            handler = {"list_pdfs": self.list_pdfs, "open_pdf": self.open_pdf,
                       "list_sections": self.list_sections, "search_book": self.search_book,
                       "read_pages": self.read_pages, "read_section": self.read_section}.get(name)
            if not handler:
                raise ToolError(f"没有名为 {name} 的工具。")
            return handler(**args)
        except ToolError as e:
            return f"错误：{e}", None
        except (TypeError, ValueError, json.JSONDecodeError) as e:
            return f"错误：参数不正确（{e}）。", None
        except Exception as e:  # e.g. a corrupt PDF: report it instead of crashing the chat
            return f"错误：执行 {name} 时出错（{type(e).__name__}: {e}）。", None

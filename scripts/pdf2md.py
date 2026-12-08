"""Convert a PDF to Markdown, optionally split into chapter files for reading piece by piece.

Text pages are converted by pymupdf4llm (headings, lists, tables). Pages with no
text layer (scans, photos) are rendered to an image and transcribed by the local
llama-server, if it is running; otherwise a placeholder is left for that page.
OCR results are cached in cache/ocr/, so an interrupted run resumes where it stopped.

Usage:
    .venv/bin/python scripts/pdf2md.py FILE.pdf [-o OUT.md] [--pages 1-3,7] [--no-ocr]
    .venv/bin/python scripts/pdf2md.py FILE.pdf --split [--max-tokens 20000] [-o OUT_DIR]

--split writes FILE_md/ next to the PDF: one .md per chapter (from the PDF's bookmarks;
long chapters are split by sub-section, then by pages), plus 目录.md and 全文.md.

Also imported by scripts/chat.py for the /pdf, /toc and /read commands.
"""

import argparse
import base64
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OCR_CACHE_DIR = ROOT / "cache" / "ocr"
DEFAULT_URL = "http://127.0.0.1:8080"
DEFAULT_CHAPTER_TOKENS = 20000  # max size of one chapter file; fits 64K context with room to talk
OCR_DPI = 150
PAGES_PER_WORKER = 20  # documents longer than this are converted in parallel processes
MIN_TEXT_CHARS = 20  # an image page with less extracted text than this is treated as scanned
INDEX_FILE = ".index.json"
OCR_PROMPT = (
    "把这一页文档的内容完整转写为 Markdown。保留标题层级、列表和表格结构，"
    "保留原文的标点（中文用全角标点）。只转写页面上实际存在的文字，不要补充任何页面上没有的内容。"
    "不要输出链接或图片地址。不要翻译，不要总结，不要添加任何解释，只输出转写结果。"
)
# The model sometimes invents image links like ![image](https://i.imgur.com/...); never keep them.
_IMAGE_LINK = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_FULL_WIDTH = {",": "，", ":": "：", ";": "；", "?": "？", "!": "！"}
_HALF_PUNCT = re.compile(r"([㐀-鿿“”》）])([,:;?!])(?!\d)")


def _tune_onnxruntime(threads_per_session=int(os.environ.get("PDF2MD_ORT_THREADS", 4))):
    """pymupdf4llm's layout model runs 3 ONNX sessions. By default each one starts a
    thread per core that busy-waits when idle, which burns ~17 cores and is *slower*.
    Give each session a few non-spinning threads instead. Must run before importing
    pymupdf4llm."""
    import onnxruntime as ort

    base = ort.InferenceSession
    if getattr(base, "_tuned", False):
        return

    class Tuned(base):
        _tuned = True

        def __init__(self, path, sess_options=None, *args, **kwargs):
            opts = sess_options or ort.SessionOptions()
            opts.intra_op_num_threads = threads_per_session
            opts.inter_op_num_threads = 1
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            super().__init__(path, opts, *args, **kwargs)

    ort.InferenceSession = Tuned


_tune_onnxruntime()
import pymupdf  # noqa: E402
import pymupdf4llm  # noqa: E402

from llama_api import props_url, server_model  # noqa: E402


# ---------------------------------------------------------------- helpers

def parse_pages(spec, page_count):
    """'1-3,7' -> [0, 1, 2, 6]. 1-based and inclusive, like a print dialog."""
    if not spec:
        return list(range(page_count))
    pages = set()
    for part in spec.replace("，", ",").split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        lo = int(lo)
        hi = int(hi) if hi else lo
        if not 1 <= lo <= hi <= page_count:
            raise ValueError(f"页码 {part} 超出范围（共 {page_count} 页）")
        pages.update(range(lo - 1, hi))
    return sorted(pages)


def format_pages(pages):
    """[0, 1, 2, 6] -> '1-3,7'"""
    ranges, start = [], None
    for i, p in enumerate(pages):
        if start is None:
            start = p
        if i + 1 == len(pages) or pages[i + 1] != p + 1:
            ranges.append(f"{start + 1}" if start == p else f"{start + 1}-{p + 1}")
            start = None
    return ",".join(ranges)


def estimate_tokens(text):
    """Rough Qwen token count without the server (slightly high on purpose):
    ~0.7 per CJK char, ~3.8 other chars per token."""
    cjk = len(re.findall(r"[　-〿㐀-鿿＀-￯]", text))
    return int(cjk * 0.7 + (len(text) - cjk) / 3.8) + 1


def token_counter(url):
    """Exact counts from the server's tokenizer when it is running, else estimate_tokens."""
    def exact(text):
        req = urllib.request.Request(f"{url}/tokenize", json.dumps({"content": text, "model": server_model(url)}).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return len(json.load(r)["tokens"])
    try:
        exact("test")
        return exact
    except (urllib.error.URLError, OSError, ValueError, TypeError):
        return estimate_tokens


def join_pages(page_texts, pages):
    return "\n\n".join(f"<!-- 第 {p + 1} 页 -->\n\n{page_texts[p]}" for p in pages) + "\n"


def file_fingerprint(path):
    st = Path(path).stat()
    return {"size": st.st_size, "mtime": int(st.st_mtime)}


# ---------------------------------------------------------------- extraction

def _extract(pdf_path, pages):
    """Per-page Markdown for the given 0-based pages (runs in worker processes too)."""
    chunks = pymupdf4llm.to_markdown(str(pdf_path), pages=pages, page_chunks=True,
                                     use_ocr=False, show_progress=False)
    return [c["text"] for c in chunks]


def extract_pages(pdf_path, pages):
    """Run the layout model over `pages`, split across all CPU cores for long documents."""
    workers = min(os.cpu_count() or 1, len(pages) // PAGES_PER_WORKER)
    if workers <= 1:
        return _extract(pdf_path, pages)
    batches = [pages[i::workers] for i in range(workers)]  # interleaved: balances heavy sections
    os.environ["PDF2MD_ORT_THREADS"] = "1"  # one thread per session in each worker
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        results = pool.map(_extract, [pdf_path] * workers, batches)
        by_page = {p: t for batch, texts in zip(batches, results) for p, t in zip(batch, texts)}
    return [by_page[p] for p in pages]


def server_has_vision(url):
    try:
        with urllib.request.urlopen(props_url(url), timeout=10) as r:
            return bool(json.load(r).get("modalities", {}).get("vision"))
    except (urllib.error.URLError, OSError, ValueError):
        return False


def ocr_page(page, url):
    png = page.get_pixmap(dpi=OCR_DPI).tobytes("png")
    body = {
        "model": server_model(url),
        "temperature": 0.1,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
            {"type": "text", "text": OCR_PROMPT},
        ]}],
    }
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        text = json.load(r)["choices"][0]["message"]["content"].strip()
    # The model sometimes wraps its answer in a ```markdown fence; drop it.
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    text = _IMAGE_LINK.sub(lambda m: f"[图：{m.group(1)}]" if m.group(1).strip() not in ("", "image") else "", text)
    # The model writes ASCII punctuation in Chinese text despite the prompt; restore full-width.
    text = _HALF_PUNCT.sub(lambda m: m.group(1) + _FULL_WIDTH[m.group(2)], text)
    return text.strip()


class OcrCache:
    """Per-PDF cache of OCR'd pages, so long scanned books survive interruptions."""

    def __init__(self, pdf_path):
        fp = file_fingerprint(pdf_path)
        key = hashlib.sha1(f"{Path(pdf_path).resolve()}|{fp['size']}|{fp['mtime']}".encode()).hexdigest()[:16]
        self.path = OCR_CACHE_DIR / f"{key}.json"
        self.pages = json.loads(self.path.read_text("utf-8")) if self.path.exists() else {}

    def get(self, pno):
        return self.pages.get(str(pno))

    def put(self, pno, text):
        self.pages[str(pno)] = text
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.pages, ensure_ascii=False), "utf-8")
        tmp.replace(self.path)


def convert_pages(pdf_path, selected, ocr_url=DEFAULT_URL, log=print, max_ocr_pages=None):
    """Return ({pno: markdown}, stats) for the given 0-based pages.
    max_ocr_pages: skip OCR entirely if more scanned pages than this still need it."""
    if len(selected) > PAGES_PER_WORKER:
        log(f"解析 {len(selected)} 页 ...")
    texts = dict(zip(selected, (t.strip() for t in extract_pages(pdf_path, selected))))

    with pymupdf.open(pdf_path) as doc:  # little text + an image = scanned (not just a sparse page)
        scanned = [p for p in selected if len(texts[p]) < MIN_TEXT_CHARS and doc[p].get_images()]
    cache = OcrCache(pdf_path) if scanned else None
    todo = [p for p in scanned if cache.get(p) is None]
    too_many = max_ocr_pages is not None and len(todo) > max_ocr_pages
    can_ocr = bool(todo) and ocr_url and not too_many and server_has_vision(ocr_url)
    if todo and too_many:
        log(f"有 {len(todo)} 页扫描件，识别需要较长时间，这次先跳过（可用 /pdf 手动完整识别）")
    elif todo and not can_ocr:
        log(f"有 {len(todo)} 页没有文字层（扫描件），本地模型服务器未运行，已跳过这些页")
    elif todo:
        log(f"有 {len(todo)} 页扫描件需要用模型识别（每页约 5–15 秒，结果会缓存，可中断后继续）")

    ocr_done, skipped = [], []
    with pymupdf.open(pdf_path) as doc:
        for p in scanned:
            if cache.get(p) is None and can_ocr:
                log(f"识别扫描页 {p + 1}（{len(ocr_done) + 1}/{len(todo)}）...")
                cache.put(p, ocr_page(doc[p], ocr_url))
            if cache.get(p) is not None:
                texts[p] = cache.get(p)
                ocr_done.append(p)
            else:
                texts[p] = "*（此页为扫描图片，未识别）*"
                skipped.append(p)
    return texts, {"ocr": ocr_done, "skipped": skipped}


def convert(pdf_path, pages=None, ocr_url=DEFAULT_URL, log=print):
    """Return (markdown, info) for a page spec like '1-3,7' (None = all pages).
    info['page_texts'] holds the per-page Markdown for reuse by split_book()."""
    pdf_path = Path(pdf_path)
    with pymupdf.open(pdf_path) as doc:
        page_count = doc.page_count
    selected = parse_pages(pages, page_count)
    texts, stats = convert_pages(pdf_path, selected, ocr_url, log)
    info = {
        "file": pdf_path.name,
        "page_count": page_count,
        "pages": format_pages(selected),
        "ocr_pages": format_pages(stats["ocr"]),
        "skipped_pages": format_pages(stats["skipped"]),
        "page_texts": texts,
    }
    return join_pages(texts, selected), info


# ---------------------------------------------------------------- chapter splitting

def plan_sections(toc, page_count, page_tokens, max_tokens, fallback_title):
    """Turn the PDF outline into a flat list of sections, each within max_tokens.

    toc: [[level, title, page(1-based)], ...] from doc.get_toc().
    Returns [{'title': 'A › B', 'start': p0, 'end': p1}] with 0-based inclusive pages.
    Splitting is at page granularity: a chapter starting mid-page shares that page.
    """
    entries = [(lvl, " ".join(t.split()), pg - 1) for lvl, t, pg in toc if 1 <= pg <= page_count and t.strip()]
    sections = []

    def tokens(s, e):
        return sum(page_tokens[s:e + 1])

    def by_pages(title, s, e):
        parts, cur = [], s
        for p in range(s, e + 1):
            if p > cur and tokens(cur, p) > max_tokens:
                parts.append((cur, p - 1))
                cur = p
        parts.append((cur, e))
        for k, (a, b) in enumerate(parts, 1):
            label = f"{title}（第 {k}/{len(parts)} 部分）" if len(parts) > 1 else title
            sections.append({"title": label, "start": a, "end": b})

    def walk(items, s, e, prefix):
        if not items:
            by_pages(prefix or fallback_title, s, e)
            return
        top = min(lvl for lvl, _, _ in items)
        # Group headings of the top level; headings on the same page form one section.
        heads = []
        for i, (lvl, title, pg) in enumerate(items):
            if lvl == top:
                if heads and heads[-1]["page"] == pg:
                    heads[-1]["titles"].append(title)
                else:
                    heads.append({"page": pg, "titles": [title], "idx": i})
        if heads[0]["page"] > s:  # content before the first heading
            intro = f"{prefix}（开篇）" if prefix else "前置内容（封面、前言、目录等）"
            walk([], s, heads[0]["page"] - 1, intro)
        for h, nxt in zip(heads, heads[1:] + [None]):
            hs = h["page"]
            he = nxt["page"] - 1 if nxt else e
            title = " / ".join(h["titles"])
            full = f"{prefix} › {title}" if prefix else title
            end_idx = nxt["idx"] if nxt else len(items)
            children = [it for it in items[h["idx"] + 1:end_idx] if it[0] > top]
            if tokens(hs, he) <= max_tokens:
                sections.append({"title": full, "start": hs, "end": he})
            elif children and any(pg > hs for _, _, pg in children):
                walk(children, hs, he, full)
            else:
                by_pages(full, hs, he)

    walk(entries, 0, page_count - 1, "")
    return sections


_NUM = r"[0-9一二三四五六七八九十百千零〇两]+"
_HEADING_PATTERNS = [  # (level, regex on a Markdown heading's text)
    (1, re.compile(rf"^(第\s*{_NUM}\s*[章篇部卷]|(chapter|part)\s+([0-9]+|[ivxlc]+)\b)", re.I)),
    (2, re.compile(rf"^(第\s*{_NUM}\s*节|{_NUM}\.{_NUM}\s+\S)", re.I)),
]


def guess_toc(page_texts, page_count):
    """For PDFs without bookmarks: find chapter headings ('第三章 …', 'Chapter 3 …',
    '3.2 …') among the Markdown headings pymupdf4llm detected from font sizes."""
    toc = []
    for p in range(page_count):
        for line in page_texts[p].splitlines():
            m = re.match(r"^#{1,4}\s+(.+?)\s*$", line)
            if not m:
                continue
            title = m.group(1).replace("**", "").strip()
            for level, pattern in _HEADING_PATTERNS:
                if pattern.match(title) and len(title) <= 60:
                    toc.append([level, title, p + 1])
                    break
    return toc if sum(1 for lvl, _, _ in toc if lvl == 1) >= 2 else []


def _safe_name(title, limit=40):
    name = title.replace(" › ", "-").replace("/", "／")
    name = re.sub(r'[\\:*?"<>|\x00-\x1f]', "", name).strip(" .")
    return (name[:limit].rstrip() or "section")


def book_dir(pdf_path):
    pdf_path = Path(pdf_path)
    return pdf_path.with_name(f"{pdf_path.stem}_md")


def load_book(out_dir, pdf_path=None, max_tokens=None, retry_skipped=True):
    """Return the index of an existing split, or None if missing or stale."""
    index_path = Path(out_dir) / INDEX_FILE
    if not index_path.exists():
        return None
    index = json.loads(index_path.read_text("utf-8"))
    if pdf_path and index.get("pdf_fingerprint") != file_fingerprint(pdf_path):
        return None
    if max_tokens and index.get("max_tokens") != max_tokens:
        return None
    if retry_skipped and index.get("skipped_pages"):  # retry: the server may be running now
        return None
    index["dir"] = str(out_dir)
    return index


def split_book(pdf_path, out_dir=None, max_tokens=DEFAULT_CHAPTER_TOKENS,
               ocr_url=DEFAULT_URL, log=print, page_texts=None, max_ocr_pages=None):
    """Write one .md per chapter plus 目录.md / 全文.md into out_dir; return the index."""
    pdf_path = Path(pdf_path)
    out_dir = Path(out_dir) if out_dir else book_dir(pdf_path)
    with pymupdf.open(pdf_path) as doc:
        page_count, toc = doc.page_count, doc.get_toc(simple=True)
    stats = {"skipped": [p for p, t in (page_texts or {}).items() if t.startswith("*（此页为扫描图片")]}
    if page_texts is None or len(page_texts) != page_count:
        page_texts, stats = convert_pages(pdf_path, list(range(page_count)), ocr_url, log, max_ocr_pages)
    count = token_counter(ocr_url or DEFAULT_URL)
    page_tokens = [count(join_pages(page_texts, [p])) for p in range(page_count)]
    toc_source = "bookmarks" if toc else None
    if not toc:
        toc = guess_toc(page_texts, page_count)
        toc_source = "headings" if toc else None
        log("PDF 没有书签，" + (f"根据正文标题识别出 {len(toc)} 个章节/小节" if toc else "也没识别出章节标题，按页数切分"))
    sections = plan_sections(toc, page_count, page_tokens, max_tokens, pdf_path.stem)

    # Remove files written by a previous split of this book, so stale chapters don't linger.
    old = load_book(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if old:
        for sec in old["sections"]:
            (out_dir / sec["file"]).unlink(missing_ok=True)

    width = max(2, len(str(len(sections))))
    for i, sec in enumerate(sections, 1):
        pages = list(range(sec["start"], sec["end"] + 1))
        sec["file"] = f"{i:0{width}d}_{_safe_name(sec['title'])}.md"
        sec["pages"] = f"{sec['start'] + 1}-{sec['end'] + 1}"
        sec["tokens"] = sum(page_tokens[p] for p in pages)
        header = f"# {sec['title']}\n\n> 来源：{pdf_path.name}，第 {sec['pages']} 页\n\n"
        (out_dir / sec["file"]).write_text(header + join_pages(page_texts, pages), "utf-8")

    (out_dir / "全文.md").write_text(join_pages(page_texts, range(page_count)), "utf-8")
    note = {"bookmarks": "",
            "headings": "\n> 这个 PDF 没有书签，章节是根据正文中的标题识别的。\n",
            None: "\n> 这个 PDF 没有书签，也没识别出章节标题，已按页数切分。\n"}[toc_source]
    rows = "\n".join(f"| {i} | {s['title']} | {s['pages']} | {s['tokens']:,} | [{s['file']}](<{s['file']}>) |"
                     for i, s in enumerate(sections, 1))
    (out_dir / "目录.md").write_text(
        f"# {pdf_path.name}\n\n共 {page_count} 页，拆分为 {len(sections)} 个部分"
        f"（每部分不超过约 {max_tokens:,} tokens）。\n{note}\n"
        f"| # | 章节 | 页码 | 约 tokens | 文件 |\n|---|---|---|---|---|\n{rows}\n", "utf-8")

    index = {
        "pdf": pdf_path.name,
        "pdf_fingerprint": file_fingerprint(pdf_path),
        "page_count": page_count,
        "max_tokens": max_tokens,
        "toc_source": toc_source,
        "skipped_pages": format_pages(stats["skipped"]),
        "sections": sections,
    }
    (out_dir / INDEX_FILE).write_text(json.dumps(index, ensure_ascii=False, indent=1), "utf-8")
    index["dir"] = str(out_dir)
    return index


# ---------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser(description="PDF -> Markdown（扫描页用本地模型识别）")
    ap.add_argument("pdf", type=Path)
    ap.add_argument("-o", "--output", type=Path, help="输出路径（默认：与 PDF 同目录；--split 时为文件夹）")
    ap.add_argument("--pages", help="页码范围，如 1-3,7（默认全部）")
    ap.add_argument("--split", action="store_true", help="按章节拆分成多个 .md")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_CHAPTER_TOKENS, help="--split 时每部分的上限")
    ap.add_argument("--no-ocr", action="store_true", help="不识别扫描页")
    ap.add_argument("--url", default=DEFAULT_URL, help="llama-server 地址")
    args = ap.parse_args()

    log = lambda msg: print(msg, file=sys.stderr)
    ocr_url = None if args.no_ocr else args.url
    try:
        if args.split:
            index = split_book(args.pdf, args.output, args.max_tokens, ocr_url, log)
            log(f"已拆分为 {len(index['sections'])} 个部分，见 {Path(index['dir']) / '目录.md'}")
            return
        md, info = convert(args.pdf, args.pages, ocr_url, log)
    except (ValueError, pymupdf.FileDataError, FileNotFoundError) as e:
        sys.exit(f"错误：{e}")
    out = args.output or args.pdf.with_suffix(".md")
    out.write_text(md, encoding="utf-8")
    log(f"已保存 {out}（第 {info['pages']} 页，共 {info['page_count']} 页"
        + (f"，OCR 识别第 {info['ocr_pages']} 页" if info["ocr_pages"] else "") + "）")


if __name__ == "__main__":
    main()

#!/usr/bin/env -S sh -c 'exec "$(dirname "$0")/../.venv/bin/python" "$0" "$@"'
"""Chapter-by-chapter Chinese study notes for a PDF book, made by the local model.

For each chapter, the text is sent to the model a few pages at a time; every piece comes
back as a faithful Chinese translation followed by a short explanation, and the chapter
gets a summary with self-test questions at the top. One Markdown file per chapter:

    notes/<book>/目录.md
    notes/<book>/10_Chapter 10 - Reduction ....md

Each finished piece is cached (cache/notes/), so an interrupted run (Ctrl+C) resumes
where it stopped. Starts llama-server if it isn't running, and stops it afterwards.

Usage:
    scripts/study_notes.py library/book.pdf --list               # chapters and time estimate
    scripts/study_notes.py library/book.pdf --chapters 10-12     # those chapters
    scripts/study_notes.py library/book.pdf --chapters all
    scripts/study_notes.py library/book.pdf --chapters 10 --mode explain   # notes, no full translation
"""

import argparse
import base64
import concurrent.futures as cf
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import library  # noqa: E402
import pdf2md  # noqa: E402
from llama_api import server_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NOTES_DIR = ROOT / "notes"
CACHE_DIR = ROOT / "cache" / "notes"   # <model>/<book>/: each model keeps its own results
DEFAULT_URL = "http://127.0.0.1:8080"
CHUNK_TOKENS = 2500      # source text per request: small pieces keep a small model faithful
MAX_OUTPUT = 8192
OUTPUT_TOK_PER_S = 30    # for the time estimate (Qwen3.5-9B ~35, Qwen4-35B-A3B ~30 on this laptop)
PROMPT_VERSION = "4"     # bump to invalidate cached pieces after changing the prompts
MIN_SUMMARY_TOKENS = 2000  # no chapter guide for shorter parts
FIGURE_DPI = 220         # 150 dpi already made the vision model misread "&" as "& ~"
_PART = re.compile(r"（第 \d+/\d+ 部分）$")

SYSTEM = "你是一位严谨的技术书籍译者，也是一位耐心的老师。你只依据给你的原文工作，不编造原文没有的内容。"

# In every prompt that writes Chinese: without it the model left words like "simply" or
# "virtually" untranslated mid-sentence.
NO_ENGLISH = "- 中文句子里不要夹带英文单词。只有这几种可以保留英文：术语后面括号里的原文、代码、变量名和函数名、产品或专有名词。像 simply、virtually、potentially、readily 这样的普通英文词，一律译成中文。"
# Added when the book has a glossary file: without one the model mixed variants of a
# term across chapters (阿达尔定律 / 阿姆达尔定律, 障碍同步 / 屏障同步 / 栅栏同步).
GLOSSARY = "- 原文出现下列术语时，统一用这些译名，全书前后一致：{}。"
GLOSSARY_SUFFIX = ".glossary.txt"   # library/书.pdf -> library/书.glossary.txt, used if present

TRANSLATE = """下面是《{book}》「{chapter}」中 PDF 第 {pages} 页的原文（从 PDF 提取，可能带有页眉、页码等排版残留）。

请完成两件事：

一、把原文完整翻译成中文。
- 逐段翻译，不要省略、不要概括、不要改写成摘要。
- 保留原文的 Markdown 结构（标题、列表、表格、粗体）。
- 代码块、公式、变量名、函数名原样保留，不要翻译代码。
- 专业术语第一次出现时在括号里附上英文，例如：线程束（warp）、共享内存（shared memory）。
{terms}
- 图片看不到；图注（Figure x.x ...）照常翻译。
- 标有【图中代码】的代码块是从书中插图识别出来的：译文里不要重复这些代码，讲解时可以引用并解释其中的关键行（带行号的可以用行号指代）。
- 页眉、页脚、单独的页码等排版残留直接略去，但正文的每一段（包括章节开头的引言段落）都要翻译。
- 只翻译原文里有的内容，不要添加任何原文没有的信息。

二、译文结束后，单独一行写「【讲解】」，然后用 3～6 条要点，给初学者解释这部分最重要的概念：为什么这样做、和前面内容的联系、容易误解的地方。讲解可以补充必要的背景知识，但不能与原文矛盾。

直接输出译文和讲解，不要输出别的内容。

原文：

{text}"""

EXPLAIN = """下面是《{book}》「{chapter}」中 PDF 第 {pages} 页的原文（从 PDF 提取，可能带有页眉、页码等排版残留）。

请用中文为初学者写这部分的学习笔记（不需要逐句翻译）：
- 按原文的顺序和小节结构，讲清楚每个知识点：是什么、为什么、怎么做。
- 原文中的代码块原样保留，并用中文解释代码的关键行。
- 标有【图中代码】的代码块是从书中插图识别出来的：笔记里不要重复这些代码，只解释其中的关键行（带行号的可以用行号指代）。
- 专业术语第一次出现时在括号里附上英文。
{terms}
- 只依据原文，不要编造原文没有的数据、结论或例子。

直接输出笔记，不要输出别的内容。

原文：

{text}"""

FIGURE = """这是一本编程书里的一张插图。
如果图里主要是程序代码：逐字转写代码，放在一个 ``` 代码块里。保留每行开头的行号、缩进、注释和所有符号，不要修改、补全或解释代码。
如果图里不是代码（示意图、图表、照片等）：只输出 NOT_CODE 这一个词。"""

SUMMARY = """下面是《{book}》「{chapter}」各部分的讲解要点。请据此用中文写本章导读，格式如下：

**本章概要**：2～3 句话说明这一章讲什么、解决什么问题。

**关键概念**：
- 概念（English）：一句话解释
（列出 4～8 个）

**自测题**：
1. ……
（3 道，帮助检查是否理解了本章；不需要给答案）

{terms}

只依据下面的内容，不要编造。

{text}"""

# Second pass over each finished piece. NO_ENGLISH alone didn't stop the model leaving
# "virtually" or "simply" in a sentence, and where it did, the sentence was sometimes
# garbled too ("几乎所有一般都能说， virtually 所有——从那时起，几乎所有…"). Each sentence
# with an English word between Chinese is sent back with the English it came from; the
# model decides whether the word is an ordinary one to translate or a name to keep.
FIX = """下面是一本技术书中文译文里的一句话，里面夹带了英文单词：{words}。

{source}译文：
{sentence}

请逐个判断这些英文单词：
- 普通英文词（副词、动词、形容词等，例如 simply、virtually、readily）：译成中文，让句子通顺。
- 变量名、函数名、代码关键字、术语、产品名或人名：保留原样。
如果这句话里有说了一半又重来、重复的地方，也对照原文改成一句通顺的话。句子的其他部分不要改动。
英文原文只是参考，可能包含前后的句子：只改这一句译文，不要把别的句子的内容加进来。

只输出修改后的这一句译文，不要输出别的内容。"""
_LEAK = re.compile(r"(?<=[一-鿿，。、；：！？])\s?([A-Za-z][a-z]{2,}(?:-[a-z]+)*)\s?"
                   r"(?=[一-鿿，。、；：！？])")   # all-caps (GPU) and camelCase never match
_CODE_SPAN = re.compile(r"`[^`\n]*`")
_KEYWORDS = {"if", "else", "then", "while", "for", "do", "int", "float", "double", "char", "void",
             "return", "true", "false", "null", "break", "continue", "case", "switch", "struct",
             "class", "const", "static", "auto", "unsigned", "bool", "sizeof", "main"}


# ---------------------------------------------------------------- model calls

def health(url):
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=2):
            return True
    except (urllib.error.URLError, OSError):
        return False


def start_server(url):
    """Start scripts/serve.sh if needed; return the process to stop later (or None)."""
    if health(url):
        return None
    print("Starting llama-server (log: logs/server.log) ...", flush=True)
    log = open(ROOT / "logs" / "server.log", "w")
    proc = subprocess.Popen([str(ROOT / "scripts" / "serve.sh")], stdout=log, stderr=subprocess.STDOUT)
    while not health(url):
        if proc.poll() is not None:
            sys.exit("llama-server failed to start; see logs/server.log")
        time.sleep(0.5)
    return proc


_LOOP = re.compile(r"(.{1,40}?)\1{15,}$", re.S)  # the same short pattern 15+ times at the end


def complete(url, prompt):
    """One chat call without thinking. Returns (text, finish_reason).

    Streams, so that a degenerate answer (". . . . " forever, the same line over and over)
    can be stopped as soon as it starts instead of running to max_tokens; such an answer
    is cut back to before the repetition and reported with finish_reason "repeat".
    """
    body = {
        "model": server_model(url),
        "stream": True,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "max_tokens": MAX_OUTPUT,
        # Qwen3.5 recommended non-thinking settings, with a mild presence penalty:
        # a strong one makes a translation paraphrase instead of repeating terms.
        "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.3,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    text, finish, checked = "", None, 0
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            choice = json.loads(line[6:])["choices"][0]
            text += choice.get("delta", {}).get("content") or ""
            finish = choice.get("finish_reason") or finish
            if len(text) - checked >= 200:
                checked = len(text)
                m = _LOOP.search(text[-1500:])
                if m and m.group(1).strip():  # not a run of spaces: code is aligned with those
                    return text[:len(text) - len(m.group(0))].strip(), "repeat"
    if finish is None:  # stream cut off (server stopped mid-answer): don't cache half a piece
        raise ConnectionError("llama-server closed the stream before the answer was finished")
    return text.strip(), finish


def read_code(url, png):
    """Transcribe a code listing drawn as a picture (vision model). None if not code."""
    body = {
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
            {"type": "text", "text": FIGURE}]}],
        "model": server_model(url),
        "max_tokens": 4096, "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        text = json.load(r)["choices"][0]["message"]["content"] or ""
    m = re.search(r"```[\w+-]*\n(.*?)(?:```|$)", text, flags=re.S)
    if "NOT_CODE" in text or not m or not m.group(1).strip():
        return None
    return m.group(1).rstrip()


def figure_regions(page):
    """Rectangles of figures on a PDF page: clusters of vector drawings and large images."""
    rects = [r for r in page.cluster_drawings() if r.width > 150 and r.height > 50]
    rects += [r for x in page.get_images() for r in page.get_image_rects(x[0])
              if r.width > 150 and r.height > 50]
    keep = []
    for r in sorted(rects, key=lambda r: -r.get_area()):  # drop ones inside a bigger one
        if all(abs(r & k) < 0.8 * abs(r) for k in keep):
            keep.append(r)
    return sorted(keep, key=lambda r: (r.y0, r.x0))


# ---------------------------------------------------------------- book structure

def chapters_of(index):
    """Merge the split's '（第 k/n 部分）' pieces back into whole chapters."""
    out = []
    for s in index["sections"]:
        base = _PART.sub("", s["title"])
        if out and out[-1]["title"] == base and out[-1]["end"] + 1 == s["start"]:
            out[-1]["end"] = s["end"]
            out[-1]["tokens"] += s["tokens"]
        else:
            out.append({"title": base, "start": s["start"], "end": s["end"], "tokens": s["tokens"]})
    for c in out:
        c["short"] = c["title"].split(" › ")[-1]
    return out


def chunks(pages, texts, budget=CHUNK_TOKENS):
    """Group consecutive pages (1-based numbers) into pieces of about `budget` tokens."""
    out, cur, size = [], [], 0
    for p in pages:
        t = texts.get(p, "")
        if not t.strip():
            continue
        n = pdf2md.estimate_tokens(t)
        if cur and size + n > budget:
            out.append(cur)
            cur, size = [], 0
        cur.append(p)
        size += n
    if cur:
        out.append(cur)
    return out


_LAYOUT_JUNK = [
    re.compile(r"^.*(?:\.\s?){8,}.*$", re.M),               # table-of-contents dot leaders (". . . ." too)
    re.compile(r"^\s*(\*\*)?\s*\d{1,4}\s*(\*\*)?\s*$", re.M),  # lone page numbers
    re.compile(r"^\s*#*\s*\*{0,2}CONTENTS\*{0,2}\s*$", re.M),
]


# Dot leaders with every dot in bold ("**10.1** **Background.** **.** **.** ... 221"), as in the
# small contents table on the first page of each chapter: the model copies the dots until the
# repetition check cuts the rest of the piece. Keep the entry, drop the dots.
_BOLD_DOTS = re.compile(r"(?:\s*\*\*\s*\.\s*\*\*){4,}")


def clean(text):
    """Drop layout leftovers that make the model skip the paragraphs around them."""
    text = _BOLD_DOTS.sub(" ", text)
    for pat in _LAYOUT_JUNK:
        text = pat.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# Running header: the first line of a page, e.g. "**46 CHAPTER 3** Multidimensional grids
# and data", "**3.4** Matrix multiplication **63**", "References **63**".
_RUNNING_HEAD = re.compile(r"^(\*\*\d+ CHAPTER \d+\*\*.*|\*\*\d+\.\d+\*\* [^#]*|[^#|<\n]{1,80} \*\*\d+\*\*)\s*$")
_SENTENCE_END = tuple(".!?:;\"'”’)]】。！？：；）")


def _paragraphs(text):
    return [p for p in re.split(r"\n\s*\n", text) if p.strip()]


def _is_prose(par):
    return par.lstrip()[:1].isalpha() and not par.lstrip().startswith(("FIGURE", "TABLE"))


def prepare_pages(texts):
    """Clean every page and undo page breaks inside sentences.

    A sentence that runs over a page break has the next page's running header, and often a
    figure and its caption, between its two halves; translated in that order the notes read
    "...当有 [header] [figure caption] 更多工作时..." So: drop the running header, and move the
    rest of the sentence (the first paragraph of the next page that starts in lower case,
    when only figures/captions come before it) back to the end of the previous page."""
    pages = {}
    for p in sorted(texts):
        lines = clean(texts[p]).split("\n")
        if lines and _RUNNING_HEAD.match(lines[0].strip()):
            lines = lines[1:]
        pages[p] = _paragraphs("\n".join(lines))
    for p in sorted(pages):
        prev, cur = pages.get(p - 1), pages[p]
        if not prev or not cur or not _is_prose(prev[-1]) or prev[-1].rstrip().endswith(_SENTENCE_END):
            continue
        for i, par in enumerate(cur):
            s = par.lstrip()
            if s[:1].islower():
                prev[-1] = prev[-1].rstrip() + " " + s
                del cur[i]
                break
            if _is_prose(par) and len(par) > 200:  # a real paragraph first: not a continuation
                break
    return {p: "\n\n".join(pars) for p, pars in pages.items()}


_NOT_CONTENT = re.compile(r"^(Title of Book|Front Matter|Half Title|Title Page|Copyright|Dedication|"
                          r"(Table of )?Contents|Index|目录|版权|索引)\b", re.I)


def page_label(pages):
    return f"{pages[0]}–{pages[-1]}" if len(pages) > 1 else f"{pages[0]}"


# ---------------------------------------------------------------- one chapter

class Notes:
    def __init__(self, pdf, index, url, mode, parallel, out_dir, force, glossary):
        self.pdf, self.index, self.url, self.mode = pdf, index, url, mode
        self.parallel, self.out_dir, self.force = parallel, out_dir, force
        self.terms = NO_ENGLISH + ("\n" + GLOSSARY.format("；".join(glossary)) if glossary else "")
        self.texts = prepare_pages(library.book_page_texts(index["dir"]))
        self.model = server_model(url)
        key = hashlib.sha1(str(pdf).encode()).hexdigest()[:8]
        self.cache = CACHE_DIR / pdf2md._safe_name(self.model, 40) / f"{pdf.stem[:40]}-{key}"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.code = {}  # page number -> [code transcribed from figures]
        self.kept = set()   # English words the model chose to keep (names, terms): not asked again
        self.fixes = []     # this chapter's FIX outcomes, one per word: "translated" / "kept" / "failed"

    def _cached_call(self, kind, prompt):
        h = hashlib.sha1((PROMPT_VERSION + prompt).encode()).hexdigest()[:16]
        path = self.cache / f"{kind}-{h}.json"
        if path.exists() and not self.force:
            return json.loads(path.read_text("utf-8"))
        text, finish = complete(self.url, prompt)
        result = {"text": text, "finish": finish}
        path.write_text(json.dumps(result, ensure_ascii=False), "utf-8")
        return result

    def fix_english(self, text, source):
        """Send each sentence with an English word between Chinese through FIX (see there).
        Words found in code, in the source or the text, are names and are left alone."""
        code = "\n".join(re.findall(r"```.*?```", f"{source}\n{text}", flags=re.S)
                         + _CODE_SPAN.findall(f"{source}\n{text}"))
        skip = _KEYWORDS | {w.lower() for w in re.findall(r"[A-Za-z_]\w*", code)}
        out, fence = [], False
        for line in text.split("\n"):
            if line.lstrip().startswith("```"):
                fence = not fence
                out.append(line)
            elif fence:
                out.append(line)
            else:
                out.append("".join(self._fix_sentence(s, source, skip)
                                   for s in re.split(r"(?<=[。！？])", line)))
        return "\n".join(out)

    def _fix_sentence(self, sentence, source, skip):
        words = sorted({w for w in _LEAK.findall(_CODE_SPAN.sub("`", sentence))
                        if w.lower() not in skip and w.lower() not in self.kept})
        if not words:
            return sentence
        # Markdown list / quote markers and surrounding spaces stay out of the model's hands.
        prefix = re.match(r"\s*(?:(?:[-*+>]|\d+\.)\s+)*", sentence).group(0)
        core = sentence[len(prefix):].rstrip()
        suffix = sentence[len(prefix) + len(core):]
        english = [s.strip()[:500] for s in re.split(r"(?<=[.!?])\s+", source)
                   if any(re.search(rf"\b{re.escape(w)}", s, re.I) for w in words)][:3]   # "pragma" finds "pragmas"
        r = self._cached_call("fix", FIX.format(
            words="、".join(words), sentence=core,
            source="对应的英文原文：\n" + "\n".join(english) + "\n\n" if english else ""))
        fixed = r["text"].strip().strip('"“”「」')
        # One line of about the same length and no more sentences, or the model did something
        # other than asked: given an English passage, it once translated the next sentence too.
        ends = lambda t: len(re.findall(r"[。！？]", t))
        if (r["finish"] != "stop" or "\n" in fixed or ends(fixed) > ends(core)
                or not 0.5 * len(core) <= len(fixed) <= 1.2 * len(core) + 10):
            self.fixes += ["failed"] * len(words)
            return sentence
        kept = {w for w in words if re.search(rf"(?<![A-Za-z]){re.escape(w)}(?![A-Za-z])", fixed)}
        self.kept |= {w.lower() for w in kept}
        self.fixes += ["kept"] * len(kept) + ["translated"] * (len(words) - len(kept))
        return prefix + fixed + suffix

    def figure_code(self, pages, log):
        """Code listings that are pictures (common in books): render and transcribe them."""
        todo = []
        with pdf2md.pymupdf.open(self.pdf) as doc:
            for p in pages:
                for r in figure_regions(doc[p - 1]):
                    todo.append((p, doc[p - 1].get_pixmap(dpi=FIGURE_DPI, clip=r).tobytes("png")))

        def one(item):
            p, png = item
            path = self.cache / f"figure-{hashlib.sha1(FIGURE.encode() + png).hexdigest()[:16]}.json"
            if path.exists() and not self.force:
                return p, json.loads(path.read_text("utf-8"))["code"]
            code = read_code(self.url, png)
            path.write_text(json.dumps({"code": code}, ensure_ascii=False), "utf-8")
            return p, code

        if todo:
            log(f"  识别插图中的代码（{len(todo)} 张图）...")
        with cf.ThreadPoolExecutor(self.parallel) as pool:
            for p, code in pool.map(one, todo):
                if code:
                    self.code.setdefault(p, []).append(code)

    def source(self, pages):
        parts = []
        for p in pages:
            parts.append(self.texts[p])
            parts += [f"【图中代码】\n```\n{c}\n```" for c in self.code.get(p, [])]
        return "\n\n".join(parts)

    def piece(self, chapter, pages):
        """Translate/explain some pages; split in half and retry if the answer was cut off."""
        source = self.source(pages)
        template = TRANSLATE if self.mode == "translate" else EXPLAIN
        prompt = template.format(book=self.pdf.stem, chapter=chapter["short"],
                                 pages=page_label(pages), terms=self.terms, text=source)
        r = self._cached_call(self.mode, prompt)
        if r["finish"] == "length" and len(pages) > 1:
            half = len(pages) // 2
            return self.piece(chapter, pages[:half]) + self.piece(chapter, pages[half:])
        body, notes = (self.fix_english(t, source) for t in _split_explanation(r["text"]))
        if r["finish"] == "length":
            body += "\n\n*（这一页的输出过长，被截断了。）*"
        elif r["finish"] == "repeat":
            body += "\n\n*（模型在这里开始重复输出，后面的内容已截掉。）*"
        codes = [(p, c) for p in pages for c in self.code.get(p, [])]
        return [{"pages": pages, "body": _demote_headings(body), "notes": notes, "codes": codes}]

    def chapter(self, number, chapter, log):
        pages = list(range(chapter["start"] + 1, chapter["end"] + 2))
        self.figure_code(pages, log)
        groups = chunks(pages, self.texts)
        self.fixes = []
        t0 = time.time()
        results = [None] * len(groups)
        with cf.ThreadPoolExecutor(self.parallel) as pool:
            futures = {pool.submit(self.piece, chapter, g): i for i, g in enumerate(groups)}
            try:
                for done, fut in enumerate(cf.as_completed(futures), 1):
                    i = futures[fut]
                    results[i] = fut.result()
                    log(f"  [{done}/{len(groups)}] PDF 第 {page_label(groups[i])} 页 ✓"
                        f"（{time.time() - t0:.0f} 秒）")
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
        parts = [p for r in results for p in r]

        summary = ""
        notes = "\n\n".join(p["notes"] for p in parts if p["notes"])
        # A chapter guide for a page or two (title page, dedication, ...) only makes the model
        # pad it with generic talk about the whole book, so short parts get none.
        if self.mode == "translate" and notes and chapter["tokens"] >= MIN_SUMMARY_TOKENS:
            summary = self.fix_english(self._cached_call("summary", SUMMARY.format(
                book=self.pdf.stem, chapter=chapter["short"], terms=self.terms, text=notes))["text"], notes)
        if self.fixes:
            n = {k: self.fixes.count(k) for k in ("translated", "kept", "failed")}
            log(f"  夹带的英文单词：{n['translated']} 处译成中文，{n['kept']} 处保留（变量名、术语等）"
                + (f"，{n['failed']} 处修正结果不合格、保持原样" if n["failed"] else ""))

        lines = [f"# {chapter['short']}", "",
                 f"> 来源：{self.pdf.name}，PDF 第 {page_label(pages)} 页。"
                 f"由本地 {self.model} {'翻译并讲解' if self.mode == 'translate' else '整理'}，"
                 "可能有错误，重要内容请对照原文。", ""]
        if summary:
            lines += ["## 本章导读", "", summary, ""]
        lines += ["## 正文" + ("翻译与讲解" if self.mode == "translate" else "笔记"), ""]
        for p in parts:
            lines += [f"<sub>PDF 第 {page_label(p['pages'])} 页</sub>", "", p["body"], ""]
            for page, code in p["codes"]:
                lines += [f"**插图中的代码**（PDF 第 {page} 页，由视觉模型从图片识别，个别字符可能有误）", "",
                          "```cuda", code, "```", ""]
            if p["notes"]:
                lines += ["> **💡 讲解**", ">"] + [f"> {l}" if l else ">" for l in p["notes"].splitlines()] + [""]
        name = f"{number:02d}_{pdf2md._safe_name(chapter['short'], 60)}.md"
        (self.out_dir / name).write_text("\n".join(lines), "utf-8")
        return name


def _split_explanation(text):
    m = re.search(r"^[#>*\s]*【讲解】[*：:\s]*$", text, flags=re.M)
    if not m:
        return text.strip(), ""
    return text[:m.start()].strip(), text[m.end():].strip()


def _demote_headings(text):
    """Book headings become level 3+, below the file's own # and ## headings."""
    return re.sub(r"^(#{1,2})(?=\s)", lambda m: "#" * (len(m.group(1)) + 2), text, flags=re.M)


# ---------------------------------------------------------------- CLI

def resolve_pdf(arg):
    p = Path(arg).expanduser()
    for cand in (p, ROOT / p, ROOT / "library" / p):
        if cand.is_file():
            return cand.resolve()
    sys.exit(f"找不到 PDF：{arg}")


def load_glossary(pdf, arg):
    """Terms from --glossary, else from <book>.glossary.txt next to the PDF if there is one.
    One term per line, e.g. "warp → 线程束"; blank lines and lines starting with # are skipped."""
    path = Path(arg).expanduser() if arg else pdf.with_name(pdf.stem + GLOSSARY_SUFFIX)
    if not path.is_file():
        if arg:
            sys.exit(f"找不到术语表：{arg}")
        return path, []
    lines = (l.strip() for l in path.read_text("utf-8").splitlines())
    return path, [l for l in lines if l and not l.startswith("#")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf")
    ap.add_argument("--list", action="store_true", help="列出章节和预计耗时")
    ap.add_argument("--chapters", help="要处理的章节序号，如 10-12,15，或 all（序号见 --list）")
    ap.add_argument("--mode", choices=["translate", "explain"], default="translate",
                    help="translate = 全文翻译 + 讲解（默认）；explain = 只写中文讲解笔记，快约 3 倍")
    ap.add_argument("--parallel", type=int, default=2, help="同时处理几段（默认 2；llama-server 有 4 个槽位）")
    ap.add_argument("--out", help="输出文件夹（默认 notes/<书名>/）")
    ap.add_argument("--force", action="store_true", help="忽略缓存，重新生成")
    ap.add_argument("--glossary", help=f"术语表文件，每行一条，如 warp → 线程束（默认：PDF 旁边的 <书名>{GLOSSARY_SUFFIX}，有就用）")
    ap.add_argument("--url", default=DEFAULT_URL)
    args = ap.parse_args()

    pdf = resolve_pdf(args.pdf)
    glossary_file, glossary = load_glossary(pdf, args.glossary)
    log = lambda msg: print(msg, flush=True)
    if glossary:
        log(f"术语表：{glossary_file}（{len(glossary)} 条）")
    listing = args.list or not args.chapters
    server = None if listing else start_server(args.url)
    try:
        index = library.find_book(pdf, args.url, None, log)
        chapters = chapters_of(index)
        ratio = 1.3 if args.mode == "translate" else 0.5  # output tokens per source token
        if listing:
            print(f"《{pdf.name}》共 {index['page_count']} 页，{len(chapters)} 章：")
            for i, c in enumerate(chapters, 1):
                mins = c["tokens"] * ratio / OUTPUT_TOK_PER_S / 60 / min(args.parallel, 2) * 1.6
                print(f"{i:3d}. {c['short'][:70]}（PDF 第 {c['start'] + 1}-{c['end'] + 1} 页，"
                      f"约 {c['tokens']:,} tokens，约 {max(1, round(mins))} 分钟）")
            if not args.chapters:
                print("\n用 --chapters 选择章节，例如 --chapters 10-12 或 --chapters all。")
            return
        spec = f"1-{len(chapters)}" if args.chapters.strip().lower() == "all" else args.chapters
        chosen = [i + 1 for i in pdf2md.parse_pages(spec, len(chapters))]
        if args.chapters.strip().lower() == "all":  # lists, not prose: nothing worth translating
            skipped = [n for n in chosen if _NOT_CONTENT.match(chapters[n - 1]["short"])]
            chosen = [n for n in chosen if n not in skipped]
            if skipped:
                log("跳过（封面、目录、索引等）：" + "、".join(chapters[n - 1]["short"] for n in skipped)
                    + "。需要的话可以用 --chapters 单独指定。")

        out_dir = Path(args.out) if args.out else NOTES_DIR / pdf2md._safe_name(pdf.stem, 60)
        out_dir.mkdir(parents=True, exist_ok=True)
        notes = Notes(pdf, index, args.url, args.mode, max(1, args.parallel), out_dir, args.force,
                      glossary)
        written = {}
        index_file = out_dir / "目录.md"
        for f in out_dir.glob("[0-9]*_*.md"):
            written[int(f.name.split("_", 1)[0])] = f.name
        for n in chosen:
            c = chapters[n - 1]
            log(f"第 {n} 章：{c['short']}（PDF 第 {c['start'] + 1}-{c['end'] + 1} 页）")
            written[n] = notes.chapter(n, c, log)
            rows = "\n".join(f"| {i} | {chapters[i - 1]['short']} | {chapters[i - 1]['start'] + 1}–"
                             f"{chapters[i - 1]['end'] + 1} | [{written[i]}](<{written[i]}>) |"
                             for i in sorted(written) if (out_dir / written[i]).exists())
            index_file.write_text(f"# {pdf.stem} 学习笔记\n\n由本地模型（{notes.model}）生成，可能有错误，"
                                  f"重要内容请对照原书。\n\n| # | 章节 | PDF 页码 | 文件 |\n|---|---|---|---|\n"
                                  f"{rows}\n", "utf-8")
            log(f"  → {out_dir / written[n]}")
        log(f"完成。目录：{index_file}")
    except KeyboardInterrupt:
        print("\n已中断。已完成的部分都已缓存，再次运行同样的命令会从断点继续。", file=sys.stderr)
        sys.exit(130)
    except (urllib.error.URLError, ConnectionError) as e:
        print(f"\n和 llama-server 的连接断了（{e}），可能是服务器被关掉了。"
              "已完成的部分都已缓存，再次运行同样的命令会从断点继续。", file=sys.stderr)
        sys.exit(1)
    finally:
        if server:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()

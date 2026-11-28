"""PDF text extraction, cleaning and passage chunking."""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path

import pymupdf

_WS = re.compile(r"[ \t ]+")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_PAGE_NUM = re.compile(r"^\s*(page\s*)?\d{1,4}\s*$", re.I)
# Font-encoding debris: Thai PDFs exported with some fonts insert U+011E/U+011C
# before SARA AM (e.g. "\u0e14\u011e\u0e33" for "\u0e14\u0e33"); private-use glyphs.
_DEBRIS = re.compile("[\u011c\u011e\uf700-\uf8ff]")


@dataclass
class Passage:
    doc_id: str
    idx: int
    page: int          # 1-based page where the passage starts
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def read_pages(path: str | Path) -> list[str]:
    """Return cleaned text for each page of a PDF."""
    with pymupdf.open(path) as doc:
        pages = [clean_page(p.get_text("text")) for p in doc]
    return pages


def clean_page(text: str) -> str:
    text = _DEBRIS.sub("", text.replace("\r", "\n"))
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    lines = []
    for line in text.split("\n"):
        line = _WS.sub(" ", line).strip()
        if not line or _PAGE_NUM.match(line):
            lines.append("")
            continue
        lines.append(line)
    # Re-join wrapped lines into paragraphs; blank lines separate paragraphs.
    paras, cur = [], []
    for line in lines:
        if not line:
            if cur:
                paras.append(" ".join(cur))
                cur = []
        else:
            cur.append(line)
    if cur:
        paras.append(" ".join(cur))
    return "\n".join(paras)


def _words(s: str) -> int:
    """Length in word-equivalents. Thai and Lao do not separate words with
    spaces, so we also count ~6 characters as one word and take the max."""
    return max(len(s.split()), len(s) // 6)


def chunk_pages(doc_id: str, pages: list[str], target_words: int = 160,
                max_words: int = 260, min_words: int = 25) -> list[Passage]:
    """Greedy paragraph packing into passages of roughly `target_words` words.

    Paragraphs are never split unless longer than `max_words`, in which case
    they are cut into sentence groups. Fragments under `min_words` (headers,
    table cells) are merged into the next passage or dropped at the end.
    """
    units: list[tuple[int, str]] = []
    for pno, page in enumerate(pages, start=1):
        for para in page.split("\n"):
            para = para.strip()
            if not para:
                continue
            if _words(para) <= max_words:
                units.append((pno, para))
            else:
                units.extend((pno, s) for s in _split_long(para, target_words))

    passages: list[Passage] = []
    buf: list[str] = []
    buf_page = None
    for pno, text in units:
        if buf_page is None:
            buf_page = pno
        if buf and _words(" ".join(buf)) + _words(text) > max_words:
            passages.append(Passage(doc_id, len(passages), buf_page, " ".join(buf)))
            buf, buf_page = [], pno
        buf.append(text)
        if _words(" ".join(buf)) >= target_words:
            passages.append(Passage(doc_id, len(passages), buf_page, " ".join(buf)))
            buf, buf_page = [], None
    if buf and _words(" ".join(buf)) >= min_words:
        passages.append(Passage(doc_id, len(passages), buf_page, " ".join(buf)))
    return [p for p in passages if _words(p.text) >= min_words and _alpha_ratio(p.text) > 0.5]


def _split_long(para: str, target_words: int) -> list[str]:
    sentences = re.split(r"(?<=[.;:!?])\s+", para)
    out, cur = [], []
    for s in sentences:
        cur.append(s)
        if _words(" ".join(cur)) >= target_words:
            out.append(" ".join(cur))
            cur = []
    if cur:
        out.append(" ".join(cur))
    # A single run-on "sentence" may still be huge (tables): hard-wrap by words.
    final = []
    for s in out:
        if _words(s) <= target_words * 1.5:
            final.append(s)
            continue
        w = s.split()
        if len(w) >= _words(s) // 2:          # spaced script: cut by words
            final.extend(" ".join(w[i:i + target_words]) for i in range(0, len(w), target_words))
        else:                                  # unspaced script: cut by characters
            step = target_words * 6
            final.extend(s[i:i + step] for i in range(0, len(s), step))
    return final


def _alpha_ratio(s: str) -> float:
    letters = sum(ch.isalpha() for ch in s)
    return letters / max(1, len(s.replace(" ", "")))

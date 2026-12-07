"""Split pages into chunks that follow the document's structure and remember their pages.

A chunk never crosses a heading (an article or an annex in EU legislation), is built from whole
lines of text, and records the pages its lines came from, so every answer can cite exact pages.
The heading path ("CHAPTER II · PROHIBITED AI PRACTICES › Article 5 · Prohibited AI practices")
is kept with the chunk and embedded together with its text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ragdocs.pdf import Page

# (level, pattern) pairs. A matching line opens a heading at that level and closes every heading at
# the same or a deeper level. The line after a heading is its title. These patterns fit EU legal
# acts; for other documents pass your own, or an empty tuple for plain size-based chunks.
EU_LEGISLATION_HEADINGS: tuple[tuple[int, str], ...] = (
    (0, r"CHAPTER [IVXLC]+"),
    (0, r"ANNEX [IVXLC]+"),
    (1, r"SECTION \d+"),
    (2, r"Article \d+[a-z]?"),
)

# A line that starts a numbered paragraph or a point: "(12) ", "3. ", "(b) ", "(iv) ".
_MARKER = re.compile(r"^(?:\(\d+\)|\d+\.|\([a-z]{1,2}\)|\([ivxl]+\))\s")
_SENTENCE_END = (".", ";", ":")
# Fallback for PDFs that don't mark soft line wraps: a title ending in one of these words goes on.
_TITLE_JOINERS = frozenset("a an and by for from in into of on or the their to under with".split())


def _continues_title(previous_raw: str, line: str) -> bool:
    """Whether `line` continues a heading title whose last line so far was `previous_raw`.

    pypdf ends a soft-wrapped line with a space, and a complete title without one: in the AI Act
    all 7 titles that wrap end their first line with a space, and none of the other 149 does.
    That catches titles wrapped before a heading-like line ("... in accordance with" / "Article 49").
    """
    if _MARKER.match(line):
        return False
    return previous_raw.endswith(" ") or previous_raw.split()[-1].lower() in _TITLE_JOINERS


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    text: str
    section: str  # the innermost heading, e.g. "Article 99 · Penalties"; empty before the first heading
    context: str  # the whole heading path, joined with " › "
    page_start: int
    page_end: int

    @property
    def pages_label(self) -> str:
        if self.page_start == self.page_end:
            return f"p. {self.page_start}"
        return f"pp. {self.page_start}–{self.page_end}"

    def embedding_text(self) -> str:
        """The text to embed and index: heading path first, so a chunk knows which article it is from."""
        return f"{self.context}\n{self.text}" if self.context else self.text


@dataclass
class _Unit:
    """Consecutive lines that belong together: one sentence, clause or numbered point."""

    path: tuple[str, ...]
    lines: list[tuple[str, int]]  # (line, page number)

    @property
    def words(self) -> int:
        return sum(len(line.split()) for line, _ in self.lines)


def _join_lines(lines: list[str]) -> str:
    text = ""
    for line in lines:
        if not text:
            text = line
        elif text.endswith("-") and text[-2:-1].isalpha() and line[:1].islower():
            text += line  # a word or compound broken at the line end: keep the hyphen, drop the gap
        else:
            text += " " + line
    return text


def _units(pages: list[Page], headings: tuple[tuple[int, str], ...]) -> list[_Unit]:
    compiled = [(level, re.compile(rf"^{pattern}$")) for level, pattern in headings]
    path: list[tuple[int, str]] = []
    units: list[_Unit] = []
    current: _Unit | None = None
    awaiting_title = False
    title_raw: str | None = None  # the last raw line of the title being read, while it may continue
    for page in pages:
        for raw in page.text.splitlines():
            line = " ".join(raw.split())
            if not line:
                continue
            if title_raw is not None:
                if _continues_title(title_raw, line):
                    title_raw = raw
                    lvl, label = path[-1]
                    path[-1] = (lvl, f"{label} {line}")
                    continue
                title_raw = None
            level = next((lvl for lvl, rx in compiled if rx.match(line)), None)
            if level is not None:
                path = [(lvl, label) for lvl, label in path if lvl < level] + [(level, line)]
                current, awaiting_title = None, True
                continue
            if awaiting_title:
                awaiting_title = False
                if not _MARKER.match(line):
                    lvl, label = path[-1]
                    path[-1] = (lvl, f"{label} · {line}")
                    title_raw = raw
                    continue
            previous = current.lines[-1][0] if current else ""
            if current is None or _MARKER.match(line) or previous.endswith(_SENTENCE_END):
                current = _Unit(tuple(label for _, label in path), [])
                units.append(current)
            current.lines.append((line, page.number))
    return units


def _split_long(unit: _Unit, max_words: int) -> list[_Unit]:
    """Split a unit longer than `max_words` at line boundaries, and a single over-long line by words."""
    if unit.words <= max_words:
        return [unit]
    pieces = []
    for line, page in unit.lines:
        words = line.split()
        pieces += [(" ".join(words[i : i + max_words]), page) for i in range(0, len(words), max_words)]
    parts, lines, count = [], [], 0
    for line, page in pieces:
        n = len(line.split())
        if lines and count + n > max_words:
            parts.append(_Unit(unit.path, lines))
            lines, count = [], 0
        lines.append((line, page))
        count += n
    parts.append(_Unit(unit.path, lines))
    return parts


def chunk_pages(
    pages: list[Page],
    doc: str,
    max_words: int = 180,
    overlap_words: int = 0,
    headings: tuple[tuple[int, str], ...] = EU_LEGISLATION_HEADINGS,
) -> list[Chunk]:
    """Pack consecutive units of one section into chunks of at most `max_words` words.

    With `overlap_words` > 0, a chunk starts with the last units of the previous chunk in the same
    section, as long as they add up to no more than `overlap_words` words.
    """
    stem = Path(doc).stem
    chunks: list[Chunk] = []
    buffer: list[_Unit] = []

    def flush() -> None:
        lines = [line for unit in buffer for line in unit.lines]
        pages_used = [page for _, page in lines]
        path = buffer[0].path
        chunks.append(
            Chunk(
                id=f"{stem}:{len(chunks):04d}",
                doc=doc,
                text="\n".join(_join_lines([line for line, _ in unit.lines]) for unit in buffer),
                section=path[-1] if path else "",
                context=" › ".join(path),
                page_start=min(pages_used),
                page_end=max(pages_used),
            )
        )

    def carried_over() -> list[_Unit]:
        kept, words = [], 0
        for unit in reversed(buffer):
            words += unit.words
            if words > overlap_words:
                break
            kept.insert(0, unit)
        return kept if len(kept) < len(buffer) else []

    for big_unit in _units(pages, headings):
        for unit in _split_long(big_unit, max_words):
            if buffer and unit.path != buffer[0].path:
                flush()
                buffer = []
            elif buffer and sum(u.words for u in buffer) + unit.words > max_words:
                flush()
                buffer = carried_over() if overlap_words else []
                while buffer and sum(u.words for u in buffer) + unit.words > max_words:
                    buffer.pop(0)
            buffer.append(unit)
    if buffer:
        flush()
    return chunks

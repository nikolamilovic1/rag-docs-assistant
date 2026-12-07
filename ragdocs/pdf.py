"""Read PDFs page by page and remove running headers and footers."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class Page:
    number: int  # 1-based, the number a PDF viewer shows
    text: str


def _line_keys(line: str, page_number: int) -> list[str]:
    """The line as is, plus one variant per occurrence of this page's number, masked ("51/144" -> "#/144").

    Only the page's own number is masked: masking every number would also merge real headings
    such as "Article 5" and "Article 6" into one repeated line. Each occurrence is masked on its
    own, so on the last page "144/144" still matches the "#/144" of the other pages.
    """
    text = " ".join(line.split())
    keys = [text]
    for match in re.finditer(rf"(?<!\d){page_number}(?!\d)", text):
        keys.append(text[: match.start()] + "#" + text[match.end() :])
    return keys


def strip_running_lines(pages: list[Page], min_share: float = 0.3, min_pages: int = 4) -> list[Page]:
    """Drop running headers and footers: lines that repeat on at least `min_share` of the pages,
    either word for word or apart from the page number.

    Odd and even pages often carry different headers, so each variant appears on only about half
    of the pages; the default share of 0.3 catches both. Page numbers are expected to match the
    PDF's own page order; a document whose printed numbers are offset keeps its numbered footers.
    """
    if len(pages) < min_pages:
        return pages
    counts: Counter[str] = Counter()
    for page in pages:
        counts.update({key for line in page.text.splitlines() if line.strip() for key in _line_keys(line, page.number)})
    threshold = max(min_pages, min_share * len(pages))
    cleaned = []
    for page in pages:
        lines = [
            line
            for line in page.text.splitlines()
            if line.strip() and all(counts[key] < threshold for key in _line_keys(line, page.number))
        ]
        cleaned.append(Page(page.number, "\n".join(lines)))
    return cleaned


_EXPONENT = re.compile(r"^[−-]?\d{1,3}$")
_BASE_TEN = re.compile(r"(?<![\d.,])10$")


def _page_text(page) -> str:
    """The page text as pypdf extracts it, but with powers of ten written as "10^25".

    pypdf drops superscript formatting, so "10²⁵ floating point operations" would come out as
    "1025". A run of digits right after the number 10, set smaller than it and raised above its
    baseline, is an exponent. The visitor sees exactly the pieces extract_text joins.
    """
    parts: list[str] = []
    previous: tuple[str, float, float] | None = None  # text, font size and baseline of the last visible piece

    def visit(text, cm, tm, font, size):
        nonlocal previous
        font_size = size * tm[3] * cm[3]
        baseline = cm[3] * tm[5] + cm[5]
        if (
            previous
            and _EXPONENT.match(text)
            and _BASE_TEN.search(previous[0])
            and font_size < 0.8 * previous[1]
            and baseline > previous[2] + 0.5
        ):
            parts.append("^")
        parts.append(text)
        if text.strip():
            previous = (text, font_size, baseline)

    page.extract_text(visitor_text=visit)
    return "".join(parts)


def read_pdf(path: str | Path) -> list[Page]:
    """Extract the text of every page, without running headers and footers."""
    reader = PdfReader(str(path))
    pages = [Page(i + 1, _page_text(page)) for i, page in enumerate(reader.pages)]
    return strip_running_lines(pages)

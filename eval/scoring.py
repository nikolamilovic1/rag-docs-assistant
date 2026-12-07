"""Scoring for the evaluation set: required facts, refusals, cited pages and retrieved pages.

An answer to an answerable question is correct when it contains every required fact. Each fact is
a group of accepted spellings, compared after normalization, so "EUR 35 000 000", "€35,000,000" and
"35 million euros" all match the fact "35000000", while "135 000 000" does not. An answer to an
unanswerable question is correct only when it is the refusal sentence the prompt asks for.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from ragdocs.rag import is_refusal

QUESTIONS = Path(__file__).with_name("questions.jsonl")

_MILLION = re.compile(r"(\d+(?:[.,]\d+)?)\s*million")
_THOUSANDS_SEPARATOR = re.compile(r"(?<=\d)[ ,](?=\d{3}(?!\d))")
_PERCENT = re.compile(r"(\d)\s*(?:%|percent\b|per cent\b)")


def normalize(text: str) -> str:
    text = text.lower().replace(" ", " ").replace(" ", " ").replace(" ", " ")
    text = text.replace("’", "'").replace("‘", "'").replace("–", "-").replace("‑", "-")
    text = " ".join(text.split())
    text = _THOUSANDS_SEPARATOR.sub("", text)  # "35 000 000" and "35,000,000" -> "35000000"
    text = _MILLION.sub(lambda m: str(round(float(m.group(1).replace(",", ".")) * 1_000_000)), text)
    return _PERCENT.sub(r"\1%", text)  # "7 %" and "7 percent" -> "7%"


def contains(text: str, option: str) -> bool:
    """Whether normalized `text` contains `option`, not as part of a longer number ("7%" is not in "17%")."""
    return re.search(rf"(?<![\d.]){re.escape(normalize(option))}(?!\d)", text) is not None


def missing_facts(answer: str, must_include: list[list[str]]) -> list[str]:
    """The required facts the answer lacks, each named by its first accepted spelling."""
    text = normalize(answer)
    return [group[0] for group in must_include if not any(contains(text, option) for option in group)]


def pages_overlap(start: int, end: int, gold: list[int]) -> bool:
    return any(start <= page <= end for page in gold)


@dataclass
class Item:
    id: str
    question: str
    answer: str
    must_include: list[list[str]]
    pages: list[int]
    answerable: bool


def load_questions(path: Path = QUESTIONS) -> list[Item]:
    with open(path, encoding="utf-8") as f:
        return [Item(**json.loads(line)) for line in f if line.strip()]


@dataclass
class Score:
    id: str
    answerable: bool
    correct: bool
    missing: list[str] = field(default_factory=list)
    refused: bool = False
    cited: bool = False  # the answer cites at least one source
    citation_correct: bool | None = None  # a cited source is on a gold page; None for unanswerable
    hit: bool | None = None  # a retrieved source is on a gold page; None for unanswerable
    reciprocal_rank: float | None = None


def retrieval_metrics(retrieved: list[tuple[int, int]], gold: list[int]) -> tuple[bool, float]:
    """(hit, reciprocal rank) for retrieved (page_start, page_end) ranges, best first."""
    for rank, (start, end) in enumerate(retrieved, start=1):
        if pages_overlap(start, end, gold):
            return True, 1.0 / rank
    return False, 0.0


def score_answer(item: Item, answer: str, cited: list[tuple[int, int]], retrieved: list[tuple[int, int]]) -> Score:
    refused = is_refusal(answer)
    if not item.answerable:
        return Score(item.id, False, correct=refused, refused=refused, cited=bool(cited))
    missing = missing_facts(answer, item.must_include)
    hit, rr = retrieval_metrics(retrieved, item.pages)
    return Score(
        item.id,
        True,
        correct=not missing,
        missing=missing,
        refused=refused,
        cited=bool(cited),
        citation_correct=any(pages_overlap(start, end, item.pages) for start, end in cited),
        hit=hit,
        reciprocal_rank=rr,
    )

"""Answer a question from retrieved sources, and map the answer's [n] citations to pages."""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from typing import Protocol

from ragdocs.llm import OllamaClient
from ragdocs.retrieval import Hit, Retriever

REFUSAL = "I could not find the answer in the documents."

SYSTEM_PROMPT = f"""You answer questions about documents, using only the numbered sources given with the question.

Rules:
- Use only what the sources say. Never add facts from your own knowledge.
- After every sentence, cite the sources it is based on by their numbers in square brackets, like [2] or [1][3].
- Quote numbers, amounts, dates, deadlines and conditions exactly as the sources state them.
- Answer in a few plain sentences, without headings.
- If the sources do not contain the answer, reply with exactly this sentence and nothing else: {REFUSAL}"""

_CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def is_refusal(answer: str) -> bool:
    """The answer is the refusal sentence the prompt asks for, and nothing else (citations aside).

    A rephrased "not found", or a refusal followed by an answer anyway, does not count: both are
    answers, and the evaluation scores them as such.
    """
    text = " ".join(_CITATION.sub(" ", answer).split()).lower().rstrip(".")
    return text == REFUSAL.lower().rstrip(".")


def cited_numbers(answer: str, n_sources: int) -> list[int]:
    """Source numbers cited in the answer, in order of first mention, ignoring numbers out of range."""
    numbers: list[int] = []
    for group in _CITATION.findall(answer):
        for part in re.split(r"[,;]", group):
            n = int(part)
            if 1 <= n <= n_sources and n not in numbers:
                numbers.append(n)
    return numbers


def format_sources(hits: list[Hit]) -> str:
    blocks = []
    for n, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        where = ", ".join(part for part in (chunk.doc, chunk.pages_label, chunk.section) if part)
        blocks.append(f"[{n}] ({where})\n{chunk.text}")
    return "\n\n".join(blocks)


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    user = f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


@dataclass
class Source:
    n: int  # the number the LLM saw, as in [n]
    id: str
    doc: str
    section: str
    page_start: int
    page_end: int
    pages: str  # "p. 51" or "pp. 51–52"
    text: str
    score: float
    cited: bool = False


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Source]
    citations: list[int] = field(default_factory=list)  # the [n] numbers the answer cites
    refused: bool = False
    timings: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def to_sources(hits: list[Hit]) -> list[Source]:
    return [
        Source(
            n=n,
            id=hit.chunk.id,
            doc=hit.chunk.doc,
            section=hit.chunk.section,
            page_start=hit.chunk.page_start,
            page_end=hit.chunk.page_end,
            pages=hit.chunk.pages_label,
            text=hit.chunk.text,
            score=round(hit.score, 4),
        )
        for n, hit in enumerate(hits, start=1)
    ]


class ChatModel(Protocol):
    def chat(self, messages: list[dict]) -> str: ...

    def chat_stream(self, messages: list[dict]) -> Iterator[str]: ...


class OllamaChat:
    """An Ollama chat model with fixed generation options."""

    def __init__(
        self,
        client: OllamaClient,
        model: str,
        temperature: float = 0.0,
        num_ctx: int = 4096,
        keep_alive: str = "30m",
        num_thread: int | None = None,
        max_tokens: int = 512,
    ):
        self.client = client
        self.model = model
        self.options = {"temperature": temperature, "num_ctx": num_ctx, "num_predict": max_tokens, "seed": 0}
        if num_thread:
            self.options["num_thread"] = num_thread
        self.keep_alive = keep_alive

    @classmethod
    def from_settings(cls, client: OllamaClient, settings) -> OllamaChat:
        return cls(
            client,
            settings.llm_model,
            settings.temperature,
            settings.num_ctx,
            settings.keep_alive,
            settings.num_thread,
            settings.max_answer_tokens,
        )

    def chat(self, messages: list[dict]) -> str:
        return self.client.chat(self.model, messages, self.options, self.keep_alive)

    def chat_stream(self, messages: list[dict]) -> Iterator[str]:
        return self.client.chat_stream(self.model, messages, self.options, self.keep_alive)


def fit_prompt(question: str, hits: list[Hit], max_chars: int) -> list[Hit]:
    """The best hits whose prompt stays within `max_chars`; always at least one.

    Ollama silently cuts a prompt longer than its context window, so sources that would not fit
    are dropped here instead, starting with the lowest ranked.
    """
    kept = list(hits)
    while len(kept) > 1 and sum(len(m["content"]) for m in build_messages(question, kept)) > max_chars:
        kept.pop()
    return kept


class RagPipeline:
    def __init__(self, retriever: Retriever, chat_model: ChatModel, top_k: int = 5, max_prompt_chars: int | None = None):
        self.retriever = retriever
        self.chat_model = chat_model
        self.top_k = top_k
        self.max_prompt_chars = max_prompt_chars

    def retrieve(self, question: str, top_k: int | None = None) -> list[Hit]:
        hits = self.retriever.search(question, top_k or self.top_k)
        return fit_prompt(question, hits, self.max_prompt_chars) if self.max_prompt_chars else hits

    def _finish(self, question: str, text: str, sources: list[Source], timings: dict[str, float]) -> Answer:
        text = text.strip()
        refused = is_refusal(text)
        citations = [] if refused else cited_numbers(text, len(sources))
        for source in sources:
            source.cited = source.n in citations
        return Answer(question, text, sources, citations, refused, timings)

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        started = time.perf_counter()
        hits = self.retrieve(question, top_k)
        retrieved = time.perf_counter()
        text = self.chat_model.chat(build_messages(question, hits))
        timings = {"retrieval_s": round(retrieved - started, 3), "generation_s": round(time.perf_counter() - retrieved, 3)}
        return self._finish(question, text, to_sources(hits), timings)

    def ask_stream(self, question: str, top_k: int | None = None) -> Iterator[dict]:
        """Events: one "sources", then "token" events as the answer is generated, then one "answer"."""
        started = time.perf_counter()
        hits = self.retrieve(question, top_k)
        retrieved = time.perf_counter()
        sources = to_sources(hits)
        yield {"type": "sources", "sources": [asdict(s) for s in sources]}
        pieces = []
        for piece in self.chat_model.chat_stream(build_messages(question, hits)):
            pieces.append(piece)
            yield {"type": "token", "text": piece}
        timings = {"retrieval_s": round(retrieved - started, 3), "generation_s": round(time.perf_counter() - retrieved, 3)}
        yield {"type": "answer", **self._finish(question, "".join(pieces), sources, timings).to_dict()}

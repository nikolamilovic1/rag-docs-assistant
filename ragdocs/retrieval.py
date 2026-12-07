"""Dense, keyword (BM25) and hybrid retrieval over the indexed chunks.

Hybrid retrieval fuses the dense and the BM25 rankings with reciprocal rank fusion (RRF). Dense
search finds paraphrases; BM25 finds exact terms that embeddings blur, such as article numbers,
amounts and defined terms.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import snowballstemmer
from rank_bm25 import BM25Okapi

from ragdocs.chunking import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and any are as at be been by can could do does for from had has have how i if in into is it its may "
    "must of on or should such than that the their them then there these they this those to under was what when "
    "where which who whom why will with would".split()
)
_STEMMER = snowballstemmer.stemmer("english")


def tokenize(text: str) -> list[str]:
    """Lowercase word stems without stopwords, so "fines" matches "fine" and "prohibited" matches "prohibition"."""
    return _STEMMER.stemWords([token for token in _TOKEN.findall(text.lower()) if token not in _STOPWORDS])


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # higher is better: cosine similarity, BM25 score or RRF score, depending on the mode


class ChunkStore(Protocol):
    def query(self, embedding: list[float], n: int) -> list[tuple[Chunk, float]]: ...

    def chunks(self) -> list[Chunk]: ...


class _LuceneBM25(BM25Okapi):
    """BM25 with Lucene's IDF, log(1 + (N - n + 0.5) / (n + 0.5)), as in Elasticsearch.

    It stays positive for terms found in most chunks, where the classic formula drops to zero or
    below and rank_bm25 has to patch it.
    """

    def _calc_idf(self, nd: dict) -> None:
        for word, n in nd.items():
            self.idf[word] = math.log(1 + (self.corpus_size - n + 0.5) / (n + 0.5))


class BM25Index:
    def __init__(self, chunks: Sequence[Chunk]):
        self.chunks = list(chunks)
        self._bm25 = _LuceneBM25([tokenize(c.embedding_text()) for c in self.chunks]) if self.chunks else None

    def search(self, query: str, n: int) -> list[Hit]:
        terms = tokenize(query)
        if self._bm25 is None or not terms:
            return []
        scores = self._bm25.get_scores(terms)
        best = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:n]
        return [Hit(self.chunks[i], float(scores[i])) for i in best if scores[i] > 0]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse rankings of ids: each id scores the sum of 1 / (k + rank) over the rankings it appears in."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            scores[key] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class Retriever:
    def __init__(
        self,
        store: ChunkStore,
        embed_query: Callable[[str], list[float]],
        mode: str = "hybrid",
        candidates: int = 30,
    ):
        if mode not in ("hybrid", "dense", "bm25"):
            raise ValueError(f"Unknown retrieval mode {mode!r}; use hybrid, dense or bm25.")
        self.store = store
        self.embed_query = embed_query
        self.mode = mode
        self.candidates = candidates
        self.bm25 = BM25Index(store.chunks())

    @property
    def chunks(self) -> list[Chunk]:
        """Every indexed chunk, in document order."""
        return self.bm25.chunks

    @property
    def size(self) -> int:
        return len(self.bm25.chunks)

    def search(self, query: str, k: int, mode: str | None = None) -> list[Hit]:
        mode = mode or self.mode
        if mode == "bm25":
            return self.bm25.search(query, k)
        dense = self.store.query(self.embed_query(query), max(k, self.candidates) if mode == "hybrid" else k)
        if mode == "dense":
            return [Hit(chunk, score) for chunk, score in dense]
        keyword = self.bm25.search(query, self.candidates)
        chunks = {chunk.id: chunk for chunk, _ in dense} | {hit.chunk.id: hit.chunk for hit in keyword}
        fused = reciprocal_rank_fusion([[chunk.id for chunk, _ in dense], [hit.chunk.id for hit in keyword]])
        return [Hit(chunks[id_], score) for id_, score in fused[:k]]

import hashlib
import math
import re
from pathlib import Path

import pytest

from ragdocs.chunking import Chunk
from ragdocs.pdf import read_pdf

AI_ACT_PDF = Path(__file__).resolve().parents[1] / "data" / "docs" / "eu_ai_act_2024_1689.pdf"


class FakeEmbedder:
    """Deterministic bag-of-words vectors: texts that share words get similar embeddings."""

    dim = 64

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            vector[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


def make_chunk(i: int, text: str, page: int = 1, section: str = "", doc: str = "doc.pdf", page_end: int | None = None) -> Chunk:
    return Chunk(
        id=f"doc:{i:04d}",
        doc=doc,
        text=text,
        section=section,
        context=section,
        page_start=page,
        page_end=page_end or page,
    )


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture(scope="session")
def ai_act_pages():
    return read_pdf(AI_ACT_PDF)

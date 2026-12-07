"""Chunks and their embeddings in a persistent Chroma collection."""

from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from ragdocs.chunking import Chunk


class VectorStore:
    """A Chroma collection of chunks. A rebuild fills a staging collection, which replaces the
    live one only when it is complete, so a failed rebuild leaves the old index in place."""

    def __init__(self, path: str | Path, name: str = "documents"):
        self.path = Path(path)
        self.name = name
        self.staging = f"{name}-staging"
        self._client = chromadb.PersistentClient(path=str(self.path), settings=ChromaSettings(anonymized_telemetry=False))

    def _collection(self):
        return self._client.get_collection(self.name)

    def _names(self) -> set[str]:
        return {c.name for c in self._client.list_collections()}

    def exists(self) -> bool:
        return self.name in self._names()

    def fingerprint(self) -> str | None:
        """What the index was built from, or None if there is no index."""
        if not self.exists():
            return None
        return (self._collection().metadata or {}).get("fingerprint")

    def start_rebuild(self) -> None:
        """Start an empty staging collection; `add` writes to it until `finish_rebuild`."""
        if self.staging in self._names():
            self._client.delete_collection(self.staging)
        self._client.create_collection(self.staging, embedding_function=None, configuration={"hnsw": {"space": "cosine"}})

    def finish_rebuild(self, fingerprint: str) -> None:
        """Replace the live collection with the staging one."""
        if self.exists():
            self._client.delete_collection(self.name)
        self._client.get_collection(self.staging).modify(name=self.name, metadata={"fingerprint": fingerprint})

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Add chunks to the staging collection of the rebuild in progress."""
        self._client.get_collection(self.staging).add(
            ids=[c.id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[
                {"doc": c.doc, "section": c.section, "context": c.context, "page_start": c.page_start, "page_end": c.page_end}
                for c in chunks
            ],
        )

    def count(self) -> int:
        return self._collection().count() if self.exists() else 0

    def query(self, embedding: list[float], n: int) -> list[tuple[Chunk, float]]:
        """The `n` nearest chunks with their cosine similarity, most similar first."""
        result = self._collection().query(
            query_embeddings=[embedding], n_results=n, include=["documents", "metadatas", "distances"]
        )
        rows = zip(result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0])
        return [(_to_chunk(id_, text, meta), 1.0 - distance) for id_, text, meta, distance in rows]

    def chunks(self) -> list[Chunk]:
        """Every chunk in the collection, in document order."""
        if not self.exists():
            return []
        result = self._collection().get(include=["documents", "metadatas"])
        chunks = [_to_chunk(*row) for row in zip(result["ids"], result["documents"], result["metadatas"])]
        return sorted(chunks, key=lambda c: c.id)


def _to_chunk(id_: str, text: str, meta: dict) -> Chunk:
    return Chunk(
        id=id_,
        doc=meta["doc"],
        text=text,
        section=meta["section"],
        context=meta["context"],
        page_start=int(meta["page_start"]),
        page_end=int(meta["page_end"]),
    )

"""Build the search index: PDFs -> pages -> chunks -> embeddings -> Chroma.

    python -m ragdocs.ingest           # build, or skip if the index matches the documents and settings
    python -m ragdocs.ingest --force   # always rebuild

The index remembers a fingerprint of the PDFs, the chunking settings and the embedding model, so
the API container can run this at every start and only pays for embedding when something changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

from ragdocs.chunking import Chunk, chunk_pages
from ragdocs.config import Settings, get_settings
from ragdocs.llm import Embedder, OllamaClient, OllamaError
from ragdocs.pdf import read_pdf
from ragdocs.store import VectorStore

CHUNKER_VERSION = 1  # bump when the chunking logic changes, so existing indexes are rebuilt
BATCH = 32


def find_pdfs(docs_dir: Path) -> list[Path]:
    return sorted(Path(docs_dir).glob("*.pdf"))


def fingerprint(pdfs: list[Path], settings: Settings) -> str:
    digest = hashlib.sha256()
    params = {
        "chunker": CHUNKER_VERSION,
        "max_words": settings.chunk_max_words,
        "overlap_words": settings.chunk_overlap_words,
        "embed_model": settings.embed_model,
    }
    digest.update(json.dumps(params, sort_keys=True).encode())
    for pdf in pdfs:
        digest.update(pdf.name.encode())
        digest.update(hashlib.sha256(pdf.read_bytes()).digest())
    return digest.hexdigest()[:16]


def expected_fingerprint(settings: Settings) -> str | None:
    """The fingerprint an index built now from `settings` would have; None if there are no PDFs."""
    pdfs = find_pdfs(settings.docs_dir)
    return fingerprint(pdfs, settings) if pdfs else None


def load_chunks(pdfs: list[Path], settings: Settings) -> list[Chunk]:
    chunks: list[Chunk] = []
    for pdf in pdfs:
        chunks += chunk_pages(read_pdf(pdf), pdf.name, settings.chunk_max_words, settings.chunk_overlap_words)
    return chunks


def build_index(
    settings: Settings,
    store: VectorStore,
    embed_documents: Callable[[list[str]], list[list[float]]],
    force: bool = False,
    log: Callable[[str], None] = print,
) -> bool:
    """Index every PDF in `settings.docs_dir`. Returns False if the index was already up to date."""
    pdfs = find_pdfs(settings.docs_dir)
    if not pdfs:
        raise FileNotFoundError(f"No PDF files in {settings.docs_dir}.")
    target = fingerprint(pdfs, settings)
    if not force and store.fingerprint() == target:
        log(f"Index is up to date: {store.count()} chunks from {len(pdfs)} PDF(s).")
        return False

    started = time.perf_counter()
    chunks = load_chunks(pdfs, settings)
    log(f"{len(pdfs)} PDF(s) -> {len(chunks)} chunks. Embedding with {settings.embed_model}...")
    store.start_rebuild()
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start : start + BATCH]
        store.add(batch, embed_documents([c.embedding_text() for c in batch]))
        log(f"  {min(start + BATCH, len(chunks))}/{len(chunks)}")
    store.finish_rebuild(target)
    log(f"Indexed {len(chunks)} chunks in {time.perf_counter() - started:.0f} s.")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="rebuild even if the index is up to date")
    args = parser.parse_args(argv)

    settings = get_settings()
    client = OllamaClient(settings.ollama_url, settings.llm_timeout)
    embedder = Embedder(client, settings.embed_model, settings.keep_alive, num_thread=settings.num_thread)
    store = VectorStore(settings.index_dir, settings.collection)
    try:
        build_index(settings, store, embedder.embed_documents, force=args.force)
    except (OllamaError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

import shutil

import pytest

from ragdocs.config import Settings
from ragdocs.ingest import build_index, expected_fingerprint, find_pdfs, fingerprint
from ragdocs.store import VectorStore
from tests.conftest import AI_ACT_PDF


@pytest.fixture
def settings(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    shutil.copy(AI_ACT_PDF, docs / AI_ACT_PDF.name)
    return Settings(docs_dir=docs, index_dir=tmp_path / "index", collection="test-docs", chunk_max_words=300)


def test_build_index_skips_when_nothing_changed(settings, embedder):
    store = VectorStore(settings.index_dir, settings.collection)
    calls = []

    def embed(texts):
        calls.append(len(texts))
        return embedder.embed_documents(texts)

    assert build_index(settings, store, embed, log=lambda _: None) is True
    count = store.count()
    assert count > 300 and sum(calls) == count
    assert store.fingerprint() == fingerprint(find_pdfs(settings.docs_dir), settings)

    assert build_index(settings, store, embed, log=lambda _: None) is False
    assert sum(calls) == count  # nothing embedded the second time

    smaller = settings.model_copy(update={"chunk_max_words": 150})
    assert build_index(smaller, store, embed, log=lambda _: None) is True
    assert store.count() > count


def test_fingerprint_depends_on_the_embedding_model(settings):
    pdfs = find_pdfs(settings.docs_dir)
    other = settings.model_copy(update={"embed_model": settings.embed_model + "-other"})
    assert fingerprint(pdfs, settings) != fingerprint(pdfs, other)


def test_build_index_without_pdfs_fails(tmp_path, embedder):
    settings = Settings(docs_dir=tmp_path, index_dir=tmp_path / "index", collection="test-docs")
    with pytest.raises(FileNotFoundError):
        build_index(settings, VectorStore(settings.index_dir, settings.collection), embedder.embed_documents)


def test_a_failed_rebuild_keeps_the_old_index(settings, embedder):
    store = VectorStore(settings.index_dir, settings.collection)

    def failing_embed(texts):
        raise RuntimeError("Ollama went away")

    with pytest.raises(RuntimeError):
        build_index(settings, store, failing_embed, log=lambda _: None)
    assert store.fingerprint() is None  # nothing half-built went live

    build_index(settings, store, embedder.embed_documents, log=lambda _: None)
    good, count = store.fingerprint(), store.count()
    with pytest.raises(RuntimeError):
        build_index(settings, store, failing_embed, force=True, log=lambda _: None)
    assert (store.fingerprint(), store.count()) == (good, count)


def test_expected_fingerprint_matches_a_fresh_build(settings, embedder):
    store = VectorStore(settings.index_dir, settings.collection)
    build_index(settings, store, embedder.embed_documents, log=lambda _: None)
    assert expected_fingerprint(settings) == store.fingerprint()
    assert expected_fingerprint(settings.model_copy(update={"chunk_max_words": 100})) != store.fingerprint()

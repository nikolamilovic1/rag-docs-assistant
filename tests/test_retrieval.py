import pytest

from ragdocs.retrieval import BM25Index, Retriever, reciprocal_rank_fusion, tokenize
from ragdocs.store import VectorStore
from tests.conftest import make_chunk

CHUNKS = [
    make_chunk(0, "Providers shall keep the technical documentation for 10 years.", page=63, section="Article 18 · Documentation keeping"),
    make_chunk(1, "Non-compliance with the prohibition shall be subject to administrative fines of up to EUR 35 000 000.", page=115, section="Article 99 · Penalties"),
    make_chunk(2, "Deployers shall keep the logs for a period of at least six months.", page=68, section="Article 26 · Obligations of deployers"),
    make_chunk(3, "The Board shall be composed of one representative per Member State.", page=95, section="Article 65 · Board"),
]


@pytest.fixture
def store(tmp_path, embedder):
    store = VectorStore(tmp_path / "index", "test-docs")
    store.start_rebuild()
    store.add(CHUNKS, embedder.embed_documents([c.embedding_text() for c in CHUNKS]))
    store.finish_rebuild("abc123")
    return store


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("What are the fines for prohibited practices?") == ["fine", "prohibit", "practic"]
    assert tokenize("The prohibition of practices") == ["prohibit", "practic"]


def test_reciprocal_rank_fusion_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]], k=60)
    assert [key for key, _ in fused] == ["b", "c", "a", "d"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_bm25_matches_word_forms():
    index = BM25Index(CHUNKS)
    hits = index.search("How high can the fine be?", 2)
    assert hits[0].chunk.id == "doc:0001"
    assert index.search("the of and", 3) == []  # only stopwords


def test_store_round_trip_and_fingerprint(tmp_path, embedder):
    store = VectorStore(tmp_path / "index", "test-docs")
    assert store.fingerprint() is None and store.count() == 0 and store.chunks() == []
    store.start_rebuild()
    store.add(CHUNKS, embedder.embed_documents([c.text for c in CHUNKS]))
    assert store.fingerprint() is None  # still in the staging collection
    store.finish_rebuild("abc123")
    assert store.fingerprint() == "abc123" and store.count() == 4
    assert store.chunks() == CHUNKS
    nearest, similarity = store.query(embedder.embed_query("technical documentation 10 years"), 1)[0]
    assert nearest == CHUNKS[0]
    assert 0 < similarity <= 1


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_retriever_modes_find_the_relevant_chunk(store, embedder, mode):
    retriever = Retriever(store, embedder.embed_query, mode=mode, candidates=4)
    hits = retriever.search("For how long must deployers keep the logs?", 2)
    assert hits[0].chunk.page_start == 68
    assert retriever.size == 4


def test_hybrid_returns_k_unique_chunks(store, embedder):
    hits = Retriever(store, embedder.embed_query, candidates=4).search("fines and logs", 3)
    assert len(hits) == len({h.chunk.id for h in hits}) == 3


def test_retriever_rejects_unknown_mode(store, embedder):
    with pytest.raises(ValueError):
        Retriever(store, embedder.embed_query, mode="magic")

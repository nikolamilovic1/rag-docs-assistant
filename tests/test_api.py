import json
import re
import shutil

import pytest
from fastapi.testclient import TestClient

from ragdocs.config import Settings
from ragdocs.llm import OllamaUnavailable
from ragdocs.main import create_app
from ragdocs.rag import REFUSAL, RagPipeline
from ragdocs.retrieval import Retriever
from ragdocs.store import VectorStore
from tests.conftest import AI_ACT_PDF, make_chunk

CHUNKS = [
    make_chunk(0, "Fines of up to EUR 35 000 000 apply to prohibited practices.", page=115, section="Article 99 · Penalties", doc="act.pdf"),
    make_chunk(1, "Deployers shall keep the logs for at least six months.", page=68, section="Article 26 · Deployers", doc="act.pdf"),
]


class FakeChat:
    reply = "Fines go up to EUR 35 000 000 [1]."
    error: Exception | None = None

    def chat(self, messages):
        if self.error:
            raise self.error
        return self.reply

    def chat_stream(self, messages):
        words = re.split(r"(?<= )", self.reply)  # word by word, spaces kept
        yield words[0]
        if self.error:
            raise self.error  # fails after the answer has started
        yield from words[1:]


class FakeServices:
    def __init__(self, settings, pipeline, models=("test-llm", "test-embed:latest")):
        self.settings = settings
        self.pipeline = pipeline
        self.models = None if models is None else list(models)
        self.store = pipeline.retriever.store if pipeline else VectorStore(settings.index_dir, settings.collection)
        self.index_status = "ok" if pipeline else "missing"

    def load(self):
        pass

    def model_names(self):
        if self.models is None:
            raise OllamaUnavailable("Ollama is not reachable")
        return self.models

    def close(self):
        pass


@pytest.fixture
def settings(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    shutil.copy(AI_ACT_PDF, docs / "act.pdf")
    return Settings(
        docs_dir=docs, index_dir=tmp_path / "index", collection="test-docs", llm_model="test-llm", embed_model="test-embed"
    )


@pytest.fixture
def chat():
    return FakeChat()


@pytest.fixture
def pipeline(settings, embedder, chat):
    store = VectorStore(settings.index_dir, settings.collection)
    store.start_rebuild()
    store.add(CHUNKS, embedder.embed_documents([c.embedding_text() for c in CHUNKS]))
    store.finish_rebuild("fp")
    return RagPipeline(Retriever(store, embedder.embed_query, candidates=2), chat, top_k=2)


def make_client(settings, pipeline, **kwargs) -> TestClient:
    return TestClient(create_app(settings, services_factory=lambda s: FakeServices(s, pipeline, **kwargs)))


def test_health_reports_models_and_chunks(settings, pipeline):
    with make_client(settings, pipeline) as client:
        body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["chunks"] == 2
    assert body["llm_model_available"] and body["embed_model_available"]


def test_health_is_degraded_without_ollama(settings, pipeline):
    with make_client(settings, pipeline, models=None) as client:
        body = client.get("/api/health").json()
    assert body["status"] == "degraded" and "not reachable" in body["ollama"]


def test_ask_returns_answer_citations_and_sources(settings, pipeline):
    with make_client(settings, pipeline) as client:
        response = client.post("/api/ask", json={"question": "How high are the fines?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Fines go up to EUR 35 000 000 [1]."
    assert body["citations"] == [1] and body["refused"] is False
    cited = [s for s in body["sources"] if s["cited"]]
    assert [(s["pages"], s["section"]) for s in cited] == [("p. 115", "Article 99 · Penalties")]


def test_ask_reports_a_refusal(settings, pipeline, chat):
    chat.reply = REFUSAL
    with make_client(settings, pipeline) as client:
        body = client.post("/api/ask", json={"question": "Who developed ChatGPT?"}).json()
    assert body["refused"] is True and body["citations"] == []


def test_ask_stream_sends_ndjson_events(settings, pipeline):
    with make_client(settings, pipeline) as client:
        response = client.post("/api/ask/stream", json={"question": "How high are the fines?"})
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[0]["type"] == "sources"
    assert events[-1]["type"] == "answer" and events[-1]["citations"] == [1]
    assert "".join(e["text"] for e in events if e["type"] == "token") == FakeChat.reply


@pytest.mark.parametrize(
    "error, detail",
    [
        (OllamaUnavailable("Ollama is not reachable"), "Ollama is not reachable"),
        (RuntimeError("bug"), "The answer failed because of an internal error."),
    ],
)
def test_stream_error_after_start_becomes_an_error_event(settings, pipeline, chat, error, detail):
    chat.error = error
    with make_client(settings, pipeline) as client:
        response = client.post("/api/ask/stream", json={"question": "How high are the fines?"})
        events = [json.loads(line) for line in response.text.splitlines()]
        assert events[0]["type"] == "sources" and events[1]["type"] == "token"
        assert events[-1] == {"type": "error", "detail": detail}
        chat.error = None
        assert client.post("/api/ask", json={"question": "Again?"}).status_code == 200  # the slot was released


def test_busy_server_answers_429_and_frees_slots(settings, pipeline):
    one_slot = settings.model_copy(update={"max_concurrent_answers": 1})
    with make_client(one_slot, pipeline) as client:
        for _ in range(2):  # sequential requests each get the slot back
            assert client.post("/api/ask", json={"question": "Fines?"}).status_code == 200
            assert client.post("/api/ask/stream", json={"question": "Fines?"}).status_code == 200
    no_slots = settings.model_copy(update={"max_concurrent_answers": 0})
    with make_client(no_slots, pipeline) as client:
        response = client.post("/api/ask", json={"question": "Fines?"})
    assert response.status_code == 429 and "busy" in response.json()["detail"]


def test_ollama_down_gives_503(settings, pipeline, chat):
    chat.error = OllamaUnavailable("Ollama is not reachable")
    with make_client(settings, pipeline) as client:
        response = client.post("/api/ask", json={"question": "How high are the fines?"})
    assert response.status_code == 503
    assert "not reachable" in response.json()["detail"]


def test_empty_index_gives_503(settings):
    with make_client(settings, None) as client:
        response = client.post("/api/ask", json={"question": "Anything?"})
        assert client.get("/api/health").json()["status"] == "degraded"
    assert response.status_code == 503
    assert "ragdocs.ingest" in response.json()["detail"]


def test_search_and_documents(settings, pipeline):
    with make_client(settings, pipeline) as client:
        hits = client.get("/api/search", params={"q": "logs six months", "k": 1, "mode": "bm25"}).json()
        docs = client.get("/api/documents").json()
        bad_mode = client.get("/api/search", params={"q": "logs", "mode": "magic"})
    assert hits[0]["pages"] == "p. 68"
    assert docs == [{"doc": "act.pdf", "pages": 115, "chunks": 2, "url": "/files/act.pdf"}]
    assert bad_mode.status_code == 422


@pytest.mark.parametrize("body", [{"question": ""}, {"question": "x" * 1001}, {"question": "ok", "top_k": 0}, {}])
def test_invalid_questions_are_rejected(settings, pipeline, body):
    with make_client(settings, pipeline) as client:
        assert client.post("/api/ask", json=body).status_code == 422


def test_ui_and_pdf_files_are_served(settings, pipeline):
    (settings.docs_dir / "notes.txt").write_text("not a document")
    (settings.docs_dir.parent / "secret.txt").write_text("secret")
    with make_client(settings, pipeline) as client:
        page = client.get("/")
        pdf = client.get("/files/act.pdf")
        other = [client.get(path) for path in ("/files/notes.txt", "/files/%2e%2e/secret.txt", "/files/..%2Fsecret.txt")]
    assert page.status_code == 200 and "RAG Docs Assistant" in page.text
    with make_client(settings, pipeline) as client:
        assert client.get("/robots.txt").text == "User-agent: *\nDisallow: /\n"
    assert pdf.status_code == 200 and pdf.content[:5] == b"%PDF-"
    assert all(r.status_code == 404 and b"secret" not in r.content for r in other)


def test_a_stale_index_is_not_served(settings, embedder):
    """An index built with other settings (here, another chunk size) must be rebuilt, not used."""
    from ragdocs.ingest import build_index
    from ragdocs.main import Services

    old = settings.model_copy(update={"chunk_max_words": 300})
    build_index(old, VectorStore(old.index_dir, old.collection), embedder.embed_documents, log=lambda _: None)
    with TestClient(create_app(settings)) as client:
        response = client.post("/api/ask", json={"question": "Fines?"})
        health = client.get("/api/health").json()
    assert response.status_code == 503 and "Rebuild" in response.json()["detail"]
    assert health["index"] == "stale" and health["chunks"] == 0
    assert Services(old).index_status == "ok"

"""FastAPI app: the question-answering API, the PDFs it cites, and a small web UI.

    uvicorn ragdocs.main:app --port 8000
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ragdocs import __version__
from ragdocs.config import Settings, get_settings
from ragdocs.ingest import expected_fingerprint, find_pdfs
from ragdocs.llm import Embedder, OllamaClient, OllamaError, OllamaUnavailable
from ragdocs.rag import OllamaChat, RagPipeline
from ragdocs.retrieval import Retriever
from ragdocs.store import VectorStore

STATIC_DIR = Path(__file__).with_name("static")
log = logging.getLogger("ragdocs")
INDEX_PROBLEMS = {
    "missing": "The index is empty. Build it with `python -m ragdocs.ingest`.",
    "stale": "The index was built from other documents or settings. Rebuild it with `python -m ragdocs.ingest`.",
}


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000, examples=["What is the maximum fine for a prohibited AI practice?"])
    top_k: int | None = Field(default=None, ge=1, le=10, description="number of sources; default from settings")


class SourceOut(BaseModel):
    n: int
    id: str
    doc: str
    section: str
    page_start: int
    page_end: int
    pages: str
    text: str
    score: float
    cited: bool


class AnswerOut(BaseModel):
    question: str
    answer: str
    citations: list[int] = Field(description="numbers of the sources cited in the answer as [n]")
    refused: bool = Field(description="true when the documents do not contain the answer")
    sources: list[SourceOut]
    timings: dict[str, float]


class SearchHit(BaseModel):
    id: str
    doc: str
    section: str
    pages: str
    page_start: int
    page_end: int
    text: str
    score: float


class DocumentOut(BaseModel):
    doc: str
    pages: int
    chunks: int
    url: str


class Services:
    """The Ollama client, the index and the pipeline, shared by all requests."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = OllamaClient(settings.ollama_url, settings.llm_timeout)
        self.store = VectorStore(settings.index_dir, settings.collection)
        self.embedder = Embedder(self.client, settings.embed_model, settings.keep_alive, num_thread=settings.num_thread)
        self.pipeline: RagPipeline | None = None
        self.index_status = "missing"
        self.load()

    def load(self) -> None:
        """Load the index if it matches the documents and settings. Called again on requests until it does."""
        actual = self.store.fingerprint()
        if actual is None:
            self.index_status = "missing"
            return
        if actual != expected_fingerprint(self.settings):
            self.index_status = "stale"
            return
        retriever = Retriever(self.store, self.embedder.embed_query, self.settings.retrieval_mode, self.settings.candidates)
        chat = OllamaChat.from_settings(self.client, self.settings)
        self.pipeline = RagPipeline(retriever, chat, self.settings.top_k, self.settings.max_prompt_chars)
        self.index_status = "ok"

    def model_names(self) -> list[str]:
        return self.client.list_models()

    def close(self) -> None:
        self.client.close()


def create_app(settings: Settings | None = None, services_factory: Callable[[Settings], Services] = Services) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services_factory(settings)
        yield
        app.state.services.close()

    app = FastAPI(
        title="RAG Docs Assistant",
        version=__version__,
        description="Answers questions about PDF documents and cites the pages it used.",
        lifespan=lifespan,
    )

    def services(request: Request) -> Services:
        return request.app.state.services

    def pipeline(svc: Services = Depends(services)) -> RagPipeline:
        if svc.pipeline is None:
            svc.load()
        if svc.pipeline is None:
            raise HTTPException(503, INDEX_PROBLEMS[svc.index_status])
        return svc.pipeline

    # Answers take seconds to minutes on a small machine; beyond this many at once, say so right away.
    answer_slots = threading.BoundedSemaphore(settings.max_concurrent_answers)

    def take_answer_slot() -> None:
        if not answer_slots.acquire(blocking=False):
            raise HTTPException(429, "The assistant is busy answering other questions. Try again in a minute.")

    @app.exception_handler(OllamaUnavailable)
    async def ollama_unavailable(_: Request, exc: OllamaUnavailable) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=503)

    @app.exception_handler(OllamaError)
    async def ollama_error(_: Request, exc: OllamaError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=502)

    @app.get("/api/health")
    def health(svc: Services = Depends(services)) -> dict:
        try:
            names = svc.model_names()
            ollama = "ok"
        except OllamaError as exc:
            names, ollama = [], str(exc)

        def available(model: str) -> bool:
            return model in names or f"{model}:latest" in names

        if svc.pipeline is None:
            svc.load()
        chunks = svc.store.count() if svc.index_status == "ok" else 0
        ready = ollama == "ok" and chunks > 0 and available(svc.settings.llm_model) and available(svc.settings.embed_model)
        return {
            "status": "ok" if ready else "degraded",
            "version": __version__,
            "ollama": ollama,
            "index": svc.index_status,
            "llm_model": svc.settings.llm_model,
            "llm_model_available": available(svc.settings.llm_model),
            "embed_model": svc.settings.embed_model,
            "embed_model_available": available(svc.settings.embed_model),
            "retrieval_mode": svc.settings.retrieval_mode,
            "chunks": chunks,
        }

    @app.get("/api/documents", response_model=list[DocumentOut])
    def documents(rag: RagPipeline = Depends(pipeline)) -> list[DocumentOut]:
        docs: dict[str, DocumentOut] = {}
        for chunk in rag.retriever.chunks:
            entry = docs.setdefault(chunk.doc, DocumentOut(doc=chunk.doc, pages=0, chunks=0, url=f"/files/{chunk.doc}"))
            entry.pages = max(entry.pages, chunk.page_end)
            entry.chunks += 1
        return list(docs.values())

    @app.get("/api/search", response_model=list[SearchHit])
    def search(
        q: str = Query(min_length=1, max_length=1000),
        k: int = Query(5, ge=1, le=50),
        mode: Literal["hybrid", "dense", "bm25"] | None = None,
        rag: RagPipeline = Depends(pipeline),
    ) -> list[SearchHit]:
        """Retrieval only: the chunks the LLM would see for this question."""
        return [
            SearchHit(
                id=h.chunk.id, doc=h.chunk.doc, section=h.chunk.section, pages=h.chunk.pages_label,
                page_start=h.chunk.page_start, page_end=h.chunk.page_end, text=h.chunk.text, score=round(h.score, 4),
            )
            for h in rag.retriever.search(q, k, mode)
        ]

    @app.post("/api/ask", response_model=AnswerOut)
    def ask(body: AskRequest, rag: RagPipeline = Depends(pipeline)) -> dict:
        take_answer_slot()
        try:
            return rag.ask(body.question, body.top_k).to_dict()
        finally:
            answer_slots.release()

    @app.post("/api/ask/stream")
    def ask_stream(body: AskRequest, rag: RagPipeline = Depends(pipeline)) -> StreamingResponse:
        """Newline-delimited JSON events: "sources", then "token" events, then "answer" (or "error")."""
        take_answer_slot()
        events = rag.ask_stream(body.question, body.top_k)
        try:
            first = next(events)  # retrieval runs here, so an unreachable Ollama still gets a 503
        except BaseException:
            answer_slots.release()
            raise

        def lines():
            try:
                yield json.dumps(first, ensure_ascii=False) + "\n"
                for event in events:
                    yield json.dumps(event, ensure_ascii=False) + "\n"
            except OllamaError as exc:
                yield json.dumps({"type": "error", "detail": str(exc)}) + "\n"
            except Exception:
                log.exception("Answer stream failed")
                yield json.dumps({"type": "error", "detail": "The answer failed because of an internal error."}) + "\n"
            finally:
                answer_slots.release()

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    @app.get("/files/{name}", include_in_schema=False)
    def pdf_file(name: str) -> FileResponse:
        """The indexed PDFs, and nothing else from the documents folder."""
        pdfs = {pdf.name: pdf for pdf in find_pdfs(settings.docs_dir)}
        if name not in pdfs:
            raise HTTPException(404, "No such document.")
        return FileResponse(pdfs[name], media_type="application/pdf")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/robots.txt", include_in_schema=False)
    def robots() -> PlainTextResponse:
        # A hosted demo scales to zero when idle; crawlers would keep waking it up, and every wake-up costs.
        return PlainTextResponse("User-agent: *\nDisallow: /\n")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()

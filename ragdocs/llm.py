"""A small client for the Ollama HTTP API: embeddings and chat, with or without streaming."""

from __future__ import annotations

import json
from collections.abc import Iterator

import httpx


class OllamaError(RuntimeError):
    """Ollama answered with an error, for example because a model is not pulled."""


class OllamaUnavailable(OllamaError):
    """Ollama could not be reached or did not answer in time."""


# Several embedding models were trained with a task prefix on queries and documents, and retrieve
# noticeably worse without it. Keys are model names without the tag.
EMBED_PREFIXES: dict[str, tuple[str, str]] = {
    "nomic-embed-text": ("search_query: ", "search_document: "),
    "embeddinggemma": ("task: question answering | query: ", "title: none | text: "),
    "qwen3-embedding": ("Instruct: Given a question, retrieve passages that answer the question\nQuery: ", ""),
    "mxbai-embed-large": ("Represent this sentence for searching relevant passages: ", ""),
}


def embed_prefixes(model: str) -> tuple[str, str]:
    """(query prefix, document prefix) for an embedding model; empty strings if it needs none."""
    return EMBED_PREFIXES.get(model.split(":")[0], ("", ""))


class Embedder:
    """Embeds queries and documents with an Ollama model, adding the model's task prefixes."""

    def __init__(
        self,
        client: OllamaClient,
        model: str,
        keep_alive: str = "30m",
        batch_size: int = 32,
        num_thread: int | None = None,
    ):
        self.client = client
        self.model = model
        self.keep_alive = keep_alive
        self.batch_size = batch_size
        self.options = {"num_thread": num_thread} if num_thread else {}
        self.query_prefix, self.document_prefix = embed_prefixes(model)

    def embed_query(self, text: str) -> list[float]:
        return self.client.embed(self.model, [self.query_prefix + text], self.keep_alive, self.options)[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [self.document_prefix + text for text in texts[start : start + self.batch_size]]
            vectors += self.client.embed(self.model, batch, self.keep_alive, self.options)
        return vectors


class OllamaClient:
    def __init__(self, base_url: str, timeout: float = 600.0, transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self._http = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, connect=5.0),
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def _post(self, path: str, payload: dict) -> dict:
        try:
            response = self._http.post(path, json=payload)
        except httpx.TransportError as exc:  # refused, timed out, or dropped mid-response
            raise OllamaUnavailable(self._unavailable_message(exc)) from exc
        self._raise_for_status(response, payload.get("model"))
        return self._json(response)

    def _unavailable_message(self, exc: Exception) -> str:
        return (
            f"Ollama is not reachable at {self.base_url} or dropped the connection ({type(exc).__name__}). "
            "Start it with `docker compose up -d ollama` or `ollama serve`."
        )

    @staticmethod
    def _json(response: httpx.Response) -> dict:
        try:
            return response.json()
        except ValueError as exc:
            raise OllamaError(f"Ollama sent a response that is not JSON: {response.text[:200]!r}") from exc

    @staticmethod
    def _raise_for_status(response: httpx.Response, model: str | None) -> None:
        if response.status_code < 400:
            return
        try:
            detail = response.json().get("error", response.text)
        except ValueError:
            detail = response.text
        if response.status_code == 404 and model:
            detail = f"{detail}. Pull it with `ollama pull {model}`."
        raise OllamaError(f"Ollama error {response.status_code}: {detail}")

    def list_models(self) -> list[str]:
        try:
            response = self._http.get("/api/tags", timeout=5.0)
        except httpx.TransportError as exc:
            raise OllamaUnavailable(self._unavailable_message(exc)) from exc
        self._raise_for_status(response, None)
        return [m["name"] for m in self._json(response).get("models", [])]

    def embed(self, model: str, texts: list[str], keep_alive: str = "30m", options: dict | None = None) -> list[list[float]]:
        payload = {"model": model, "input": texts, "truncate": True, "keep_alive": keep_alive, "options": options or {}}
        return self._post("/api/embed", payload)["embeddings"]

    def chat(self, model: str, messages: list[dict], options: dict | None = None, keep_alive: str = "30m") -> str:
        payload = {"model": model, "messages": messages, "stream": False, "options": options or {}, "keep_alive": keep_alive}
        return self._post("/api/chat", payload)["message"]["content"]

    def chat_stream(
        self, model: str, messages: list[dict], options: dict | None = None, keep_alive: str = "30m"
    ) -> Iterator[str]:
        """Yield the answer piece by piece as Ollama generates it."""
        payload = {"model": model, "messages": messages, "stream": True, "options": options or {}, "keep_alive": keep_alive}
        try:
            with self._http.stream("POST", "/api/chat", json=payload) as response:
                if response.status_code >= 400:
                    response.read()
                    self._raise_for_status(response, model)
                for line in response.iter_lines():
                    if not line:
                        continue
                    try:
                        part = json.loads(line)
                    except ValueError as exc:
                        raise OllamaError(f"Ollama sent a line that is not JSON: {line[:200]!r}") from exc
                    if "error" in part:
                        raise OllamaError(f"Ollama error: {part['error']}")
                    if text := part.get("message", {}).get("content"):
                        yield text
                    if part.get("done"):
                        return
        except httpx.TransportError as exc:
            raise OllamaUnavailable(self._unavailable_message(exc)) from exc
        raise OllamaUnavailable("Ollama closed the stream before the answer was complete.")

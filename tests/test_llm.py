import json

import httpx
import pytest

from ragdocs.llm import Embedder, OllamaClient, OllamaError, OllamaUnavailable, embed_prefixes


def client_with(handler) -> OllamaClient:
    return OllamaClient("http://ollama.test", transport=httpx.MockTransport(handler))


def test_embed_sends_texts_and_returns_vectors():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})

    vectors = client_with(handler).embed("nomic-embed-text", ["a", "b"])
    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert seen["input"] == ["a", "b"] and seen["model"] == "nomic-embed-text"


def test_chat_returns_the_message_content():
    def handler(request):
        body = json.loads(request.content)
        assert body["stream"] is False and body["options"] == {"temperature": 0}
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "Hello [1]."}, "done": True})

    assert client_with(handler).chat("qwen3:4b-instruct", [{"role": "user", "content": "hi"}], {"temperature": 0}) == "Hello [1]."


def test_chat_stream_yields_pieces_until_done():
    lines = [
        {"message": {"content": "Up to "}, "done": False},
        {"message": {"content": "EUR 35 000 000"}, "done": False},
        {"message": {"content": ""}, "done": True},
    ]

    def handler(request):
        return httpx.Response(200, content="\n".join(json.dumps(line) for line in lines).encode())

    assert list(client_with(handler).chat_stream("m", [])) == ["Up to ", "EUR 35 000 000"]


def test_missing_model_error_says_how_to_pull_it():
    def handler(request):
        return httpx.Response(404, json={"error": "model 'qwen3:4b-instruct' not found"})

    with pytest.raises(OllamaError, match="ollama pull qwen3:4b-instruct"):
        client_with(handler).chat("qwen3:4b-instruct", [])


def test_unreachable_ollama_raises_unavailable():
    def handler(request):
        raise httpx.ConnectError("connection refused")

    client = client_with(handler)
    with pytest.raises(OllamaUnavailable, match="not reachable"):
        client.embed("m", ["x"])
    with pytest.raises(OllamaUnavailable):
        list(client.chat_stream("m", []))
    with pytest.raises(OllamaUnavailable):
        client.list_models()


@pytest.mark.parametrize("error", [httpx.ReadError("connection reset"), httpx.RemoteProtocolError("peer closed")])
def test_a_dropped_connection_raises_unavailable(error):
    def handler(request):
        raise error

    client = client_with(handler)
    with pytest.raises(OllamaUnavailable):
        client.chat("m", [])
    with pytest.raises(OllamaUnavailable):
        list(client.chat_stream("m", []))


def test_bad_responses_raise_clear_errors():
    client = client_with(lambda request: httpx.Response(200, content=b"<html>proxy error</html>"))
    with pytest.raises(OllamaError, match="not JSON"):
        client.chat("m", [])
    with pytest.raises(OllamaError, match="not JSON"):
        list(client.chat_stream("m", []))


def test_a_stream_that_ends_early_raises_unavailable():
    line = json.dumps({"message": {"content": "Up to "}, "done": False})
    client = client_with(lambda request: httpx.Response(200, content=line.encode()))
    pieces = client.chat_stream("m", [])
    assert next(pieces) == "Up to "
    with pytest.raises(OllamaUnavailable, match="before the answer was complete"):
        next(pieces)


def test_embed_prefixes():
    assert embed_prefixes("nomic-embed-text:latest") == ("search_query: ", "search_document: ")
    assert embed_prefixes("some-other-model") == ("", "")


def test_embedder_batches_and_adds_prefixes():
    batches = []

    def handler(request):
        texts = json.loads(request.content)["input"]
        batches.append(texts)
        return httpx.Response(200, json={"embeddings": [[float(len(t))] for t in texts]})

    embedder = Embedder(client_with(handler), "nomic-embed-text", batch_size=2)
    vectors = embedder.embed_documents(["a", "b", "c"])
    assert len(vectors) == 3
    assert batches == [["search_document: a", "search_document: b"], ["search_document: c"]]
    embedder.embed_query("q")
    assert batches[-1] == ["search_query: q"]

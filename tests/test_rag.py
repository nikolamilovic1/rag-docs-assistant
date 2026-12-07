import pytest

from ragdocs.rag import REFUSAL, RagPipeline, build_messages, cited_numbers, fit_prompt, is_refusal
from ragdocs.retrieval import Hit
from tests.conftest import make_chunk

HITS = [
    Hit(make_chunk(0, "Fines of up to EUR 35 000 000 apply.", page=115, section="Article 99 · Penalties", doc="act.pdf"), 0.9),
    Hit(make_chunk(1, "Logs are kept for six months.", page=68, page_end=69, section="Article 26 · Deployers", doc="act.pdf"), 0.5),
]


class FakeRetriever:
    def search(self, query, k, mode=None):
        return HITS[:k]


class FakeChat:
    def __init__(self, reply: str):
        self.reply = reply
        self.messages = None

    def chat(self, messages):
        self.messages = messages
        return self.reply

    def chat_stream(self, messages):
        self.messages = messages
        middle = len(self.reply) // 2
        yield from (self.reply[:middle], self.reply[middle:])


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("Up to EUR 35 000 000 [1].", [1]),
        ("Six months [2]. Fines apply [1][2].", [2, 1]),
        ("Both apply [1, 2].", [1, 2]),
        ("Out of range [3] and [0] are ignored [2].", [2]),
        ("No citation here.", []),
    ],
)
def test_cited_numbers(answer, expected):
    assert cited_numbers(answer, n_sources=2) == expected


@pytest.mark.parametrize(
    "answer, refused",
    [
        (REFUSAL, True),
        (REFUSAL + " [1]", True),
        ("i could not find the answer in the documents", True),
        ("Up to EUR 35 000 000 [1].", False),
        ("The sources do not contain information about GDPR fines.", False),  # rephrased: an answer
        (REFUSAL + " However, GDPR fines go up to EUR 20 000 000.", False),  # refuses, then answers anyway
        ("The capital of Montenegro is Podgorica, although this is not mentioned in the sources.", False),
    ],
)
def test_is_refusal(answer, refused):
    assert is_refusal(answer) is refused


def test_messages_number_the_sources_with_pages_and_sections():
    messages = build_messages("How long are logs kept?", HITS)
    assert messages[0]["role"] == "system" and REFUSAL in messages[0]["content"]
    user = messages[1]["content"]
    assert "[1] (act.pdf, p. 115, Article 99 · Penalties)\nFines of up to EUR 35 000 000 apply." in user
    assert "[2] (act.pdf, pp. 68–69, Article 26 · Deployers)" in user
    assert user.endswith("Question: How long are logs kept?")


def test_ask_maps_citations_to_sources():
    pipeline = RagPipeline(FakeRetriever(), FakeChat("Logs are kept for six months [2]."), top_k=2)
    answer = pipeline.ask("How long are logs kept?")
    assert answer.citations == [2]
    assert not answer.refused
    assert [s.cited for s in answer.sources] == [False, True]
    assert answer.sources[1].pages == "pp. 68–69"
    assert set(answer.timings) == {"retrieval_s", "generation_s"}


def test_a_refusal_cites_nothing():
    pipeline = RagPipeline(FakeRetriever(), FakeChat(REFUSAL + " [1]"), top_k=2)
    answer = pipeline.ask("Who developed ChatGPT?")
    assert answer.refused and answer.citations == []
    assert not any(s.cited for s in answer.sources)


def test_fit_prompt_drops_the_lowest_ranked_sources_that_do_not_fit():
    question = "How long are logs kept?"
    full = sum(len(m["content"]) for m in build_messages(question, HITS))
    assert fit_prompt(question, HITS, full) == HITS
    assert fit_prompt(question, HITS, full - 1) == HITS[:1]
    assert fit_prompt(question, HITS, 10) == HITS[:1]  # always keeps the best source


def test_pipeline_applies_the_prompt_budget():
    chat = FakeChat("Fines apply [1].")
    pipeline = RagPipeline(FakeRetriever(), chat, top_k=2, max_prompt_chars=10)
    answer = pipeline.ask("How high are the fines?")
    assert len(answer.sources) == 1 and "[2]" not in chat.messages[1]["content"]


def test_ask_stream_sends_sources_tokens_and_the_answer():
    pipeline = RagPipeline(FakeRetriever(), FakeChat("Fines go up to EUR 35 000 000 [1]."), top_k=2)
    events = list(pipeline.ask_stream("How high are the fines?"))
    assert events[0]["type"] == "sources" and len(events[0]["sources"]) == 2
    tokens = [e["text"] for e in events if e["type"] == "token"]
    assert "".join(tokens) == "Fines go up to EUR 35 000 000 [1]."
    final = events[-1]
    assert final["type"] == "answer" and final["citations"] == [1] and final["sources"][0]["cited"]

import re

from ragdocs.chunking import Chunk, chunk_pages
from ragdocs.pdf import Page

DOC = """CHAPTER I
GENERAL PROVISIONS
Article 1
Subject matter
1. This is the first paragraph of the first article. It is
short.
2. A second paragraph follows here.
Article 2
Scope
This Regulation applies to providers placing AI systems on the market."""


def pages_of(text: str, split_at: int | None = None) -> list[Page]:
    lines = text.splitlines()
    if split_at is None:
        return [Page(1, text)]
    return [Page(1, "\n".join(lines[:split_at])), Page(2, "\n".join(lines[split_at:]))]


def test_chunks_follow_headings_and_keep_titles():
    chunks = chunk_pages(pages_of(DOC), "act.pdf", max_words=200)
    assert [c.section for c in chunks] == ["Article 1 · Subject matter", "Article 2 · Scope"]
    assert chunks[0].context == "CHAPTER I · GENERAL PROVISIONS › Article 1 · Subject matter"
    assert chunks[0].text == (
        "1. This is the first paragraph of the first article. It is short.\n2. A second paragraph follows here."
    )
    assert chunks[1].embedding_text().startswith("CHAPTER I · GENERAL PROVISIONS › Article 2 · Scope\n")
    assert [c.id for c in chunks] == ["act:0000", "act:0001"]


def test_a_paragraph_across_a_page_break_cites_both_pages():
    chunks = chunk_pages(pages_of(DOC, split_at=5), "act.pdf", max_words=200)
    first = chunks[0]
    assert (first.page_start, first.page_end) == (1, 2)
    assert first.pages_label == "pp. 1–2"
    assert chunks[1].pages_label == "p. 2"


def test_chunks_respect_the_word_limit_and_split_at_paragraphs():
    text = "Article 1\nTitle\n" + "\n".join(f"{i}. " + "word " * 30 + "end." for i in range(1, 7))
    chunks = chunk_pages([Page(1, text)], "act.pdf", max_words=70)
    assert all(len(c.text.split()) <= 70 for c in chunks)
    assert len(chunks) == 3
    assert all(re.match(r"^\d+\. ", line) for c in chunks for line in c.text.splitlines())


def test_a_single_long_paragraph_is_split_at_line_boundaries():
    text = "\n".join(["word " * 20] * 10)  # one 200-word sentence over ten lines, no headings
    chunks = chunk_pages([Page(1, text)], "plain.pdf", max_words=50, headings=())
    assert [len(c.text.split()) for c in chunks] == [40, 40, 40, 40, 40]
    assert all(c.section == "" for c in chunks)


def test_overlap_repeats_the_previous_units_within_a_section():
    text = "Article 1\nTitle\n" + "\n".join(f"Sentence number {i} is here." for i in range(1, 9))
    chunks = chunk_pages([Page(1, text)], "act.pdf", max_words=15, overlap_words=5)
    for previous, current in zip(chunks, chunks[1:]):
        assert current.text.splitlines()[0] == previous.text.splitlines()[-1]


def test_a_wrapped_title_is_not_mistaken_for_a_heading():
    # The title of Annex VIII wraps after "with", so its second line is "Article 49".
    text = (
        "ANNEX VIII\nInformation to be submitted upon registration in accordance with\nArticle 49\n"
        "Section A — Information to be submitted by providers.\n"
        "ANNEX IX\nInformation on testing listed in Annex III in\nrelation to testing in real world conditions\n"
        "The following information shall be provided."
    )
    chunks = chunk_pages([Page(1, text)], "act.pdf")
    assert [c.section for c in chunks] == [
        "ANNEX VIII · Information to be submitted upon registration in accordance with Article 49",
        "ANNEX IX · Information on testing listed in Annex III in relation to testing in real world conditions",
    ]
    assert chunks[0].text == "Section A — Information to be submitted by providers."


def test_titles_wrapped_without_a_joining_word_and_lowercase_body_lines():
    # pypdf ends a soft-wrapped line with a space. ANNEX XII's title wraps after "into their",
    # Article 59's after "regulatory". A body line starting in lowercase must stay in the body.
    text = (
        "ANNEX XII\nTransparency information for providers that integrate the model into their \nAI system\n"
        "The information shall include the following.\n"
        "Article 59\nProcessing of personal data in the AI regulatory \nsandbox\nPersonal data may be processed.\n"
        "Article 60\nTesting\nfollowing a lowercase first line of the body."
    )
    chunks = chunk_pages([Page(1, text)], "act.pdf")
    assert [c.section for c in chunks] == [
        "ANNEX XII · Transparency information for providers that integrate the model into their AI system",
        "Article 59 · Processing of personal data in the AI regulatory sandbox",
        "Article 60 · Testing",
    ]
    assert [c.text for c in chunks] == [
        "The information shall include the following.",
        "Personal data may be processed.",
        "following a lowercase first line of the body.",
    ]


def test_a_single_over_long_line_is_split_by_words():
    chunks = chunk_pages([Page(1, "word " * 500)], "plain.pdf", max_words=180, headings=())
    assert [len(c.text.split()) for c in chunks] == [180, 180, 140]


def test_hyphen_at_line_end_joins_the_word():
    chunks = chunk_pages([Page(1, "A high-\nrisk system is described here.")], "x.pdf", headings=())
    assert chunks[0].text == "A high-risk system is described here."


def test_ai_act_chunks(ai_act_pages):
    chunks = chunk_pages(ai_act_pages, "eu_ai_act_2024_1689.pdf", max_words=180)
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(1 <= c.page_start <= c.page_end <= 144 for c in chunks)
    assert all(len(c.text.split()) <= 180 for c in chunks)
    sections = {c.section for c in chunks}
    assert sum(s.startswith("Article ") for s in sections) == 113
    assert sum(s.startswith("ANNEX ") for s in sections) == 13
    fine = next(c for c in chunks if "EUR 35 000 000" in c.text)
    assert isinstance(fine, Chunk)
    assert fine.section == "Article 99 · Penalties"
    assert fine.pages_label == "p. 115"

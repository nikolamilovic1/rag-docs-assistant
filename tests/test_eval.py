import pytest

from eval.run_eval import summarize
from eval.scoring import Item, load_questions, missing_facts, normalize, retrieval_metrics, score_answer
from ragdocs.rag import REFUSAL


@pytest.mark.parametrize(
    "text, expected",
    [
        ("EUR 35 000 000", "eur 35000000"),
        ("€35,000,000", "€35000000"),
        ("35 million euros", "35000000 euros"),
        ("EUR 7.5 million", "eur 7500000"),
        ("up to 7 % of turnover", "up to 7% of turnover"),
        ("3 percent", "3%"),
        ("2 August 2026", "2 august 2026"),
        ("10 000 registered users", "10000 registered users"),
    ],
)
def test_normalize(text, expected):
    assert normalize(text) == expected


def test_missing_facts_accepts_any_spelling_in_a_group():
    must = [["35000000"], ["7%"]]
    assert missing_facts("Up to €35 million or 7 percent of turnover [1].", must) == []
    assert missing_facts("Up to EUR 35 000 000 [1].", must) == ["7%"]


@pytest.mark.parametrize(
    "answer, must",
    [
        ("Up to EUR 135 000 000 or 17 % [1].", [["35000000"], ["7%"]]),
        ("It applies from 22 August 2026 [1].", [["2 August 2026"]]),
        ("Up to 1.1 % of turnover [1].", [["1%"]]),
        ("At least 100000 users [1].", [["10000"]]),
    ],
)
def test_a_fact_inside_a_longer_number_does_not_count(answer, must):
    assert missing_facts(answer, must) == [group[0] for group in must]


def answerable_item():
    return Item("q", "Max fine?", "35M or 7%", [["35000000"], ["7%"]], [115], True)


def test_score_correct_answer_with_citation_on_the_gold_page():
    score = score_answer(answerable_item(), "EUR 35 000 000 or 7 % [1].", cited=[(115, 115)], retrieved=[(51, 51), (115, 116)])
    assert score.correct and score.cited and score.citation_correct
    assert score.hit and score.reciprocal_rank == 0.5


def test_score_wrong_and_refused_answers():
    assert not score_answer(answerable_item(), "EUR 15 000 000 [1].", [(115, 115)], [(115, 115)]).correct
    refused = score_answer(answerable_item(), REFUSAL, [], [(51, 51)])
    assert refused.refused and not refused.correct and not refused.hit


def test_score_unanswerable_questions():
    item = Item("u", "Who made ChatGPT?", "Not in the document.", [], [], False)
    assert score_answer(item, REFUSAL, [], [(3, 3)]).correct
    assert not score_answer(item, "OpenAI developed ChatGPT.", [], [(3, 3)]).correct
    # Only the refusal sentence counts: a hedged answer that still claims something does not.
    assert not score_answer(item, "OpenAI developed ChatGPT, although the sources do not mention it.", [], []).correct


def test_retrieval_metrics():
    assert retrieval_metrics([(1, 1), (5, 6), (9, 9)], [6]) == (True, 0.5)
    assert retrieval_metrics([(1, 1)], [6]) == (False, 0.0)


def test_summarize():
    item = answerable_item()
    scores = [
        score_answer(item, "EUR 35 000 000 or 7 % [1].", [(115, 115)], [(115, 115)]),
        score_answer(item, "EUR 15 000 000 [1].", [(51, 51)], [(51, 51)]),
        score_answer(Item("u", "?", "", [], [], False), REFUSAL, [], []),
    ]
    summary = summarize(scores, [10.0, 12.0, 14.0])
    assert summary["accuracy"] == 66.7
    assert summary["answerable_accuracy"] == 50.0 and summary["refusal_accuracy"] == 100.0
    assert summary["citation_on_gold_page"] == 50.0 and summary["median_latency_s"] == 12.0


def test_question_set_is_well_formed():
    items = load_questions()
    assert 20 <= len(items) <= 30
    assert len({i.id for i in items}) == len(items)
    for item in items:
        assert item.question.endswith("?")
        if item.answerable:
            assert item.pages and item.must_include and all(item.must_include)
            assert all(1 <= p <= 144 for p in item.pages)
        else:
            assert not item.pages and not item.must_include
    assert sum(not i.answerable for i in items) >= 3


def test_gold_pages_contain_every_required_fact(ai_act_pages):
    """Guards the evaluation set itself: each required fact must appear on the pages marked as gold."""
    for item in load_questions():
        if item.answerable:
            text = " ".join(ai_act_pages[p - 1].text for p in item.pages)
            assert missing_facts(text, item.must_include) == [], item.id

# Check the evidence and token metrics with small examples.

import pytest

from evaluation.lecture_metrics import retrieval_metrics, token_overlap
from evaluation.lecture_readers import subject_windows


def test_retrieval_counts_original_paragraphs_once():
    hops = [{"retrieved": ["scope/1_0", "scope/2"]}, {"retrieved": ["scope/1_1", "scope/3"]}]
    scores = retrieval_metrics(hops, {2, 3})
    assert scores["returned_at_5"] == 3
    assert scores["precision_at_5"] == pytest.approx(2 / 3)
    assert scores["recall_at_1"] == 0
    assert scores["recall_at_3"] == 1
    assert scores["rr"] == 0.5


def test_answer_overlap_counts_repeated_tokens_and_aliases():
    assert token_overlap("red red key", ["red key"]) == pytest.approx((2 / 3, 1, 0.8))
    assert token_overlap("HBU", ["Houston Baptist University", "HBU"]) == (1, 1, 1)
    assert token_overlap("", ["Houston"]) == (0, 0, 0)


def test_pronoun_window_requires_the_previous_subject():
    docs = [
        {"document_id": "scope/1", "content": "The Collegian is a publication of the university. It was founded in 1963."},
        {"document_id": "scope/2", "content": "The university offers degrees. It was founded in 1960."},
    ]
    windows = subject_windows("When was the university founded?", "the university", docs)
    assert [doc["document_id"] for doc in windows] == ["scope/2"]
    assert "1960" in windows[0]["content"]

# Check span abstention and the research scorer without loading models.

import torch

from evaluation.research_methods import best_span
from evaluation.research_metrics import score_row


def test_span_uses_passage_tokens_and_can_abstain():
    # Token 0 is no answer, token 1 is the question, and tokens 2 and 3 are the passage.
    passage = torch.tensor([False, False, True, True])
    logits = torch.tensor([0.0, 20.0, 4.0, 1.0])
    assert best_span(logits, logits, passage)[:2] == (2, 2)

    null_first = torch.tensor([10.0, 20.0, 4.0, 1.0])
    assert best_span(null_first, null_first, passage) is None


def test_official_alias_scoring_keeps_legacy_exact_match():
    question = {
        "answer": "New York City",
        "supporting_indices": [2, 5],
        "decomposition": [
            {"answer": "The Yankees", "paragraph_support_idx": 2},
            {"answer": "New York City", "paragraph_support_idx": 5}
        ]
    }
    row = {
        "answer": "NYC",
        "status": "answered",
        "hops": [
            {"answer": "Yankees", "retrieved": ["scope/2_chunk_0"]},
            {"answer": "NYC", "retrieved": ["scope/4", "scope/5"]}
        ]
    }

    score_row(row, question, ["NYC"])
    assert row["scores"]["final_em"]
    assert not row["scores"]["legacy_final_em"]
    assert row["scores"]["hop_1_em"]
    assert not row["scores"]["correct_chain"]
    assert row["scores"]["complete_evidence"]
    assert row["support_rank"] == [1, 2]
    assert row["token_f1"] == 1.0


# EXIT404 - Real Multi-Hop Integration Test

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from backend.reasoning.multi_hop import (
    run_reasoning,
    get_hint,
    validate_answer
)
from backend.retrieval.real_retriever import real_retrieve
from backend.retrieval import real_retriever


PROJECT_PATH = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = PROJECT_PATH / "data" / "processed" / "musique_questions.jsonl"


def load_question(question_id):
    # Load the original question and its reasoning steps.
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as file:
        for line in file:
            question = json.loads(line)

            if question["question_id"] == question_id:
                return question

    raise ValueError("Question not found: " + question_id)


def paragraph_id(document_id):
    # Example: .../19_chunk_0 -> 19
    return int(document_id.split("/")[-1].split("_chunk_")[0])


def test_multi_hop():
    question = load_question("2hop__10001_33297")

    state = {
        "dataset": "musique",
        "scope_id": question["question_id"],
        "k": 5
    }

    subquestions = [
        step["question"]
        for step in question["decomposition"]
    ]

    result = run_reasoning(
        question["question"],
        subquestions,
        real_retrieve,
        state
    )

    found = {
        paragraph_id(doc["document_id"])
        for doc in result["evidence"]
    }

    required = set(question["supporting_indices"])

    print("\nOriginal question:", question["question"])
    print("Ground-truth answer:", question["answer"])
    print("Reasoning steps:", len(result["hops"]))
    print("Retrieved documents:", len(result["evidence"]))
    print("Required paragraphs:", sorted(required))
    print("Retrieved paragraphs:", sorted(found))
    print("Evidence coverage:", len(required & found), "/", len(required))

    for i, hop in enumerate(result["hops"], start=1):
        print("\nHop", i, ":", hop["question"])
        print("Documents:", len(hop["documents"]))

    assert len(result["hops"]) == 2
    assert result["status"] == "evidence_collected"
    assert result["evidence"]
    assert required.issubset(found), "Missing supporting paragraphs"

    # Validate the known answer against retrieved text.
    answer_found = validate_answer(
        question["answer"],
        result["evidence"]
    )
    print("\nAnswer text found in evidence:", answer_found)

    # Check all three hint levels.
    for attempt in range(1, 4):
        hint = get_hint(result, attempt)
        print("Hint", attempt, ":", hint)
        assert hint

    print("\nEXIT404 real MuSiQue multi-hop test passed!")


def test_level_three_hint_checks_the_clue_preview():
    # The first clue can contain the cabinet code.
    clue = {"document_id": "D01", "content": "The cabinet code is 1987."}
    result = {
        "answer": "1987",
        "evidence": [clue],
        "hops": [{"question": "What opens the cabinet?", "documents": [clue]}]
    }

    assert get_hint(result, 3) == "Review the evidence from the first reasoning step."

    clue["content"] = "Look in the experiment log."
    assert "Look in the experiment log." in get_hint(result, 3)

    result["answer"] = ""
    assert get_hint(result, 3) == "Review the evidence from the first reasoning step."


def test_sentence_ranking_only_reorders_retrieved_clues(monkeypatch):
    question = "When did the museum open?"
    state = {"scope_id": "R01", "allowed_ids": ["D01", "D02"]}
    first = {"document_id": "D01", "content": "The room has a wooden desk."}
    second = {"document_id": "D02", "content": "There is a museum. It opened in 1995."}

    def retrieve(query, search_state):
        assert query == question
        assert search_state == state
        return [first, second]

    def encode(passages, normalize_embeddings):
        assert passages == [question, first["content"], second["content"]]
        assert normalize_embeddings
        return np.array([[1, 0], [0, 1], [1, 0]])

    monkeypatch.setattr(real_retriever, "real_retrieve", retrieve)
    monkeypatch.setattr(real_retriever, "model", SimpleNamespace(encode=encode))

    assert real_retriever.retrieve_by_sentence(question, state) == [second, first]


if __name__ == "__main__":
    test_multi_hop()

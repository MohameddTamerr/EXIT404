
# EXIT404 - Real Dataset Self-Correction Integration Test

import json
from pathlib import Path

from backend.reasoning.self_correction import run_self_correction
from backend.retrieval.real_retriever import real_retrieve


PROJECT_PATH = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = PROJECT_PATH / "data" / "processed" / "musique_questions.jsonl"


def load_question(question_id):
    # Read the real question from the processed MuSiQue dataset.
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as file:
        for line in file:
            question = json.loads(line)
            if question["question_id"] == question_id:
                return question

    raise ValueError("Question not found: " + question_id)


def paragraph_id(document_id):
    # Convert chunk IDs into their original paragraph numbers.
    # Example: .../19_chunk_0 -> 19
    last_part = document_id.split("/")[-1]
    return int(last_part.split("_chunk_")[0])


def evaluate_evidence(documents, state):
    # Use retrieval scores for all three datasets.
    best_score = max(
        (doc["relevance_score"] for doc in documents),
        default=0.0
    )

    passed = bool(documents) and best_score >= state["threshold"]

    return {
        "relevance_score": best_score,
        "faithfulness_score": None,
        "groundedness_score": None,
        "is_sufficient": passed,
        "passed": passed,
        "missing_information": [] if passed else ["More relevant evidence"],
        "feedback": "Evidence accepted" if passed else "More evidence needed",
        "refined_query": None
    }


def refine_query(query, missing_information):
    # Use the feedback from the score check.
    return query + " " + " ".join(missing_information)


def run_test(dataset, scope_id, query, allowed_ids=None,
             threshold=0.3, supporting_indices=None):

    state = {
        "session_id": "integration_test",
        "room_id": scope_id,
        "dataset": dataset,
        "scope_id": scope_id,
        "query": query,
        "allowed_ids": allowed_ids,
        "retry_count": 0,
        "max_retries": 3,
        "threshold": threshold,
        "execution_trace": []
    }

    result = run_self_correction(
        state,
        real_retrieve,
        evaluate_evidence,
        refine_query
    )

    assert result["retrieved_documents"]
    assert result["retry_count"] <= 3
    assert "evaluation_result" in result

    for doc in result["retrieved_documents"]:
        assert doc["scope_id"] == scope_id
        assert doc["document_id"]
        assert doc["content"]

    print("\nDataset:", dataset)
    print("Documents:", len(result["retrieved_documents"]))
    print("Retries:", result["retry_count"])
    print("Score check passed:", result["evaluation_result"]["passed"])
    print("Trace:", result["execution_trace"])

    if dataset == "musique":
        # Check the dataset labels after the retry loop ends.
        required = set(supporting_indices or [])
        found = {
            paragraph_id(doc["document_id"])
            for doc in result["retrieved_documents"]
        }
        print("Required paragraphs:", sorted(required))
        print("Retrieved paragraphs:", sorted(found))
        print("Missing supporting paragraphs:", sorted(required - found))

    return result


if __name__ == "__main__":

    # Test EscapeBench with real scene evidence.
    run_test(
        dataset="escape_bench",
        scope_id="game1-1-easy",
        query="What objects and doors are in the living room?",
        allowed_ids=["escape_bench/game1-1-easy/scene_0"]
    )

    # Test AgentEscapeBench with real tool evidence.
    run_test(
        dataset="agent_escape_bench",
        scope_id="10/skeleton_091c541b_narrative",
        query="How do I XOR two hexadecimal strings?"
    )

    # Test MuSiQue with its real multi-hop question.
    question = load_question("2hop__10001_33297")

    run_test(
        dataset="musique",
        scope_id=question["question_id"],
        query=question["question"],
        supporting_indices=question["supporting_indices"]
    )

    print("\nEXIT404 real-data integration tests completed!")


# Test EXIT404 Self Correction

from backend.reasoning.self_correction import run_self_correction


# Mock retrieval
def mock_retrieve(query, state):
    if query == "Find cabinet clue":
        return [{"document_id": "D01", "content": "The cabinet needs a code."}]

    if query == "Find missing clue":
        return [{"document_id": "D02", "content": "The code is in the experiment log."}]

    return []


# Mock evaluation
def mock_evaluate(documents, state):
    found = {doc["document_id"] for doc in documents}
    missing = list({"D01", "D02"} - found)

    return {
        "relevance_score": 1.0 if documents else 0.0,
        "faithfulness_score": None,
        "groundedness_score": None,
        "is_sufficient": not missing,
        "passed": not missing,
        "missing_information": missing,
        "feedback": "Enough evidence" if not missing else "Missing clues",
        "refined_query": None
    }


# Mock query refinement
def mock_refine(query, missing):
    return "Find missing clue"


# Initial state
state = {
    "session_id": "test_session",
    "room_id": "R01",
    "query": "Find cabinet clue",
    "retry_count": 0,
    "max_retries": 3,
    "execution_trace": []
}


# Run self correction
result = run_self_correction(
    state,
    mock_retrieve,
    mock_evaluate,
    mock_refine
)


# Check results
assert result["evaluation_result"]["passed"]
assert result["evaluation_result"]["is_sufficient"]
assert result["retry_count"] == 1
assert len(result["retrieved_documents"]) == 2
assert result["refined_query"] == "Find missing clue"

assert result["execution_trace"] == [
    "Retrieval",
    "Evaluation",
    "Query Refinement",
    "Retrieval",
    "Evaluation"
]

print("EXIT404 self-correction backend test passed!")

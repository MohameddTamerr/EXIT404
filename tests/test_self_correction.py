
# Test EXIT404 self-correction using mock project components

from backend.reasoning.self_correction import run_self_correction


# Mock retrieval: return one clue per query
def mock_retrieve(query, state):
    if query == "Find cabinet clue":
        return [{"document_id": "D01", "content": "The cabinet needs a code."}]

    if query == "Find missing clue":
        return [{"document_id": "D02", "content": "The code is in the experiment log."}]

    return []


# Mock evaluation: both clues are required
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


# Mock refinement: search for the missing clue
def mock_refine(query, missing):
    return "Find missing clue"


# Initial EXIT404 state
state = {
    "session_id": "test_session",
    "room_id": "R01",
    "query": "Find cabinet clue",
    "retry_count": 0,
    "max_retries": 3,
    "execution_trace": []
}


# Run the workflow
result = run_self_correction(
    state,
    mock_retrieve,
    mock_evaluate,
    mock_refine
)

# Verify the result
assert result["evaluation_result"]["passed"]
assert result["retry_count"] == 1
assert len(result["retrieved_documents"]) == 2

print("EXIT404 self-correction backend test passed!")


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


def test_refines_query_and_finds_missing_clue():
    # Start with a query that finds only the cabinet clue.
    state = {"query": "Find cabinet clue", "max_retries": 3}

    result = run_self_correction(
        state,
        mock_retrieve,
        mock_evaluate,
        mock_refine
    )

    assert result["evaluation_result"]["passed"]
    assert result["retry_count"] == 1
    assert len(result["retrieved_documents"]) == 2


def test_stops_when_evidence_is_missing():
    # Both searches find the same clue, so one clue is still missing.
    state = {"query": "Find missing clue", "max_retries": 1}

    result = run_self_correction(
        state,
        mock_retrieve,
        mock_evaluate,
        mock_refine
    )

    assert not result["evaluation_result"]["passed"]
    assert result["retry_count"] == 1
    assert result["execution_trace"].count("Retrieval") == 2
    assert len(result["retrieved_documents"]) == 1


if __name__ == "__main__":
    test_refines_query_and_finds_missing_clue()
    test_stops_when_evidence_is_missing()
    print("EXIT404 self-correction backend tests passed!")

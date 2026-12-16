
# EXIT404 - Self Correction
# Reuses the correction workflow from Notebook 09

def run_self_correction(state, retrieve_fn, evaluate_fn, refine_fn):
    state = state.copy()

    state["retry_count"] = 0
    state["max_retries"] = min(state.get("max_retries", 3), 3)
    state["refined_query"] = state["query"]
    state["retrieved_documents"] = []
    state.setdefault("execution_trace", [])

    while True:
        # Retrieve clues
        documents = retrieve_fn(state["refined_query"], state)

        # Keep unique documents
        all_docs = state["retrieved_documents"] + documents
        state["retrieved_documents"] = list({
            doc["document_id"]: doc for doc in all_docs
        }.values())

        state["execution_trace"].append("Retrieval")

        # Evaluate the retrieved evidence
        result = evaluate_fn(state["retrieved_documents"], state)
        state["evaluation_result"] = result
        state["execution_trace"].append("Evaluation")

        # Stop when evidence is sufficient
        if result["is_sufficient"]:
            break

        # Stop after 3 retries
        if state["retry_count"] >= state["max_retries"]:
            break

        # Refine the query and retry
        state["refined_query"] = refine_fn(
            state["query"],
            result["missing_information"]
        )

        state["retry_count"] += 1
        state["execution_trace"].append("Query Refinement")

    return state

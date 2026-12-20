
MAX_HOPS = 3


def run_reasoning(query, subquestions, retrieve_fn, state):
    evidence = []
    hops = []

    for question in subquestions[:MAX_HOPS]:
        documents = retrieve_fn(question, state)

        new_documents = [
            doc for doc in documents
            if doc["document_id"] not in {
                item["document_id"] for item in evidence
            }
        ]

        evidence.extend(new_documents)

        hops.append({
            "question": question,
            "documents": new_documents
        })

    return {
        "query": query,
        "answer": "",
        "evidence": evidence,
        "hops": hops,
        "status": "evidence_collected" if evidence else "insufficient_evidence"
    }


def run_sequential_reasoning(query, subquestions, retrieve_fn, answer_fn, state):
    evidence = []
    hops = []
    answers = []

    for question in subquestions[:MAX_HOPS]:
        for i, answer in enumerate(answers, start=1):
            question = question.replace(f"#{i}", answer)

        documents = retrieve_fn(question, state)
        result = answer_fn(question, documents)

        hops.append({
            "question": question,
            "documents": documents,
            "answer": result["answer"],
            "status": result["status"]
        })

        for doc in documents:
            if doc["document_id"] not in {
                item["document_id"] for item in evidence
            }:
                evidence.append(doc)

        if result["status"] != "answered":
            return {
                "query": query,
                "answer": "",
                "evidence": evidence,
                "hops": hops,
                "status": "insufficient_evidence"
            }

        answers.append(result["answer"])

    return {
        "query": query,
        "answer": answers[-1] if answers else "",
        "evidence": evidence,
        "hops": hops,
        "status": "answered" if answers else "insufficient_evidence"
    }


def get_hint(result, attempt):
    hops = result["hops"]

    if not hops or not result["evidence"]:
        return "No hint available: not enough evidence."

    level = min(max(attempt, 1), 3)

    if level == 1:
        return "Focus on this question: " + hops[0]["question"]

    if level == 2:
        if len(hops) < 2:
            return "Review the first reasoning step."
        return "Next, investigate: " + hops[1]["question"]

    # Show a clue preview only if we can check it against the answer.
    answer = result.get("answer", "").strip()
    if answer and hops[0]["documents"]:
        text = hops[0]["documents"][0]["content"][:120]
        if answer.lower() not in text.lower():
            return "Evidence clue: " + text + "..."

    return "Review the evidence from the first reasoning step."


def validate_answer(answer, evidence):
    if not answer or not evidence:
        return False

    return any(
        answer.lower() in doc["content"].lower()
        for doc in evidence
    )

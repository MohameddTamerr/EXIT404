
# EXIT404 - Multi-Hop Reasoning
# Backend version of Notebook 10

MAX_HOPS = 3


def run_reasoning(query, documents):
    evidence = []
    answer = ""

    for _ in range(MAX_HOPS):
        # Find a matching clue
        matches = [
            doc for doc in documents
            if query.lower() in doc["content"].lower()
            and doc["document_id"] not in [
                clue["document_id"] for clue in evidence
            ]
        ]

        if not matches:
            break

        clue = matches[0]
        evidence.append(clue)
        text = clue["content"]

        # Follow the next clue
        if "year of the " in text:
            query = text.split("year of the ", 1)[1].rstrip(".")
        elif "was called " in text:
            query = text.split("was called ", 1)[1].rstrip(".")
        elif "took place in " in text:
            answer = text.split("took place in ", 1)[1].rstrip(".")
            break
        else:
            break

    return {
        "answer": answer,
        "evidence": evidence,
        "hops": len(evidence),
        "status": "candidate_found" if answer else "insufficient_evidence"
    }


# Give hints without revealing the final answer
def get_hint(result, attempt):
    clues = result["evidence"]

    if result["status"] != "candidate_found" or len(clues) < 3:
        return "No hint available: not enough evidence."

    hints = [
        clues[0]["content"],
        clues[1]["content"],
        "Look for the year mentioned in the final clue."
    ]

    level = min(max(attempt, 1), 3) - 1
    return hints[level]


# Check if evidence supports the answer
def validate_answer(answer, evidence):
    if not answer or not evidence:
        return False

    last_clue = evidence[-1]["content"].lower()
    return last_clue.endswith(f"took place in {answer}.".lower())


import json
import re
from pathlib import Path

from backend.reasoning.multi_hop import run_sequential_reasoning
from backend.reasoning.answer_generator import generate_answer
from backend.retrieval.real_retriever import real_retrieve


def normalize(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


def is_correct(predicted, expected):
    return normalize(predicted) == normalize(expected)


questions = []

path = Path("data/processed/musique_questions.jsonl")

with open(path, encoding="utf-8") as file:
    for line in file:
        item = json.loads(line)

        if (
            item["question_id"].startswith("2hop")
            and len(item["decomposition"]) == 2
        ):
            questions.append(item)

        if len(questions) == 20:
            break


hop1_correct = 0
hop2_correct = 0
final_correct = 0
completed = 0
hop2_evidence_found = 0

for i, item in enumerate(questions, start=1):
    state = {
        "dataset": "musique",
        "scope_id": item["question_id"],
        "k": 5
    }

    result = run_sequential_reasoning(
        item["question"],
        [step["question"] for step in item["decomposition"]],
        real_retrieve,
        generate_answer,
        state
    )

    hops = result["hops"]

    first_answer = hops[0]["answer"] if len(hops) > 0 else ""
    second_answer = hops[1]["answer"] if len(hops) > 1 else ""

    first_ok = is_correct(
        first_answer,
        item["decomposition"][0]["answer"]
    )

    second_ok = is_correct(
        second_answer,
        item["decomposition"][1]["answer"]
    )

    final_ok = is_correct(
        result["answer"],
        item["answer"]
    )

    if len(hops) > 1:
        expected_index = item["decomposition"][1]["paragraph_support_idx"]

        retrieved_indices = {
            int(doc["document_id"].split("/")[-1].split("_")[0])
            for doc in hops[1]["documents"]
        }

        evidence_ok = expected_index in retrieved_indices
    else:
        evidence_ok = False

    hop1_correct += first_ok
    hop2_correct += second_ok
    final_correct += final_ok
    hop2_evidence_found += evidence_ok
    completed += result["status"] == "answered"

    print(
        f"{i:02d}. {item['question_id']} | "
        f"Hop1={first_ok} | "
        f"Hop2Evidence={evidence_ok} | "
        f"Hop2={second_ok} | "
        f"Final={final_ok}"
    )


total = len(questions)


def percentage(count):
    return round(count / total * 100, 2) if total else 0


print("\n--- SEQUENTIAL REASONING EVALUATION ---")
print("Total questions:", total)
print("Hop 1 accuracy:", percentage(hop1_correct), "%")
print("Hop 2 evidence coverage:", percentage(hop2_evidence_found), "%")
print("Hop 2 accuracy:", percentage(hop2_correct), "%")
print("Final Exact Match:", percentage(final_correct), "%")
print("Answer completion:", percentage(completed), "%")

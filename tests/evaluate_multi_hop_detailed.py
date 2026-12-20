
import json
import re
from pathlib import Path

from backend.reasoning.multi_hop import run_reasoning
from backend.reasoning.answer_generator import generate_multi_hop_answer
from backend.retrieval.real_retriever import real_retrieve


def normalize(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


def matches(predicted, expected):
    return normalize(predicted) == normalize(expected)


def paragraph_index(document_id):
    name = document_id.split("/")[-1]
    return int(name.split("_")[0])


path = Path("data/processed/musique_questions.jsonl")
questions = []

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
evidence_covered = 0

for i, question in enumerate(questions, start=1):
    state = {
        "dataset": "musique",
        "scope_id": question["question_id"],
        "k": 5
    }

    reasoning = run_reasoning(
        question["question"],
        [step["question"] for step in question["decomposition"]],
        real_retrieve,
        state
    )

    generated = generate_multi_hop_answer(reasoning["hops"])
    steps = generated["reasoning_steps"]

    hop1_answer = steps[0]["answer"] if len(steps) > 0 else ""
    hop2_answer = steps[1]["answer"] if len(steps) > 1 else ""

    hop1_ok = matches(
        hop1_answer,
        question["decomposition"][0]["answer"]
    )

    hop2_ok = matches(
        hop2_answer,
        question["decomposition"][1]["answer"]
    )

    final_ok = matches(
        generated["answer"],
        question["answer"]
    )

    expected_support = set(question["supporting_indices"])

    retrieved_ids = {
        paragraph_index(doc["document_id"])
        for doc in reasoning["evidence"]
    }

    coverage_ok = expected_support.issubset(retrieved_ids)

    hop1_correct += hop1_ok
    hop2_correct += hop2_ok
    final_correct += final_ok
    evidence_covered += coverage_ok
    completed += generated["status"] == "answered"

    print(
        f"{i:02d}. {question['question_id']} | "
        f"Hop1={hop1_ok} | Hop2={hop2_ok} | "
        f"Evidence={coverage_ok} | Final={final_ok}"
    )


total = len(questions)


def percentage(value):
    return round(value / total * 100, 2) if total else 0


print("\n--- DETAILED EVALUATION ---")
print("Total questions:", total)
print("Hop 1 accuracy:", percentage(hop1_correct), "%")
print("Hop 2 accuracy:", percentage(hop2_correct), "%")
print("Evidence coverage:", percentage(evidence_covered), "%")
print("Final Exact Match:", percentage(final_correct), "%")
print("Answer completion:", percentage(completed), "%")

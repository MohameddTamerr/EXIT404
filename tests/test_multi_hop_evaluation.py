import json
import re
from pathlib import Path


def normalize(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


if __name__ == "__main__":
    # Run the model evaluation only when requested.
    from backend.reasoning.multi_hop import run_reasoning
    from backend.reasoning.answer_generator import generate_multi_hop_answer
    from backend.retrieval.real_retriever import real_retrieve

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

            if len(questions) == 5:
                break


    correct = 0
    completed = 0

    for i, question in enumerate(questions, start=1):
        state = {
            "dataset": "musique",
            "scope_id": question["question_id"],
            "k": 5
        }

        subquestions = [
            step["question"]
            for step in question["decomposition"]
        ]

        reasoning = run_reasoning(
            question["question"],
            subquestions,
            real_retrieve,
            state
        )

        generated = generate_multi_hop_answer(reasoning["hops"])

        expected = question["answer"].strip('"')
        predicted = generated["answer"]

        match = normalize(expected) == normalize(predicted)

        if match:
            correct += 1

        if generated["status"] == "answered":
            completed += 1

        print(f"\nQuestion {i}: {question['question_id']}")
        print("Expected:", expected)
        print("Generated:", predicted)
        print("Status:", generated["status"])
        print("Exact Match:", match)


    total = len(questions)

    print("\n--- EVALUATION SUMMARY ---")
    print("Total questions:", total)
    print("Completed:", completed)
    print("Correct:", correct)
    print("Exact Match:", round(correct / total * 100, 2) if total else 0, "%")

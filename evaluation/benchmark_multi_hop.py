# Compare sequential reasoning methods on the same MuSiQue questions.

import argparse
import json
import re
from pathlib import Path
from time import perf_counter

import psutil
import torch

from backend.reasoning.answer_generator import generate_answer
from backend.reasoning.multi_hop import run_sequential_reasoning
from backend.retrieval.real_retriever import real_retrieve, retrieve_by_sentence
from evaluation.multi_hop_methods import (
    generate_verified_answer,
    retrieve_with_cross_encoder,
    use_answer_model
)


ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "data" / "processed" / "musique_questions.jsonl"
RESULTS = ROOT / "evaluation" / "multi_hop_results"
EXPERIMENTS = {
    "baseline": {},
    "k10": {"k": 10},
    "sentence": {"retrieve": retrieve_by_sentence},
    "verify": {"answer": generate_verified_answer},
    "base": {"model": "google/flan-t5-base"},
    "cross_encoder": {"retrieve": retrieve_with_cross_encoder},
    "combined": {"k": 10, "retrieve": retrieve_by_sentence, "model": "google/flan-t5-base"},
    "sentence_k10": {"k": 10, "retrieve": retrieve_by_sentence}
}


def load_questions(split=None):
    # Use the first 20 two-hop questions, in the original file order.
    questions = []
    with QUESTIONS.open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            if split is not None and item["split"] != split:
                continue
            if item["question_id"].startswith("2hop") and len(item["decomposition"]) == 2:
                questions.append(item)
            if len(questions) == 20:
                return questions
    raise ValueError("The evaluation needs 20 two-hop questions.")


def normalize(text):
    # Use the same exact-match rule as the original evaluation.
    text = re.sub(r"[^\w\s]", "", text.lower())
    return " ".join(text.split())


def predict(question, question_id, subquestions, k, retrieve_fn, answer_fn):
    # The answer function receives only the question and retrieved documents.
    chosen_documents = []

    def answer_with_source(query, documents):
        answer = answer_fn(query, documents)
        chosen_documents.append(answer["supporting_documents"])
        return answer

    state = {"dataset": "musique", "scope_id": question_id, "k": k}
    start = perf_counter()
    result = run_sequential_reasoning(
        question, subquestions, retrieve_fn, answer_with_source, state
    )
    seconds = perf_counter() - start

    hops = []
    for hop, sources in zip(result["hops"], chosen_documents):
        hops.append({
            "question": hop["question"],
            "answer": hop["answer"],
            "retrieved": [doc["document_id"] for doc in hop["documents"]],
            "sources": sources
        })

    return {
        "question_id": question_id,
        "question": question,
        "answer": result["answer"],
        "status": result["status"],
        "hops": hops,
        "seconds": round(seconds, 4)
    }


def score_prediction(prediction, item):
    # Read annotated answers and paragraph IDs after predictions are recorded.
    hop_correct = []
    hop_evidence = []
    all_paragraphs = set()
    for i, step in enumerate(item["decomposition"]):
        hop = prediction["hops"][i] if i < len(prediction["hops"]) else {}
        paragraphs = {
            int(doc_id.split("/")[-1].split("_")[0])
            for doc_id in hop.get("retrieved", [])
        }
        all_paragraphs.update(paragraphs)
        hop_correct.append(normalize(hop.get("answer", "")) == normalize(step["answer"]))
        hop_evidence.append(step["paragraph_support_idx"] in paragraphs)

    prediction["expected_answer"] = item["answer"]
    prediction["expected_hops"] = [step["answer"] for step in item["decomposition"]]
    prediction["expected_paragraphs"] = [
        step["paragraph_support_idx"] for step in item["decomposition"]
    ]
    prediction["scores"] = {
        "hop_1_em": hop_correct[0],
        "hop_2_em": hop_correct[1],
        "final_em": normalize(prediction["answer"]) == normalize(item["answer"]),
        "correct_chain": all(hop_correct),
        "hop_1_evidence": hop_evidence[0],
        "hop_2_evidence": hop_evidence[1],
        "complete_evidence": set(item["supporting_indices"]).issubset(all_paragraphs),
        "completion": prediction["status"] == "answered"
    }


def run_experiment(name, split=None):
    torch.set_num_threads(2)
    settings = EXPERIMENTS[name]
    k = settings.get("k", 5)
    retrieve_fn = settings.get("retrieve", real_retrieve)
    questions = load_questions(split)
    answer_fn = settings.get("answer", generate_answer)

    # Load models and the index before timing the questions.
    start = perf_counter()
    if "model" in settings:
        use_answer_model(settings["model"])
    state = {"dataset": "musique", "scope_id": questions[0]["question_id"], "k": k}
    retrieve_fn("Find a relevant passage.", state)
    warmup_docs = [{"document_id": "warmup", "content": "The library opened in 1995."}]
    answer_fn("When did the library open?", warmup_docs)
    warmup_seconds = perf_counter() - start

    predictions = []
    for item in questions:
        subquestions = [step["question"] for step in item["decomposition"]]
        predictions.append(predict(
            item["question"], item["question_id"], subquestions, k, retrieve_fn, answer_fn
        ))
        print(f"{name} {len(predictions)}/20", flush=True)

    for prediction, item in zip(predictions, questions):
        score_prediction(prediction, item)

    counts = {
        metric: sum(row["scores"][metric] for row in predictions)
        for metric in predictions[0]["scores"]
    }
    total = len(predictions)
    memory = psutil.Process().memory_info()
    summary = {
        "experiment": name,
        "split": questions[0]["split"],
        "k": k,
        "total": total,
        "counts": counts,
        "average_seconds": round(sum(row["seconds"] for row in predictions) / total, 3),
        "warmup_seconds": round(warmup_seconds, 3),
        "working_set_mib": round(memory.rss / 1024**2)
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    filename = name if split is None else f"{name}_{split}"
    path = RESULTS / f"{filename}.json"
    path.write_text(
        json.dumps({"summary": summary, "predictions": predictions}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8"
    )

    for metric, count in counts.items():
        print(f"{metric}: {count}/{total} = {count / total:.0%}")
    print(f"Average seconds: {summary['average_seconds']:.3f}")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--split", choices=["dev"])
    args = parser.parse_args()
    run_experiment(args.experiment, args.split)

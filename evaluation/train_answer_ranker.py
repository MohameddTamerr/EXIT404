# Fit a small answer selector without updating a language model.

import random
import sqlite3
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import psutil
from sklearn.linear_model import LogisticRegression
import torch

from evaluation.accuracy_methods import candidate_features, read_passages, search_passages
from evaluation.accuracy_protocol import DB, RESULTS, SEED, components, passage_signatures, prepare_split
from evaluation.accuracy_benchmark import stamp
from evaluation.benchmark_multi_hop import QUESTIONS
from evaluation.research_benchmark import read_jsonl, write_json
from evaluation.research_metrics import answer_tokens, paragraph_number


TRAIN_SCOPES = 48


def training_questions(limit=TRAIN_SCOPES):
    manifest = prepare_split()
    evaluated = set(manifest["previously_inspected_questions"])
    evaluated.update(scope for ids in manifest["groups"].values() for scope in ids)
    known_components = set().union(*(components(scope) for scope in evaluated))
    eligible = [
        row for row in read_jsonl(QUESTIONS)
        if row["split"] == "train" and len(row["decomposition"]) == 2
        and row["question_id"] not in evaluated
        and not components(row["question_id"]) & known_components
    ]
    eligible.sort(key=lambda row: row["question_id"])
    random.Random(SEED + 11).shuffle(eligible)
    with sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True) as db:
        known_passages = set().union(*(passage_signatures(db, scope) for scope in evaluated))
        train = []
        for row in eligible:
            passages = passage_signatures(db, row["question_id"])
            if passages and not passages & known_passages:
                train.append(row)
            if len(train) == limit:
                return train
    raise ValueError("Too few disjoint training questions")


def collect_features(questions):
    # The training target rewards a correct answer from an annotated source.
    rows = []
    process = psutil.Process()
    peak = round(process.memory_info().rss / 1024**2)
    for item in questions:
        scope = item["question_id"]
        state = {"dataset": "musique", "scope_id": scope, "k": 5}
        first, second = item["decomposition"]
        queries = [first["question"], second["question"].replace("#1", first["answer"])]
        for hop, (query, annotation) in enumerate(zip(queries, (first, second), strict=True), 1):
            docs = search_passages(query, state, "cross", item["question"])
            candidates = read_passages(query, docs)
            for candidate in candidates:
                doc_id = candidate["doc"]["document_id"]
                is_gold = paragraph_number(doc_id) == annotation["paragraph_support_idx"]
                matches = answer_tokens(candidate["answer"]) == answer_tokens(annotation["answer"])
                rows.append({
                    "scope_id": scope, "hop": hop, "question": query, "answer": candidate["answer"],
                    "document_id": doc_id, "features": candidate_features(query, candidate, candidates),
                    "target": int(is_gold and matches)
                })
        peak = max(peak, round(process.memory_info().rss / 1024**2))
    return rows, peak


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    begin = perf_counter()
    questions = training_questions()
    rows, peak = collect_features(questions)
    labels = [row["target"] for row in rows]
    model = LogisticRegression(class_weight="balanced", random_state=SEED, max_iter=300)
    model.fit([row["features"] for row in rows], labels)
    result = {
        "features": ["token_log_score", "reciprocal_rank", "passage_agreement", "type_match", "answer_length"],
        "weights": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "training_scope_ids": [row["question_id"] for row in questions],
        "candidate_rows": len(rows), "positive_rows": sum(labels),
        "sampled_peak_rss_mib": peak,
        "training_seconds": round(perf_counter() - begin, 3),
        "training_oracle_prefix": "The annotated first answer constructs only the second-hop training input.",
        "trainer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        **stamp(),
    }
    write_json(RESULTS / "ranker.json", result)
    write_json(RESULTS / "ranker_training.json", rows)
    print(result)


if __name__ == "__main__":
    main()

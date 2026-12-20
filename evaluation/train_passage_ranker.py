# Fit a small retrieval reranker using labeled training questions only.

from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import psutil
from sklearn.linear_model import LogisticRegression
import torch

from backend.retrieval.real_retriever import real_retrieve
from evaluation.accuracy_benchmark import stamp
from evaluation.accuracy_methods import PASSAGE_FEATURES, passage_features, prepare_titles
from evaluation.accuracy_protocol import RESULTS, SEED
from evaluation.benchmark_multi_hop import QUESTIONS
from evaluation.research_benchmark import write_json
from evaluation.research_metrics import paragraph_number
from evaluation.train_answer_ranker import training_questions


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    start = perf_counter()
    cpu_start = process_time()
    questions = training_questions(120)
    scopes = {item["question_id"] for item in questions}
    prepare_titles(QUESTIONS.with_name("musique_documents.jsonl"), scopes)
    process = psutil.Process()
    peak = process.memory_info().rss
    rows = []
    for item in questions:
        scope = item["question_id"]
        first, second = item["decomposition"]
        queries = [first["question"], second["question"].replace("#1", first["answer"])]
        for hop, (query, annotation) in enumerate(zip(queries, (first, second), strict=True), 1):
            docs = real_retrieve(query, {"dataset": "musique", "scope_id": scope, "k": 20})
            if not docs:
                continue
            for doc, feature in zip(docs, passage_features(query, docs), strict=True):
                rows.append({
                    "scope": scope, "hop": hop, "document_id": doc["document_id"], "features": feature,
                    "target": int(paragraph_number(doc["document_id"]) == annotation["paragraph_support_idx"])
                })
        peak = max(peak, process.memory_info().rss)
    labels = [item["target"] for item in rows]
    model = LogisticRegression(class_weight="balanced", random_state=SEED, max_iter=300)
    model.fit([item["features"] for item in rows], labels)
    result = {
        "features": PASSAGE_FEATURES, "weights": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]), "training_scope_ids": sorted(scopes),
        "feature_rows": len(rows), "positive_rows": sum(labels),
        "training_wall_seconds": round(perf_counter() - start, 3),
        "training_cpu_seconds": round(process_time() - cpu_start, 3),
        "sampled_peak_rss_mib": round(peak / 1024**2),
        "trainer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), **stamp()
    }
    write_json(RESULTS / "passage_ranker.json", result)
    write_json(RESULTS / "passage_ranker_training.json", rows)
    print(result)


if __name__ == "__main__":
    main()

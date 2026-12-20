"""Held-out retrieval ablation with per-hop metrics and paired bootstrap CIs.

Protocol
--------
* Tuning split: a deterministic hop-stratified sample of labeled MuSiQue *train*
  questions (exact-question duplicates of dev questions are excluded).
* Test split: every labeled answerable MuSiQue *dev* question.
* Hybrid RRF weights are selected on the tuning split only. The test split is
  never used to choose a configuration.
* All encoders/rerankers are used off the shelf (no weight training on MuSiQue).

Run from the repository root::

    .venv/Scripts/python.exe evaluation/retrieval_enhancement.py
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import platform
from pathlib import Path
import random
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.retrieval.notebook_retriever import (  # noqa: E402
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANKER_MODEL,
    LEGACY_EMBEDDING_MODEL,
    NotebookRetriever,
)


CUTOFFS = (1, 3, 5, 10)
METRICS = (
    "precision_at_1",
    "precision_at_3",
    "precision_at_5",
    "precision_at_10",
    "recall_at_1",
    "recall_at_3",
    "recall_at_5",
    "recall_at_10",
    "mrr_at_10",
    "ndcg_at_10",
    "all_evidence_at_5",
    "all_evidence_at_10",
)
KEY_METRICS = (
    "precision_at_5",
    "recall_at_5",
    "all_evidence_at_5",
    "all_evidence_at_10",
    "mrr_at_10",
    "ndcg_at_10",
)
HOP_METRICS = (
    "precision_at_5",
    "recall_at_5",
    "all_evidence_at_5",
    "all_evidence_at_10",
    "ndcg_at_10",
)
DELTA_METRICS = (
    "precision_at_5",
    "recall_at_5",
    "all_evidence_at_5",
    "all_evidence_at_10",
    "ndcg_at_10",
)
DEFAULT_SEMANTIC_WEIGHTS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
DEFAULT_BM25_WEIGHTS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


# ------------------------------------------------------------------ loading
def read_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as rows:
        return [json.loads(line) for line in rows if line.strip()]


def normalized_words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", text.casefold()))


def hop_count(question: dict) -> int:
    return max(1, len(question.get("decomposition") or []))


def _allocate(total: int, weights: dict[int, int]) -> dict[int, int]:
    size = sum(weights.values())
    if not total or not size:
        return {key: 0 for key in weights}
    target = min(total, size)
    raw = {key: count / size * target for key, count in weights.items()}
    allocation = {key: int(value) for key, value in raw.items()}
    remaining = target - sum(allocation.values())
    order = sorted(weights, key=lambda key: (-(raw[key] - allocation[key]), key))
    for key in order[:remaining]:
        allocation[key] += 1
    return allocation


def stratified_sample(
    rows: list[dict], count: int, seed: int, *,
    exclude_ids: set[str] | None = None, exclude_texts: set[tuple[str, ...]] | None = None,
) -> list[dict]:
    exclude_ids = exclude_ids or set()
    exclude_texts = exclude_texts or set()
    pool = [
        question for question in rows
        if question["question_id"] not in exclude_ids
        and normalized_words(question["question"]) not in exclude_texts
    ]
    groups: dict[int, list[dict]] = {}
    for question in pool:
        groups.setdefault(hop_count(question), []).append(question)
    allocation = _allocate(count, {hops: len(group) for hops, group in groups.items()})
    rng = random.Random(seed)
    chosen: list[dict] = []
    for hops in sorted(groups):
        group = sorted(groups[hops], key=lambda item: item["question_id"])
        rng.shuffle(group)
        chosen.extend(group[:allocation[hops]])
    return sorted(chosen, key=lambda item: item["question_id"])


def load_records(retriever: NotebookRetriever, questions: list[dict]) -> list[dict]:
    records = []
    started = time.time()
    for index, question in enumerate(questions, start=1):
        chunks, paragraphs = retriever.musique_scope(question["question_id"])
        prefix = f"musique/{question['split']}/{question['question_id']}/"
        gold = {f"{prefix}{paragraph}" for paragraph in question["supporting_indices"]}
        available = {paragraph.document_id for paragraph in paragraphs}
        if not gold <= available:
            missing = sorted(gold - available)[:3]
            raise ValueError(f"Lookup is missing labeled evidence for {question['question_id']}: {missing}")
        records.append({
            "scope": question["question_id"],
            "question": question,
            "hops": hop_count(question),
            "gold": gold,
            "chunks": chunks,
            "paragraphs": paragraphs,
        })
        if index % 500 == 0:
            print(f"  loaded {index}/{len(questions)} scopes ({time.time() - started:.1f}s)", flush=True)
    print(f"  loaded {len(questions)} scopes in {time.time() - started:.1f}s", flush=True)
    return records


# ----------------------------------------------------------- vector cache
def _paragraph_cache_key(records: list[dict]) -> str:
    layout = [
        [record["scope"], [paragraph.document_id for paragraph in record["paragraphs"]]]
        for record in records
    ]
    payload = json.dumps(layout, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _split_vectors(records: list[dict], matrix: np.ndarray) -> dict[str, np.ndarray]:
    vectors: dict[str, np.ndarray] = {}
    offset = 0
    for record in records:
        count = len(record["paragraphs"])
        vectors[record["scope"]] = np.asarray(matrix[offset:offset + count], dtype=np.float32)
        offset += count
    return vectors


def prepare_scope_vectors(
    retriever: NotebookRetriever, records: list[dict], split_name: str,
    cache_dir: Path, batch_size: int,
) -> dict[str, np.ndarray]:
    key = _paragraph_cache_key(records)
    slug = retriever.embedding_model.replace("/", "__").replace("\\", "__")
    cache_dir.mkdir(parents=True, exist_ok=True)
    vector_path = cache_dir / f"paragraphs-{slug}-{split_name}.npy"
    meta_path = cache_dir / f"paragraphs-{slug}-{split_name}.json"
    expected_rows = sum(len(record["paragraphs"]) for record in records)
    if vector_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            matrix = np.load(vector_path)
            if (meta.get("key") == key and meta.get("model") == retriever.embedding_model
                    and matrix.shape[0] == expected_rows):
                print(f"  loaded cached paragraph vectors: {vector_path.name} ({matrix.shape})", flush=True)
                return _split_vectors(records, matrix)
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    texts = [paragraph.text for record in records for paragraph in record["paragraphs"]]
    print(f"  encoding {len(texts)} paragraphs with {retriever.embedding_model} ...", flush=True)
    started = time.time()
    matrix = retriever.encode_queries(texts, batch_size=batch_size)
    print(f"  encoded {matrix.shape} in {time.time() - started:.1f}s", flush=True)
    np.save(vector_path, matrix)
    meta_path.write_text(json.dumps({
        "model": retriever.embedding_model, "split": split_name, "key": key,
        "rows": int(matrix.shape[0]), "dimension": int(matrix.shape[1]),
    }, indent=2), encoding="utf-8")
    return _split_vectors(records, matrix)


# --------------------------------------------------------------- rankings
def compute_base_rankings(
    records: list[dict], primary: NotebookRetriever, legacy: NotebookRetriever,
    primary_vectors: dict[str, np.ndarray],
) -> None:
    questions = [record["question"]["question"] for record in records]
    print("  encoding queries for semantic rankers ...", flush=True)
    primary_q = primary.encode_queries(questions, batch_size=128)
    legacy_q = legacy.encode_queries(questions, batch_size=128)
    for record in records:
        primary.prime_scope_vectors(record["scope"], primary_vectors[record["scope"]])
    started = time.time()
    for index, record in enumerate(records, start=1):
        scope = record["scope"]
        query = record["question"]["question"]
        chunks = record["chunks"]
        paragraphs = record["paragraphs"]
        record["evidence"] = {paragraph.document_id: paragraph for paragraph in paragraphs}
        record["rankings"] = {
            "bm25_legacy": [
                document.document_id
                for document, _ in primary.bm25_musique_ranking(
                    scope, query, chunks=chunks, paragraphs=paragraphs)
            ],
            "bm25_paragraph": [
                document.document_id
                for document, _ in primary.bm25_paragraph_musique_ranking(query, paragraphs)
            ],
            "semantic_minilm": [
                document.document_id
                for document, _ in legacy.semantic_musique_ranking(
                    scope, query_vector=legacy_q[index - 1], chunks=chunks, paragraphs=paragraphs)
            ],
            "semantic_bge": [
                document.document_id
                for document, _ in primary.semantic_musique_ranking(
                    scope, query_vector=primary_q[index - 1], chunks=chunks, paragraphs=paragraphs)
            ],
        }
        record["chunks"] = None
        record["paragraphs"] = None
        if index % 500 == 0:
            print(f"  ranked {index}/{len(records)} scopes ({time.time() - started:.1f}s)", flush=True)
    print(f"  base rankings done in {time.time() - started:.1f}s", flush=True)


def hybrid_ids(record: dict, semantic_key: str, weights: tuple[float, float]) -> list[str]:
    evidence = record["evidence"]
    semantic = [(evidence[document_id], 0.0) for document_id in record["rankings"][semantic_key]]
    bm25 = [(evidence[document_id], 0.0) for document_id in record["rankings"]["bm25_paragraph"]]
    return [
        document.document_id
        for document, _ in NotebookRetriever.hybrid_musique_ranking(semantic, bm25, weights=weights)
    ]


def build_base_method_rankings(
    records: list[dict], semantic_key: str, selected_weights: tuple[float, float],
) -> dict[str, list[list[str]]]:
    return {
        "bm25_legacy": [record["rankings"]["bm25_legacy"] for record in records],
        "semantic_minilm": [record["rankings"]["semantic_minilm"] for record in records],
        "semantic_bge": [record["rankings"][semantic_key] for record in records],
        "hybrid_equal": [hybrid_ids(record, semantic_key, (1.0, 1.0)) for record in records],
        "hybrid_tuned": [hybrid_ids(record, semantic_key, selected_weights) for record in records],
    }


def rerank_rankings(
    records: list[dict], base_rankings: list[list[str]], retriever: NotebookRetriever,
    depth: int, batch_size: int,
) -> list[list[str]]:
    pairs: list[tuple[str, str]] = []
    layout = []
    for record, ranking in zip(records, base_rankings, strict=True):
        candidates = ranking[:depth]
        start = len(pairs)
        query = record["question"]["question"]
        pairs.extend((query, record["evidence"][document_id].text) for document_id in candidates)
        layout.append((start, candidates, ranking[depth:]))
    print(f"  scoring {len(pairs)} cross-encoder pairs ({retriever.reranker_model}) ...", flush=True)
    started = time.time()
    scores = retriever.score_pairs(pairs, batch_size=batch_size)
    print(f"  reranked {len(pairs)} pairs in {time.time() - started:.1f}s", flush=True)
    results = []
    for _, (start, candidates, tail) in zip(records, layout, strict=True):
        candidate_scores = scores[start:start + len(candidates)]
        order = sorted(range(len(candidates)), key=lambda idx: (-candidate_scores[idx], candidates[idx]))
        results.append([candidates[idx] for idx in order] + list(tail))
    return results


# ----------------------------------------------------------------- metrics
def score_ranking(ranking: list[str], gold: set[str]) -> dict[str, float]:
    ranked = list(dict.fromkeys(ranking))
    result: dict[str, float] = {}
    for cutoff in CUTOFFS:
        hits = len(gold.intersection(ranked[:cutoff]))
        result[f"precision_at_{cutoff}"] = hits / cutoff
        result[f"recall_at_{cutoff}"] = hits / len(gold)
    result["mrr_at_10"] = next(
        (1.0 / (rank + 1) for rank, document_id in enumerate(ranked[:10]) if document_id in gold), 0.0)
    dcg = sum(1.0 / math.log2(rank + 2) for rank, document_id in enumerate(ranked[:10])
              if document_id in gold)
    ideal = sum(1.0 / math.log2(rank + 2) for rank in range(min(len(gold), 10)))
    result["ndcg_at_10"] = dcg / ideal if ideal else 0.0
    result["all_evidence_at_5"] = 1.0 if gold <= set(ranked[:5]) else 0.0
    result["all_evidence_at_10"] = 1.0 if gold <= set(ranked[:10]) else 0.0
    return result


def metric_matrix(rows: list[dict[str, float]]) -> np.ndarray:
    return np.asarray([[row[metric] for metric in METRICS] for row in rows], dtype=np.float64)


def bootstrap_indices(count: int, resamples: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, count, size=(resamples, count), dtype=np.int32)


def summarize_matrix(matrix: np.ndarray, indices: np.ndarray) -> dict[str, dict]:
    summary = {}
    for column, metric in enumerate(METRICS):
        values = matrix[:, column]
        boot = values[indices].mean(axis=1)
        summary[metric] = {
            "mean": round(float(values.mean()), 6),
            "ci95": [round(float(np.percentile(boot, 2.5)), 6),
                     round(float(np.percentile(boot, 97.5)), 6)],
        }
    return summary


def summarize_delta(matrix: np.ndarray, baseline: np.ndarray, indices: np.ndarray) -> dict[str, dict]:
    difference = matrix - baseline
    summary = {}
    for column, metric in enumerate(METRICS):
        values = difference[:, column]
        boot = values[indices].mean(axis=1)
        summary[metric] = {
            "delta": round(float(values.mean()), 6),
            "ci95": [round(float(np.percentile(boot, 2.5)), 6),
                     round(float(np.percentile(boot, 97.5)), 6)],
        }
    return summary


def summarize_split(
    records: list[dict], rankings_by_method: dict[str, list[list[str]]],
    method_order: list[str], resamples: int, seed: int,
) -> dict:
    matrices = {}
    for method in method_order:
        if method not in rankings_by_method:
            continue
        rows = [
            score_ranking(ranking, record["gold"])
            for record, ranking in zip(records, rankings_by_method[method], strict=True)
        ]
        matrices[method] = metric_matrix(rows)
    methods = list(matrices)
    count = len(records)
    indices = bootstrap_indices(count, resamples, seed)
    summary = {
        "all": {
            "questions": count,
            "methods": {method: summarize_matrix(matrices[method], indices) for method in methods},
        },
        "by_hop": {},
        "paired_deltas": {},
    }
    for hops in sorted({record["hops"] for record in records}):
        positions = [index for index, record in enumerate(records) if record["hops"] == hops]
        hop_indices = bootstrap_indices(len(positions), resamples, seed + hops)
        summary["by_hop"][str(hops)] = {
            "questions": len(positions),
            "methods": {
                method: summarize_matrix(matrices[method][positions], hop_indices)
                for method in methods
            },
        }
    for baseline in ("bm25_legacy", "semantic_minilm", "semantic_bge"):
        if baseline not in matrices:
            continue
        summary["paired_deltas"][f"vs_{baseline}"] = {
            method: summarize_delta(matrices[method], matrices[baseline], indices)
            for method in methods if method != baseline
        }
    return summary


def tune_hybrid_weights(
    records: list[dict], semantic_key: str,
    semantic_weights: tuple[float, ...], bm25_weights: tuple[float, ...],
) -> tuple[tuple[float, float], list[dict]]:
    results = []
    for semantic_weight in semantic_weights:
        for bm25_weight in bm25_weights:
            weights = (float(semantic_weight), float(bm25_weight))
            rows = [
                score_ranking(hybrid_ids(record, semantic_key, weights), record["gold"])
                for record in records
            ]
            matrix = metric_matrix(rows)
            means = matrix.mean(axis=0)
            results.append({
                "weights": {"semantic": weights[0], "bm25": weights[1]},
                "metrics": {metric: round(float(means[index]), 6) for index, metric in enumerate(METRICS)},
            })
    results.sort(key=lambda entry: (
        -entry["metrics"]["ndcg_at_10"],
        -entry["metrics"]["recall_at_5"],
        -entry["metrics"]["all_evidence_at_5"],
        entry["weights"]["semantic"] + entry["weights"]["bm25"],
        entry["weights"]["bm25"],
    ))
    selected = results[0]["weights"]
    return (selected["semantic"], selected["bm25"]), results


# ---------------------------------------------------------------- reporting
def method_labels(selected_weights: tuple[float, float]) -> dict[str, str]:
    ws, wb = selected_weights
    return {
        "bm25_legacy": "BM25 (legacy)",
        "semantic_minilm": "Semantic (MiniLM)",
        "semantic_bge": "Semantic (BGE)",
        "hybrid_equal": "Hybrid RRF 1:1",
        "hybrid_tuned": f"Hybrid RRF {ws:g}:{wb:g}",
        "semantic_bge_rerank": "Semantic + rerank",
        "hybrid_tuned_rerank": "Hybrid + rerank",
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def flatten_summary(
    summary: dict, split_name: str, labels: dict[str, str], method_order: list[str],
) -> tuple[list[dict], list[dict], list[dict]]:
    ablation_rows = []
    for method in method_order:
        if method not in summary["all"]["methods"]:
            continue
        for metric in METRICS:
            entry = summary["all"]["methods"][method][metric]
            ablation_rows.append({
                "split": split_name, "method": method, "label": labels.get(method, method),
                "n_questions": summary["all"]["questions"], "metric": metric,
                "mean": entry["mean"], "ci95_low": entry["ci95"][0], "ci95_high": entry["ci95"][1],
            })
    hop_rows = []
    for hops, block in summary["by_hop"].items():
        for method in method_order:
            if method not in block["methods"]:
                continue
            for metric in METRICS:
                entry = block["methods"][method][metric]
                hop_rows.append({
                    "split": split_name, "method": method, "label": labels.get(method, method),
                    "hop": hops, "n_questions": block["questions"], "metric": metric,
                    "mean": entry["mean"], "ci95_low": entry["ci95"][0], "ci95_high": entry["ci95"][1],
                })
    delta_rows = []
    for comparison, methods in summary["paired_deltas"].items():
        baseline = comparison.removeprefix("vs_")
        for method in method_order:
            if method not in methods:
                continue
            for metric in METRICS:
                entry = methods[method][metric]
                delta_rows.append({
                    "split": split_name, "baseline": baseline, "method": method,
                    "label": labels.get(method, method), "metric": metric,
                    "delta": entry["delta"], "ci95_low": entry["ci95"][0], "ci95_high": entry["ci95"][1],
                })
    return ablation_rows, hop_rows, delta_rows


def fmt_mean_ci(entry: dict, digits: int = 3) -> str:
    low, high = entry["ci95"]
    return f"{entry['mean']:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def fmt_delta(entry: dict, digits: int = 3) -> str:
    low, high = entry["ci95"]
    return f"{entry['delta']:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def render_report(results: dict, labels: dict[str, str], method_order: list[str]) -> str:
    metadata = results["metadata"]
    test = results["results"]["test"]
    tune = results["results"]["tune"]
    lines: list[str] = []
    lines.append("# Held-out retrieval evaluation")
    lines.append("")
    lines.append(
        f"Test split: **MuSiQue dev** (`{test['all']['questions']}` labeled answerable questions). "
        f"Tuning split: **{tune['all']['questions']} train questions** sampled deterministically and "
        f"stratified by hop count (seed `{metadata['seed']}`). Hybrid RRF weights were selected on the "
        "tuning split only; the test split was not used for model or weight selection."
    )
    lines.append("")
    ws = results["tuning"]["selected_weights"]
    lines.append(
        f"- Selected hybrid weights (BGE semantic : paragraph BM25): "
        f"`{ws['semantic']:g} : {ws['bm25']:g}` (selected by tune-split `nDCG@10`)."
    )
    lines.append(f"- Embedding model: `{metadata['embedding_model']}`; legacy baseline: "
                 f"`{metadata['legacy_embedding_model']}`.")
    if metadata.get("reranker_model"):
        lines.append(
            f"- Cross-encoder reranker: `{metadata['reranker_model']}` over top "
            f"`{metadata['rerank_depth']}` candidates (`max_length={metadata['rerank_max_length']}`)."
        )
    lines.append(
        f"- Values are means with 95% percentile bootstrap CIs "
        f"(`{metadata['bootstrap_resamples']}` paired resamples over questions)."
    )
    lines.append("")
    lines.append("## Test results")
    lines.append("")
    lines.append(f"All labeled answerable dev questions (n = {test['all']['questions']}).")
    lines.append("")
    header = "| Method | " + " | ".join(
        ["P@5", "R@5", "All@5", "All@10", "MRR@10", "nDCG@10"]) + " |"
    lines.append(header)
    lines.append("|---|" + "---|" * len(KEY_METRICS))
    for method in method_order:
        if method not in test["all"]["methods"]:
            continue
        entries = test["all"]["methods"][method]
        cells = [fmt_mean_ci(entries[metric]) for metric in KEY_METRICS]
        lines.append(f"| {labels.get(method, method)} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append("Paired differences (delta [95% CI]) between the key ablations. A CI containing 0 is not "
                 "resolved by this bootstrap.")
    lines.append("")
    metric_labels = {
        "precision_at_5": "ΔP@5", "recall_at_5": "ΔR@5",
        "all_evidence_at_5": "ΔAll@5", "all_evidence_at_10": "ΔAll@10",
        "mrr_at_10": "ΔMRR@10", "ndcg_at_10": "ΔnDCG@10",
    }
    interpretation_pairs = (
        ("semantic_bge", "bm25_legacy"),
        ("semantic_bge", "semantic_minilm"),
        ("hybrid_equal", "semantic_bge"),
        ("hybrid_tuned", "semantic_bge"),
        ("semantic_bge_rerank", "semantic_bge"),
    )
    for method, baseline in interpretation_pairs:
        comparison = test["paired_deltas"].get(f"vs_{baseline}")
        if not comparison or method not in comparison:
            continue
        entries = comparison[method]
        pieces = [
            f"{metric_labels[metric]} {entries[metric]['delta']:+.4f} "
            f"[{entries[metric]['ci95'][0]:+.4f}, {entries[metric]['ci95'][1]:+.4f}]"
            for metric in ("precision_at_5", "recall_at_5", "all_evidence_at_5",
                           "all_evidence_at_10", "mrr_at_10", "ndcg_at_10")
        ]
        lines.append(
            f"- **{labels.get(method, method)} vs {labels.get(baseline, baseline)}:** "
            + "; ".join(pieces) + "."
        )
    lines.append("")
    lines.append("## Paired differences")
    lines.append("")
    lines.append("Paired bootstrap 95% CIs for the difference from each baseline. A CI that excludes "
                 "zero indicates a difference the bootstrap resolves at 95% confidence.")
    lines.append("")
    for baseline, title in (("bm25_legacy", "BM25 (legacy chunk)"),
                            ("semantic_minilm", "Semantic (MiniLM)"),
                            ("semantic_bge", "Semantic (BGE)")):
        comparison = test["paired_deltas"].get(f"vs_{baseline}")
        if not comparison:
            continue
        lines.append(f"### vs {title}")
        lines.append("")
        lines.append("| Method | " + " | ".join(
            [f"Δ P@5", "Δ R@5", "Δ All@5", "Δ All@10", "Δ nDCG@10"]) + " |")
        lines.append("|---|" + "---|" * len(DELTA_METRICS))
        for method in method_order:
            if method not in comparison:
                continue
            entries = comparison[method]
            cells = [fmt_delta(entries[metric]) for metric in DELTA_METRICS]
            lines.append(f"| {labels.get(method, method)} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.append("## Per-hop breakdown (test split)")
    lines.append("")
    lines.append("Means by question hop count. Per-hop CIs are in `per_hop.csv` and `metrics.json`.")
    lines.append("")
    for hops, block in test["by_hop"].items():
        lines.append(f"### {hops}-hop (n = {block['questions']})")
        lines.append("")
        lines.append("| Method | " + " | ".join(
            ["P@5", "R@5", "All@5", "All@10", "nDCG@10"]) + " |")
        lines.append("|---|" + "---|" * len(HOP_METRICS))
        for method in method_order:
            if method not in block["methods"]:
                continue
            entries = block["methods"][method]
            cells = [f"{entries[metric]['mean']:.3f}" for metric in HOP_METRICS]
            lines.append(f"| {labels.get(method, method)} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.append("## Tuning on the train sample")
    lines.append("")
    lines.append(
        f"Grid search over RRF weights on the {tune['all']['questions']} tuning questions. "
        f"Objective: `nDCG@10`; ties broken by `R@5`, then `All@5`, then simpler weights."
    )
    lines.append("")
    top_configs = results["tuning"]["top_configs"]
    lines.append("| Rank | Semantic weight | BM25 weight | P@5 | R@5 | All@5 | All@10 | nDCG@10 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for rank, entry in enumerate(top_configs[:10], start=1):
        metric = entry["metrics"]
        lines.append(
            f"| {rank} | {entry['weights']['semantic']:g} | {entry['weights']['bm25']:g} | "
            f"{metric['precision_at_5']:.3f} | {metric['recall_at_5']:.3f} | "
            f"{metric['all_evidence_at_5']:.3f} | {metric['all_evidence_at_10']:.3f} | "
            f"{metric['ndcg_at_10']:.3f} |"
        )
    lines.append("")
    lines.append(f"### Tuning-split results (n = {tune['all']['questions']})")
    lines.append("")
    lines.append("| Method | " + " | ".join(
        ["P@5", "R@5", "All@5", "All@10", "MRR@10", "nDCG@10"]) + " |")
    lines.append("|---|" + "---|" * len(KEY_METRICS))
    for method in method_order:
        if method not in tune["all"]["methods"]:
            continue
        entries = tune["all"]["methods"][method]
        cells = [fmt_mean_ci(entries[metric]) for metric in KEY_METRICS]
        lines.append(f"| {labels.get(method, method)} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Methods")
    lines.append("")
    lines.append("- **BM25 (legacy)** — notebook 06 whitespace-tokenised chunk BM25, "
                 "deduplicated to parent paragraphs (current production default).")
    lines.append("- **Semantic (MiniLM)** — `sentence-transformers/all-MiniLM-L6-v2` on the prebuilt "
                 "chunk FAISS index, max-pooled over each parent paragraph's chunks.")
    lines.append(f"- **Semantic (BGE)** — `{metadata['embedding_model']}` over merged parent paragraphs.")
    lines.append("- **Hybrid RRF** — weighted reciprocal-rank fusion `w_sem/(60+rank_sem) + "
                 "w_bm25/(60+rank_bm25)` over BGE semantic ranking and paragraph BM25.")
    lines.append("- **+ rerank** — `" + str(metadata.get("reranker_model")) + "` cross-encoder "
                 "rescoring the top candidates of the base ranking.")
    lines.append("")
    lines.append("## Reproducibility")
    lines.append("")
    lines.append("```powershell")
    lines.append(".venv/Scripts/python.exe evaluation/retrieval_enhancement.py")
    lines.append("```")
    lines.append("")
    lines.append(f"- Generated (UTC): `{metadata['generated_utc']}`")
    lines.append(f"- Seed: `{metadata['seed']}`; bootstrap resamples: `{metadata['bootstrap_resamples']}`")
    lines.append(f"- Data directory: `{metadata['data_dir']}`")
    lines.append(f"- Sentence embeddings cached under `{metadata['cache_dir']}` "
                 "(rebuildable from the raw artifacts).")
    lines.append("")
    lines.append("## Limitations and threats to validity")
    lines.append("")
    lines.append("- Retrieval is evaluated within each question's own paragraph scope "
                 f"(about 20 candidate paragraphs), matching the notebook 06 task; these numbers "
                 "do not measure open-corpus retrieval over the full MuSiQue paragraph pool.")
    lines.append("- Relevance is binary at parent-paragraph level, using MuSiQue's supporting "
                 "paragraph labels; answer correctness is not measured.")
    lines.append("- Models are off-the-shelf checkpoints; only hybrid RRF weights are tuned, and "
                 "only on the train sample. The test split is never used by the tuning code.")
    lines.append("- If hyperparameters or prompts are edited after inspecting dev metrics, "
                 "the dev split is no longer a clean untouched test set; lock the script and "
                 "verify on a fresh held-out split before making publication-level claims.")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------- main
def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "retrieval_enhancement")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs" / "retrieval-enhancement-cache")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--tune-examples", type=int, default=800)
    parser.add_argument("--test-limit", type=int, default=None,
                        help="Smoke test only: use a stratified subset of dev")
    parser.add_argument("--seed", type=int, default=404)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--encode-batch-size", type=int, default=128)
    parser.add_argument("--rerank-batch-size", type=int, default=64)
    parser.add_argument("--rerank-depth", type=int, default=20)
    parser.add_argument("--rerank-max-length", type=int, default=256)
    parser.add_argument("--skip-rerank", action="store_true")
    args = parser.parse_args(argv)
    if args.tune_examples < 1 or args.bootstrap_resamples < 1 or args.rerank_depth < 1:
        parser.error("tune-examples, bootstrap-resamples and rerank-depth must be positive")
    if args.test_limit is not None and args.test_limit < 1:
        parser.error("test-limit must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.time()
    rows = read_questions(args.processed / "musique_questions.jsonl")
    labeled = [row for row in rows if row.get("answerable") and row.get("supporting_indices")]
    train = [row for row in labeled if row["split"] == "train"]
    dev = [row for row in labeled if row["split"] == "dev"]
    if not train or not dev:
        raise ValueError("Expected labeled train and dev splits in musique_questions.jsonl")
    dev_texts = {normalized_words(row["question"]) for row in dev}
    dev_ids = {row["question_id"] for row in dev}
    tune_questions = stratified_sample(
        train, args.tune_examples, args.seed, exclude_ids=dev_ids, exclude_texts=dev_texts)
    if args.test_limit is None:
        test_questions = sorted(dev, key=lambda item: item["question_id"])
    else:
        test_questions = stratified_sample(dev, args.test_limit, args.seed)
    print(f"Tune questions: {len(tune_questions)} (from train) | Test questions: {len(test_questions)} "
          f"(from dev{' subset' if args.test_limit else ''})", flush=True)

    primary = NotebookRetriever(
        data_dir=args.processed, embedding_model=args.embedding_model,
        reranker_model=args.reranker_model, rerank_depth=args.rerank_depth,
        rerank_max_length=args.rerank_max_length, scope_cache=8192,
    )
    legacy = NotebookRetriever(
        data_dir=args.processed, embedding_model=LEGACY_EMBEDDING_MODEL, scope_cache=8192,
    )

    print("Preparing tune split ...", flush=True)
    tune_records = load_records(primary, tune_questions)
    tune_vectors = prepare_scope_vectors(
        primary, tune_records, "tune", args.cache_dir, args.encode_batch_size)
    compute_base_rankings(tune_records, primary, legacy, tune_vectors)
    selected_weights, grid_results = tune_hybrid_weights(
        tune_records, "semantic_bge", DEFAULT_SEMANTIC_WEIGHTS, DEFAULT_BM25_WEIGHTS)
    print(f"Selected hybrid weights on tune split: {selected_weights}", flush=True)
    tune_rankings = build_base_method_rankings(tune_records, "semantic_bge", selected_weights)
    base_methods = ["bm25_legacy", "semantic_minilm", "semantic_bge", "hybrid_equal", "hybrid_tuned"]
    tune_summary = summarize_split(
        tune_records, tune_rankings, base_methods, args.bootstrap_resamples, args.seed)

    print("Preparing test split ...", flush=True)
    test_records = load_records(primary, test_questions)
    test_vectors = prepare_scope_vectors(
        primary, test_records, "test", args.cache_dir, args.encode_batch_size)
    compute_base_rankings(test_records, primary, legacy, test_vectors)
    test_rankings = build_base_method_rankings(test_records, "semantic_bge", selected_weights)
    method_order = list(base_methods)
    if not args.skip_rerank:
        test_rankings["semantic_bge_rerank"] = rerank_rankings(
            test_records, test_rankings["semantic_bge"], primary, args.rerank_depth, args.rerank_batch_size)
        test_rankings["hybrid_tuned_rerank"] = rerank_rankings(
            test_records, test_rankings["hybrid_tuned"], primary, args.rerank_depth, args.rerank_batch_size)
        method_order.extend(["semantic_bge_rerank", "hybrid_tuned_rerank"])
    test_summary = summarize_split(
        test_records, test_rankings, method_order, args.bootstrap_resamples, args.seed)

    try:
        import torch
        torch_version = torch.__version__
    except ImportError:  # pragma: no cover
        torch_version = None
    selected_dict = {"semantic": selected_weights[0], "bm25": selected_weights[1]}
    results = {
        "metadata": {
            "script": "evaluation/retrieval_enhancement.py",
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seed": args.seed,
            "data_dir": str(args.processed),
            "cache_dir": str(args.cache_dir),
            "embedding_model": primary.embedding_model,
            "legacy_embedding_model": LEGACY_EMBEDDING_MODEL,
            "reranker_model": None if args.skip_rerank else args.reranker_model,
            "rerank_depth": args.rerank_depth,
            "rerank_max_length": args.rerank_max_length,
            "rrf_k": 60,
            "bootstrap_resamples": args.bootstrap_resamples,
            "bootstrap_ci": "95% percentile paired bootstrap over questions",
            "tuning_objective": "ndcg_at_10; ties: recall_at_5, all_evidence_at_5, simpler weights",
            "tune_split": {
                "source": "train", "questions": len(tune_questions),
                "selection": "deterministic hop-stratified sample; dev duplicate texts/ids excluded",
            },
            "test_split": {
                "source": "dev", "questions": len(test_questions),
                "selection": "all labeled answerable dev questions" if args.test_limit is None
                             else f"stratified smoke subset of {len(test_questions)} dev questions",
            },
            "candidate_scope": "gold question scope (~20 parent paragraphs per question)",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch_version,
        },
        "tuning": {
            "selected_weights": selected_dict,
            "grid_semantic_weights": list(DEFAULT_SEMANTIC_WEIGHTS),
            "grid_bm25_weights": list(DEFAULT_BM25_WEIGHTS),
            "top_configs": grid_results[:10],
            "all_configs": grid_results,
        },
        "results": {"tune": tune_summary, "test": test_summary},
    }
    labels = method_labels(selected_weights)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    ablation_rows: list[dict] = []
    hop_rows: list[dict] = []
    delta_rows: list[dict] = []
    for split_name, summary in (("tune", tune_summary), ("test", test_summary)):
        a_rows, h_rows, d_rows = flatten_summary(summary, split_name, labels, method_order)
        ablation_rows.extend(a_rows)
        hop_rows.extend(h_rows)
        delta_rows.extend(d_rows)
    write_csv(output_dir / "ablation.csv",
              ["split", "method", "label", "n_questions", "metric", "mean", "ci95_low", "ci95_high"],
              ablation_rows)
    write_csv(output_dir / "per_hop.csv",
              ["split", "method", "label", "hop", "n_questions", "metric", "mean", "ci95_low", "ci95_high"],
              hop_rows)
    write_csv(output_dir / "paired_deltas.csv",
              ["split", "baseline", "method", "label", "metric", "delta", "ci95_low", "ci95_high"],
              delta_rows)
    tuning_rows = [
        {
            "rank": rank,
            "semantic_weight": entry["weights"]["semantic"],
            "bm25_weight": entry["weights"]["bm25"],
            **{metric: entry["metrics"][metric] for metric in METRICS},
        }
        for rank, entry in enumerate(grid_results, start=1)
    ]
    write_csv(output_dir / "tuning_grid.csv",
              ["rank", "semantic_weight", "bm25_weight", *METRICS], tuning_rows)
    (output_dir / "REPORT.md").write_text(
        render_report(results, labels, method_order), encoding="utf-8")

    print("\nTest split headline results (mean [95% CI]):", flush=True)
    for method in method_order:
        if method not in test_summary["all"]["methods"]:
            continue
        entries = test_summary["all"]["methods"][method]
        print(f"  {labels[method]:24s} P@5 {fmt_mean_ci(entries['precision_at_5'])} | "
              f"R@5 {fmt_mean_ci(entries['recall_at_5'])} | "
              f"All@5 {fmt_mean_ci(entries['all_evidence_at_5'])} | "
              f"All@10 {fmt_mean_ci(entries['all_evidence_at_10'])} | "
              f"nDCG@10 {fmt_mean_ci(entries['ndcg_at_10'])}", flush=True)
    print(f"\nWrote {output_dir / 'metrics.json'}, REPORT.md and CSV tables "
          f"in {time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

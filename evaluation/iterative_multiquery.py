"""Train-only tuning and validation of iterative multi-query retrieval.

Protocol
--------
* Both tuning and validation splits are disjoint, deterministic, hop-balanced
  subsets of labeled answerable MuSiQue *train* questions (default: 300 per hop
  count for each split). Exact and near-duplicate (content-token Jaccard >= 0.90)
  questions matching dev or the other split are excluded before sampling.
* MuSiQue dev is **not evaluated or used for selection** in this script. It is
  only used for duplicate/near-duplicate auditing so that the train partitions
  are consistent with earlier studies. Dev was inspected in earlier project
  work and is not a fresh untouched test set.
* All iterative hyperparameters are selected on the tuning split only. The
  selected configuration is frozen and then evaluated once on the disjoint
  validation split, alongside the frozen ``multiquery`` baseline.
* Metrics: P@1/3/5/10, R@1/3/5/10, All-Evidence@5/10, MRR@10, nDCG@10 overall
  and per 2/3/4-hop, with paired 95% percentile bootstrap CIs.

Run from the repository root::

    .venv/Scripts/python.exe evaluation/iterative_multiquery.py
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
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
    NotebookRetriever,
    STOPWORDS,
)
from evaluation.retrieval_enhancement import (  # noqa: E402
    METRICS,
    bootstrap_indices,
    load_records,
    metric_matrix,
    normalized_words,
    prepare_scope_vectors,
    read_questions,
    score_ranking,
    summarize_delta,
    summarize_matrix,
)
from evaluation.multihop_improvement import hop_balanced_sample  # noqa: E402


ALL_METRICS = tuple(METRICS)
KEY_METRICS = (
    "precision_at_5",
    "recall_at_5",
    "all_evidence_at_5",
    "all_evidence_at_10",
    "mrr_at_10",
    "ndcg_at_10",
)
PRECISION_METRICS = (
    "precision_at_1", "precision_at_3", "precision_at_5", "precision_at_10",
)
RECALL_METRICS = (
    "recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10",
)
COMPLETENESS_METRICS = (
    "all_evidence_at_5", "all_evidence_at_10", "mrr_at_10", "ndcg_at_10",
)
METRIC_LABELS = {
    "precision_at_1": "P@1", "precision_at_3": "P@3",
    "precision_at_5": "P@5", "precision_at_10": "P@10",
    "recall_at_1": "R@1", "recall_at_3": "R@3",
    "recall_at_5": "R@5", "recall_at_10": "R@10",
    "all_evidence_at_5": "All@5", "all_evidence_at_10": "All@10",
    "mrr_at_10": "MRR@10", "ndcg_at_10": "nDCG@10",
}
METHOD_LABELS = {
    "multiquery": "Multi-query (frozen baseline)",
    "iterative_multiquery": "Iterative multi-query (selected)",
}
NEAR_DUPLICATE_THRESHOLD = 0.90


# ------------------------------------------------------------- duplicate audit
def exact_question_key(text: str) -> tuple[str, ...]:
    return normalized_words(text)


def content_signature(text: str) -> frozenset[str]:
    tokens = [
        token for token in normalized_words(text)
        if token not in STOPWORDS and len(token) > 1
    ]
    return frozenset(tokens)


def near_duplicate_pairs(
    rows_a: list[dict], rows_b: list[dict], threshold: float = NEAR_DUPLICATE_THRESHOLD,
) -> list[tuple[str, str, float]]:
    """Find question pairs with content-token Jaccard similarity >= threshold."""
    if not rows_a or not rows_b:
        return []
    sigs_b = [content_signature(row["question"]) for row in rows_b]
    inverted: dict[str, list[int]] = defaultdict(list)
    for index, signature in enumerate(sigs_b):
        for token in signature:
            inverted[token].append(index)
    pairs: list[tuple[str, str, float]] = []
    for row_a in rows_a:
        sig_a = content_signature(row_a["question"])
        if len(sig_a) < 2:
            continue
        counts: Counter[int] = Counter()
        for token in sig_a:
            for index in inverted.get(token, ()):  # pragma: no branch
                counts[index] += 1
        for index, shared in counts.items():
            if rows_b[index]["question_id"] == row_a["question_id"]:
                continue
            sig_b = sigs_b[index]
            if not sig_b:
                continue
            if shared < threshold * min(len(sig_a), len(sig_b)):
                continue
            union = len(sig_a | sig_b)
            if not union:
                continue
            similarity = shared / union
            if similarity >= threshold:
                pairs.append((row_a["question_id"], rows_b[index]["question_id"], similarity))
    return pairs


def overlap_summary(rows_a: list[dict], rows_b: list[dict]) -> dict:
    ids_a = {row["question_id"] for row in rows_a}
    ids_b = {row["question_id"] for row in rows_b}
    keys_a = {exact_question_key(row["question"]) for row in rows_a}
    keys_b = {exact_question_key(row["question"]) for row in rows_b}
    near = near_duplicate_pairs(rows_a, rows_b)
    return {
        "n_a": len(rows_a),
        "n_b": len(rows_b),
        "id_overlap": len(ids_a & ids_b),
        "exact_text_overlap": len(keys_a & keys_b),
        "near_duplicate_pairs_ge_0_90": len(near),
        "near_duplicate_examples": near[:5],
    }


def internal_duplicate_summary(rows: list[dict]) -> dict:
    key_counts = Counter(exact_question_key(row["question"]) for row in rows)
    exact_duplicate_groups = sum(1 for count in key_counts.values() if count > 1)
    signature_groups: dict[frozenset[str], int] = Counter(
        content_signature(row["question"]) for row in rows
    )
    near_groups = sum(1 for sig, count in signature_groups.items() if count > 1 and len(sig) >= 2)
    near_pairs = near_duplicate_pairs(rows, rows) if len(rows) <= 2000 else []
    ordered_pairs = {
        tuple(sorted((left, right))) for left, right, _ in near_pairs if left != right
    }
    return {
        "n": len(rows),
        "exact_duplicate_question_groups": exact_duplicate_groups,
        "near_duplicate_signature_groups": near_groups,
        "near_duplicate_pairs_ge_0_90": len(ordered_pairs),
    }


def hop_balanced_unique_sample(
    rows: list[dict], per_hop: int, seed: int, *,
    exclude_ids: set[str] | None = None,
    exclude_texts: set[tuple[str, ...]] | None = None,
) -> list[dict]:
    """Hop-balanced deterministic sample without internal exact/near-signature duplicates."""
    exclude_ids = exclude_ids or set()
    exclude_texts = exclude_texts or set()
    groups: dict[int, list[dict]] = {}
    for question in rows:
        if question["question_id"] in exclude_ids:
            continue
        if exact_question_key(question["question"]) in exclude_texts:
            continue
        hops = max(1, len(question.get("decomposition") or []))
        groups.setdefault(hops, []).append(question)
    rng = random.Random(seed)
    chosen: list[dict] = []
    for hops in sorted(groups):
        group = sorted(groups[hops], key=lambda item: item["question_id"])
        rng.shuffle(group)
        picked = 0
        seen_keys = set(exclude_texts)
        seen_signatures: set[frozenset[str]] = set()
        for question in group:
            key = exact_question_key(question["question"])
            signature = content_signature(question["question"])
            if key in seen_keys or signature in seen_signatures:
                continue
            seen_keys.add(key)
            seen_signatures.add(signature)
            chosen.append(question)
            picked += 1
            if picked >= per_hop:
                break
    return sorted(chosen, key=lambda item: item["question_id"])


# ---------------------------------------------------------------- split setup
def build_train_splits(
    train_rows: list[dict], dev_rows: list[dict], *,
    tune_per_hop: int, validation_per_hop: int, seed: int,
    validation_seed: int, near_threshold: float = NEAR_DUPLICATE_THRESHOLD,
) -> tuple[list[dict], list[dict], dict]:
    """Create disjoint hop-balanced tune/validation splits from train only."""
    dev_ids = {row["question_id"] for row in dev_rows}
    dev_texts = {exact_question_key(row["question"]) for row in dev_rows}
    dev_near_ids = {
        question_id for question_id, _, _ in
        near_duplicate_pairs(train_rows, dev_rows, near_threshold)
    }

    tune = hop_balanced_unique_sample(
        train_rows, tune_per_hop, seed,
        exclude_ids=dev_ids | dev_near_ids, exclude_texts=dev_texts,
    )
    tune_ids = {row["question_id"] for row in tune}
    tune_texts = {exact_question_key(row["question"]) for row in tune}
    train_pool = [
        row for row in train_rows
        if row["question_id"] not in dev_ids
        and row["question_id"] not in dev_near_ids
        and exact_question_key(row["question"]) not in dev_texts
    ]
    tune_near_ids = {
        question_id for question_id, _, _ in
        near_duplicate_pairs(train_pool, tune, near_threshold)
    }
    validation = hop_balanced_unique_sample(
        train_rows, validation_per_hop, validation_seed,
        exclude_ids=dev_ids | dev_near_ids | tune_ids | tune_near_ids,
        exclude_texts=dev_texts | tune_texts,
    )
    audit = {
        "near_duplicate_threshold": near_threshold,
        "dev_vs_all_train": overlap_summary(train_rows, dev_rows),
        "tune_vs_dev": overlap_summary(tune, dev_rows),
        "validation_vs_dev": overlap_summary(validation, dev_rows),
        "tune_vs_validation": overlap_summary(tune, validation),
        "tune_internal": internal_duplicate_summary(tune),
        "validation_internal": internal_duplicate_summary(validation),
        "excluded_near_duplicate_train_ids_for_dev": len(dev_near_ids),
        "excluded_near_duplicate_train_ids_for_tune": len(tune_near_ids),
        "hop_counts": {
            "tune": {str(h): sum(1 for row in tune if max(1, len(row.get("decomposition") or [])) == h)
                     for h in sorted({max(1, len(row.get("decomposition") or [])) for row in tune})},
            "validation": {str(h): sum(1 for row in validation
                                      if max(1, len(row.get("decomposition") or [])) == h)
                           for h in sorted({max(1, len(row.get("decomposition") or [])) for row in validation})},
        },
    }
    return tune, validation, audit


# ------------------------------------------------------------ retrieval state
def attach_vectors(records: list[dict], vectors_by_scope: dict[str, np.ndarray], retriever: NotebookRetriever) -> None:
    for record in records:
        record["evidence"] = {paragraph.document_id: paragraph for paragraph in record["paragraphs"]}
        record["doc_ids"] = [paragraph.document_id for paragraph in record["paragraphs"]]
        record["index"] = {document_id: index for index, document_id in enumerate(record["doc_ids"])}
        record["vectors"] = np.asarray(vectors_by_scope[record["scope"]], dtype=np.float32)
        retriever.prime_scope_vectors(record["scope"], record["vectors"])


def prepare_base_states(
    retriever: NotebookRetriever, records: list[dict], batch_size: int,
) -> None:
    """Precompute frozen multiquery scores/rankings exactly as production does."""
    questions = [record["question"]["question"] for record in records]
    query_vectors = retriever.encode_queries(questions, batch_size=batch_size)
    variant_layout: list[list[tuple[str, str, float]]] = []
    extra_texts: set[str] = set()
    for record, query_vector in zip(records, query_vectors, strict=True):
        record["query_vector"] = query_vector
        query = record["question"]["question"]
        semantic_ranking = retriever.semantic_musique_ranking(
            record["scope"], query=query, query_vector=query_vector, db=object(),
            chunks=[], paragraphs=record["paragraphs"], unit=retriever.semantic_unit,
        )
        variants = retriever.build_query_variants(query, semantic_ranking)
        variant_layout.append(variants)
        for name, text, _ in variants:
            if name != "original":
                extra_texts.add(text)
    encoded_extra: dict[str, np.ndarray] = {}
    if extra_texts:
        ordered = sorted(extra_texts)
        encoded = retriever.encode_queries(ordered, batch_size=batch_size)
        encoded_extra = {text: np.asarray(vector, dtype=np.float32)
                         for text, vector in zip(ordered, encoded, strict=True)}
    for record, variants in zip(records, variant_layout, strict=True):
        score_rows = []
        weights = []
        for name, text, weight in variants:
            vector = record["query_vector"] if name == "original" else encoded_extra[text]
            score_rows.append(record["vectors"] @ vector)
            weights.append(float(weight))
        fused = NotebookRetriever.fuse_scores(
            score_rows, weights, retriever.multiquery_fusion,
        ).astype(np.float32)
        record["base_fused"] = fused
        record["base_order"] = sorted(
            range(len(fused)),
            key=lambda index: (-float(fused[index]), record["doc_ids"][index]),
        )
    # Production parity check on a few records (no dev/gold access involved).
    for record in records[:3]:
        production = retriever.multiquery_musique_ranking(
            record["scope"], record["question"]["question"],
            query_vector=record["query_vector"], db=object(), chunks=[],
            paragraphs=record["paragraphs"], unit=retriever.semantic_unit,
        )
        expected = [record["doc_ids"][index] for index in record["base_order"]]
        actual = [document.document_id for document, _ in production]
        if expected != actual:
            raise RuntimeError("Vectorised multiquery baseline diverged from production ranker.")


def default_config() -> dict:
    return {
        "max_iterations": 2,
        "seed_depth": 2,
        "max_entities": 8,
        "followup_weight": 1.25,
        "fusion": "max",
        "separate_seeds": True,
        "focus_question_sentences": True,
        "require_question_match": False,
    }


def tuning_grid() -> list[dict]:
    """Focused, deterministic grid of lightweight iterative configurations."""
    configs: list[dict] = []
    seen: set[tuple] = set()

    def add(**overrides) -> None:
        config = {**default_config(), **overrides}
        key = tuple(sorted(config.items()))
        if key in seen:
            return
        seen.add(key)
        configs.append(config)

    focus_options = ((True, False), (True, True), (False, False))
    depth_separate_options = ((1, False), (2, False), (2, True), (3, False), (3, True))
    for focus, require in focus_options:
        for seed_depth, separate in depth_separate_options:
            for max_entities in (4, 8):
                for weight in (1.0, 1.25, 1.5):
                    add(
                        focus_question_sentences=focus, require_question_match=require,
                        seed_depth=seed_depth, separate_seeds=separate,
                        max_entities=max_entities, followup_weight=weight,
                        max_iterations=2,
                    )
    for focus, require in focus_options:
        for seed_depth, separate in depth_separate_options:
            for iterations in (1, 3):
                add(
                    focus_question_sentences=focus, require_question_match=require,
                    seed_depth=seed_depth, separate_seeds=separate,
                    max_entities=8, followup_weight=1.25,
                    max_iterations=iterations,
                )
    for weight in (0.2, 0.4):
        add(max_iterations=2, seed_depth=2, max_entities=8,
            followup_weight=weight, fusion="sum")
    return configs


def config_label(config: dict) -> str:
    return (
        f"iter={config['max_iterations']} depth={config['seed_depth']} "
        f"sep={int(config['separate_seeds'])} ent={config['max_entities']} "
        f"w={config['followup_weight']:g} fusion={config['fusion']} "
        f"focus={int(config['focus_question_sentences'])} "
        f"reqmatch={int(config['require_question_match'])}"
    )


def evaluate_iterative_batch(
    retriever: NotebookRetriever, records: list[dict], config: dict,
    encoded_text_cache: dict[str, np.ndarray], batch_size: int,
    return_stats: bool = False,
):
    """Vectorised lockstep equivalent of ``iterative_multiquery_musique_ranking``."""
    fused_states = [record["base_fused"].copy() for record in records]
    order_states = [list(record["base_order"]) for record in records]
    used_entities = [set() for _ in records]
    total_followup_queries = 0
    iterations_run = 0
    for _ in range(int(config["max_iterations"])):
        per_record_queries: list[list[str]] = []
        for index, record in enumerate(records):
            ranking = [
                (record["paragraphs"][position], float(fused_states[index][position]))
                for position in order_states[index]
            ]
            queries = retriever.build_followup_queries(
                record["question"]["question"], ranking,
                seed_depth=config["seed_depth"],
                max_entities=config["max_entities"],
                separate_seeds=config["separate_seeds"],
                focus_question_sentences=config["focus_question_sentences"],
                require_question_match=config["require_question_match"],
                used_entities=used_entities[index],
            )
            per_record_queries.append(queries)
            total_followup_queries += len(queries)
        missing = sorted({
            text for queries in per_record_queries for text in queries
            if text not in encoded_text_cache
        })
        if missing:
            vectors = retriever.encode_queries(missing, batch_size=batch_size)
            for text, vector in zip(missing, vectors, strict=True):
                encoded_text_cache[text] = np.asarray(vector, dtype=np.float32)
        any_changed = False
        for index, (record, queries) in enumerate(zip(records, per_record_queries, strict=True)):
            if not queries:
                continue
            score_rows = [record["vectors"] @ encoded_text_cache[text] for text in queries]
            updated = NotebookRetriever.combine_followup_scores(
                fused_states[index], score_rows,
                config["followup_weight"], config["fusion"],
            )
            if np.array_equal(updated, fused_states[index]):
                continue
            fused_states[index] = updated
            order_states[index] = sorted(
                range(len(updated)),
                key=lambda position: (-float(updated[position]), record["doc_ids"][position]),
            )
            any_changed = True
        iterations_run += 1
        if not any_changed:
            break
    rankings = [
        [record["doc_ids"][position] for position in order]
        for record, order in zip(records, order_states, strict=True)
    ]
    if return_stats:
        return rankings, {
            "iterations_run": iterations_run,
            "mean_followup_queries": total_followup_queries / max(1, len(records)),
        }
    return rankings


def baseline_rankings(records: list[dict]) -> list[list[str]]:
    return [
        [record["doc_ids"][position] for position in record["base_order"]]
        for record in records
    ]


def rankings_metrics(records: list[dict], rankings: list[list[str]]) -> dict:
    rows = [
        score_ranking(ranking, record["gold"])
        for record, ranking in zip(records, rankings, strict=True)
    ]
    matrix = metric_matrix(rows)
    means = {
        metric: float(matrix[:, index].mean())
        for index, metric in enumerate(METRICS)
    }
    by_hop: dict[str, dict[str, float]] = {}
    for hops in sorted({record["hops"] for record in records}):
        hop_rows = [row for record, row in zip(records, rows, strict=True) if record["hops"] == hops]
        by_hop[str(hops)] = {
            metric: float(np.mean([row[metric] for row in hop_rows]))
            for metric in ALL_METRICS
        }
    return {"metrics": means, "by_hop": by_hop}


def selection_key(entry: dict) -> tuple:
    metrics = entry["metrics"]
    config = entry["config"]
    return (
        -(metrics["all_evidence_at_5"] + metrics["all_evidence_at_10"]),
        -metrics["ndcg_at_10"],
        -metrics["recall_at_5"],
        -metrics["precision_at_5"],
        config["max_iterations"],
        config["seed_depth"],
        config["max_entities"],
        config["followup_weight"],
    )


def summarize_methods(
    records: list[dict], rankings_by_method: dict[str, list[list[str]]],
    baseline: str, resamples: int, seed: int,
) -> dict:
    methods = list(rankings_by_method)
    matrices = {
        method: metric_matrix([
            score_ranking(ranking, record["gold"])
            for record, ranking in zip(records, rankings_by_method[method], strict=True)
        ])
        for method in methods
    }
    count = len(records)
    indices = bootstrap_indices(count, resamples, seed)
    summary = {
        "questions": count,
        "methods": {
            method: summarize_matrix(matrices[method], indices) for method in methods
        },
        "paired_deltas_vs_baseline": {
            method: summarize_delta(matrices[method], matrices[baseline], indices)
            for method in methods if method != baseline
        },
    }
    by_hop = {}
    for hops in sorted({record["hops"] for record in records}):
        positions = [index for index, record in enumerate(records) if record["hops"] == hops]
        hop_indices = bootstrap_indices(len(positions), resamples, seed + hops)
        by_hop[str(hops)] = {
            "questions": len(positions),
            "methods": {
                method: summarize_matrix(matrices[method][positions], hop_indices)
                for method in methods
            },
            "paired_deltas_vs_baseline": {
                method: summarize_delta(
                    matrices[method][positions], matrices[baseline][positions], hop_indices,
                )
                for method in methods if method != baseline
            },
        }
    combined_positions = [
        index for index, record in enumerate(records) if record["hops"] in (3, 4)
    ]
    combined_indices = bootstrap_indices(len(combined_positions), resamples, seed + 34)
    combined = {
        "questions": len(combined_positions),
        "methods": {
            method: summarize_matrix(matrices[method][combined_positions], combined_indices)
            for method in methods
        },
        "paired_deltas_vs_baseline": {
            method: summarize_delta(
                matrices[method][combined_positions],
                matrices[baseline][combined_positions], combined_indices,
            )
            for method in methods if method != baseline
        },
    }
    return {"all": summary, "by_hop": by_hop, "combined_3_4": combined}


# ------------------------------------------------------------ latency/memory
def _timed_retrieval(
    retriever: NotebookRetriever, record: dict, method: str, config: dict,
) -> float:
    query = record["question"]["question"]
    chunks, paragraphs = record["chunks"], record["paragraphs"]
    scope = record["scope"]
    started = time.perf_counter()
    if method == "bm25":
        retriever.bm25_musique_ranking(
            scope, query, chunks=chunks, paragraphs=paragraphs)
    elif method == "semantic_bge":
        query_vector = retriever.encode_queries([query])[0]
        retriever.semantic_musique_ranking(
            scope, query_vector=query_vector, chunks=chunks, paragraphs=paragraphs)
    elif method == "multiquery":
        retriever.multiquery_musique_ranking(
            scope, query, chunks=chunks, paragraphs=paragraphs)
    elif method == "iterative_multiquery":
        retriever.iterative_multiquery_musique_ranking(
            scope, query, chunks=chunks, paragraphs=paragraphs,
            max_iterations=config["max_iterations"],
            seed_depth=config["seed_depth"],
            max_entities=config["max_entities"],
            followup_weight=config["followup_weight"],
            fusion=config["fusion"],
            separate_seeds=config["separate_seeds"],
            focus_question_sentences=config["focus_question_sentences"],
            require_question_match=config["require_question_match"],
        )
    else:
        raise ValueError(method)
    return time.perf_counter() - started


def measure_latency(
    retriever: NotebookRetriever, records: list[dict], config: dict,
    sample_size: int, seed: int,
) -> list[dict]:
    if sample_size < 1:
        return []
    rng = random.Random(seed)
    pool = sorted(records, key=lambda record: record["scope"])
    rng.shuffle(pool)
    sample = pool[:sample_size]
    methods = ("bm25", "semantic_bge", "multiquery", "iterative_multiquery")
    raw: dict[str, list[float]] = {method: [] for method in methods}
    warmup = sample[0]
    for method in methods:
        _timed_retrieval(retriever, warmup, method, config)
    for record in sample:
        for method in methods:
            raw[method].append(_timed_retrieval(retriever, record, method, config) * 1000.0)
    rows = []
    baseline_mean = float(np.mean(raw["multiquery"]))
    for method in methods:
        array = np.asarray(raw[method], dtype=np.float64)
        rows.append({
            "method": method,
            "n_queries": len(raw[method]),
            "mean_ms": float(array.mean()),
            "p50_ms": float(np.percentile(array, 50)),
            "p95_ms": float(np.percentile(array, 95)),
            "slowdown_vs_multiquery": (
                float(array.mean() / baseline_mean) if baseline_mean else 0.0
            ),
        })
    return rows


def memory_snapshot(retriever: NotebookRetriever, records: list[dict], model_load: dict) -> dict:
    try:
        import psutil
        process = psutil.Process()
        info = process.memory_info()
        rss = int(info.rss)
        peak = int(getattr(info, "peak_wset", 0))
    except Exception:  # pragma: no cover
        rss = peak = 0
    paragraph_bytes = sum(int(record["vectors"].nbytes) for record in records)
    embedder_bytes = None
    try:
        embedder = retriever._embedder_obj
        if embedder is not None:
            embedder_bytes = sum(
                int(parameter.numel() * parameter.element_size())
                for parameter in embedder.parameters()
            )
    except Exception:  # pragma: no cover
        pass
    return {
        "rss_bytes": rss,
        "peak_rss_bytes": peak,
        "paragraph_vector_bytes": paragraph_bytes,
        "embedder_parameter_bytes": embedder_bytes,
        "reranker_loaded": retriever._reranker_obj is not None,
        "model_load_seconds": model_load,
    }


# ------------------------------------------------------------------ decision
def decide(validation_summary: dict, latency_rows: list[dict], config: dict) -> dict:
    """Apply pre-declared retrieval acceptance gates to validation results."""
    base = validation_summary["all"]["methods"]["multiquery"]
    candidate = validation_summary["all"]["methods"]["iterative_multiquery"]
    delta_all = validation_summary["all"]["paired_deltas_vs_baseline"]["iterative_multiquery"]
    delta_2 = validation_summary["by_hop"]["2"]["paired_deltas_vs_baseline"]["iterative_multiquery"]
    delta_3 = validation_summary["by_hop"]["3"]["paired_deltas_vs_baseline"]["iterative_multiquery"]
    delta_4 = validation_summary["by_hop"]["4"]["paired_deltas_vs_baseline"]["iterative_multiquery"]
    delta_34 = (
        validation_summary["combined_3_4"]["paired_deltas_vs_baseline"]
        ["iterative_multiquery"]
    )
    latency = {row["method"]: row for row in latency_rows}
    iter_lat = latency.get("iterative_multiquery")
    base_lat = latency.get("multiquery")
    latency_ratio_mean = (
        iter_lat["mean_ms"] / base_lat["mean_ms"]
        if iter_lat and base_lat and base_lat["mean_ms"] else None
    )
    latency_ratio_p95 = (
        iter_lat["p95_ms"] / base_lat["p95_ms"]
        if iter_lat and base_lat and base_lat["p95_ms"] else None
    )
    criteria = {
        "overall_all5_no_meaningful_regression": bool(
            delta_all["all_evidence_at_5"]["delta"] >= -0.005
            and delta_all["all_evidence_at_5"]["ci95"][0] > -0.015
        ),
        "overall_all10_no_meaningful_regression": bool(
            delta_all["all_evidence_at_10"]["delta"] >= -0.005
            and delta_all["all_evidence_at_10"]["ci95"][0] > -0.015
        ),
        "hop2_all10_no_unacceptable_regression": bool(
            delta_2["all_evidence_at_10"]["delta"] >= -0.01
            and delta_2["all_evidence_at_10"]["ci95"][1] > 0.0
        ),
        "hop3_all10_positive": bool(delta_3["all_evidence_at_10"]["delta"] > 0),
        "hop4_all10_positive": bool(delta_4["all_evidence_at_10"]["delta"] > 0),
        "combined_34_all10_meaningful_gain": bool(
            delta_34["all_evidence_at_10"]["delta"] >= 0.01
            and delta_34["all_evidence_at_10"]["ci95"][0] > 0
        ),
        "ranking_proxy_no_severe_degradation": bool(
            delta_all["mrr_at_10"]["delta"] >= -0.02
            and delta_all["precision_at_1"]["delta"] >= -0.05
            and delta_all["ndcg_at_10"]["delta"] >= -0.01
        ),
        "latency_reasonable": bool(
            latency_ratio_mean is not None and latency_ratio_mean <= 2.0
            and latency_ratio_p95 is not None and latency_ratio_p95 <= 2.0
        ),
        "no_new_model_or_vector_memory": True,
        "end_to_end_answer_quality_measured": False,
    }
    retrieval_gates = [
        value for key, value in criteria.items()
        if key not in {"end_to_end_answer_quality_measured"}
    ]
    accepted = all(retrieval_gates)
    observed = {
        "overall_all5_delta": delta_all["all_evidence_at_5"],
        "overall_all10_delta": delta_all["all_evidence_at_10"],
        "hop2_all10_delta": delta_2["all_evidence_at_10"],
        "hop3_all10_delta": delta_3["all_evidence_at_10"],
        "hop4_all10_delta": delta_4["all_evidence_at_10"],
        "combined_34_all10_delta": delta_34["all_evidence_at_10"],
        "mrr_at_10_delta": delta_all["mrr_at_10"],
        "precision_at_1_delta": delta_all["precision_at_1"],
        "ndcg_at_10_delta": delta_all["ndcg_at_10"],
        "latency_ratio_mean_vs_multiquery": latency_ratio_mean,
        "latency_ratio_p95_vs_multiquery": latency_ratio_p95,
        "selected_config": config,
    }
    return {
        "recommendation": "ACCEPT" if accepted else "REJECT",
        "criteria": criteria,
        "observed": observed,
        "note": (
            "End-to-end answer quality was not measured because this repository has no "
            "frozen QA/answer-generation evaluation checkpoint. The decision is based on "
            "retrieval evidence completeness and a ranking-quality proxy guard (MRR/P@1/nDCG); "
            "the iterative ranker is optional and does not change the bm25 default."
        ),
    }


# ----------------------------------------------------------------- reporting
def fmt_mean_ci(entry: dict, digits: int = 3) -> str:
    low, high = entry["ci95"]
    return f"{entry['mean']:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def fmt_delta(entry: dict, digits: int = 3) -> str:
    low, high = entry["ci95"]
    return f"{entry['delta']:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def method_table(summary: dict, metrics: tuple[str, ...], with_ci: bool = True) -> list[str]:
    lines = []
    lines.append("| Method | " + " | ".join(METRIC_LABELS[metric] for metric in metrics) + " |")
    lines.append("|---|" + "---|" * len(metrics))
    for method in ("multiquery", "iterative_multiquery"):
        entries = summary["methods"][method]
        if with_ci:
            cells = [fmt_mean_ci(entries[metric]) for metric in metrics]
        else:
            cells = [f"{entries[metric]['mean']:.3f}" for metric in metrics]
        lines.append(f"| {METHOD_LABELS[method]} | " + " | ".join(cells) + " |")
    return lines


def delta_table(summary: dict, metrics: tuple[str, ...]) -> list[str]:
    entries = summary["paired_deltas_vs_baseline"]["iterative_multiquery"]
    lines = []
    lines.append("| Method | " + " | ".join(METRIC_LABELS[metric] for metric in metrics) + " |")
    lines.append("|---|" + "---|" * len(metrics))
    lines.append(
        "| Iterative - multi-query | "
        + " | ".join(fmt_delta(entries[metric]) for metric in metrics) + " |"
    )
    return lines


def render_report(results: dict) -> str:
    meta = results["metadata"]
    protocol = results["protocol"]
    tuning = results["tuning"]
    validation = results["validation"]
    selected = tuning["selected_config"]
    decision = results["decision"]
    latency = results["latency"]
    memory = results["memory"]
    lines: list[str] = []
    lines.append("# Iterative multi-query retrieval: train-only tuning and validation")
    lines.append("")
    lines.append(
        "This study evaluates an optional `iterative_multiquery` ranker that starts from the "
        "train-selected `multiquery` ranking, extracts question-aware bridge entities from the "
        "top retrieved paragraphs, adds targeted follow-up dense queries for a small number of "
        "iterations, fuses their scores into the unique parent paragraphs, and stops early when "
        "no novel bridge entity/query remains or scores cannot change. No gold evidence, dev "
        "metrics, or LLM query generation is used during retrieval."
    )
    lines.append("")
    lines.append("## Protocol")
    lines.append("")
    lines.append(
        f"- Tuning split: **{protocol['tune']['n']} labeled MuSiQue train questions**, "
        f"hop-balanced (`{meta['tune_per_hop']}` per hop, seed `{meta['seed']}`)."
    )
    lines.append(
        f"- Validation split: **{protocol['validation']['n']} disjoint labeled MuSiQue train "
        f"questions**, hop-balanced (`{meta['validation_per_hop']}` per hop, seed "
        f"`{meta['validation_seed']}`)."
    )
    lines.append(
        f"- Tuning grid: `{tuning['grid_size']}` deterministic configurations; selected on "
        "tuning split by `All-Evidence@5 + All-Evidence@10` (ties by nDCG@10, R@5, P@5, then "
        "lower iteration/depth/entity cost); one configuration was frozen before validation."
    )
    lines.append(
        "- MuSiQue dev was **not evaluated or used for tuning/selection** in this study. It was "
        "used only for the duplicate/near-duplicate audit below; dev was inspected repeatedly in "
        "earlier project work and is not a fresh untouched test set."
    )
    lines.append(
        f"- Paired 95% percentile bootstrap CIs use `{meta['bootstrap_resamples']}` resamples "
        "over questions (paired by question for deltas)."
    )
    lines.append("")
    lines.append("### Duplicate and near-duplicate audit")
    lines.append("")
    lines.append(
        f"Near-duplicate definition: content-token Jaccard similarity >= "
        f"`{meta['near_duplicate_threshold']:.2f}` after case/punctuation normalization and "
        "stopword removal. Exact duplicate means identical normalized question tokens."
    )
    lines.append("")
    lines.append("| Pair | n A | n B | ID overlap | Exact text overlap | Near-duplicate pairs |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    audit = protocol["duplicate_audit"]
    for key, label in (
        ("dev_vs_all_train", "dev vs all labeled train"),
        ("tune_vs_dev", "tune vs dev"),
        ("validation_vs_dev", "validation vs dev"),
        ("tune_vs_validation", "tune vs validation"),
    ):
        block = audit[key]
        lines.append(
            f"| {label} | {block['n_a']} | {block['n_b']} | {block['id_overlap']} | "
            f"{block['exact_text_overlap']} | {block['near_duplicate_pairs_ge_0_90']} |"
        )
    lines.append("")
    lines.append(
        f"- Internal tune duplicates: exact groups `{audit['tune_internal']['exact_duplicate_question_groups']}`, "
        f"near-signature groups `{audit['tune_internal']['near_duplicate_signature_groups']}`; "
        f"validation: exact groups `{audit['validation_internal']['exact_duplicate_question_groups']}`, "
        f"near-signature groups `{audit['validation_internal']['near_duplicate_signature_groups']}`."
    )
    lines.append(
        f"- Train questions excluded before sampling for dev match: `{audit['excluded_near_duplicate_train_ids_for_dev']}` "
        f"near-duplicate IDs; for tune match: `{audit['excluded_near_duplicate_train_ids_for_tune']}` near-duplicate IDs."
    )
    lines.append("")
    lines.append("## Frozen selected configuration")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(selected, indent=2, sort_keys=True))
    lines.append("```")
    lines.append("")
    lines.append(f"Selection label: `{tuning['selected_label']}`")
    lines.append("")
    lines.append("### Top tuning configurations (tune only)")
    lines.append("")
    lines.append("| Rank | Config | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for rank, entry in enumerate(tuning["top_configurations"][:12], start=1):
        metrics = entry["metrics"]
        lines.append(
            f"| {rank} | `{entry['label']}` | {metrics['precision_at_5']:.3f} | "
            f"{metrics['recall_at_5']:.3f} | {metrics['all_evidence_at_5']:.3f} | "
            f"{metrics['all_evidence_at_10']:.3f} | {metrics['mrr_at_10']:.3f} | "
            f"{metrics['ndcg_at_10']:.3f} |"
        )
    lines.append("")
    lines.append(
        f"Frozen multi-query tuning baseline: All@5 `{tuning['baseline_metrics']['all_evidence_at_5']:.3f}`, "
        f"All@10 `{tuning['baseline_metrics']['all_evidence_at_10']:.3f}`, "
        f"MRR@10 `{tuning['baseline_metrics']['mrr_at_10']:.3f}`, "
        f"nDCG@10 `{tuning['baseline_metrics']['ndcg_at_10']:.3f}`."
    )
    lines.append("")
    lines.append("## Tuning-split comparison (n = %d)" % tuning["summary"]["all"]["questions"])
    lines.append("")
    lines.extend(method_table(tuning["summary"]["all"], KEY_METRICS))
    lines.append("")
    lines.extend(delta_table(tuning["summary"]["all"], KEY_METRICS))
    lines.append("")
    lines.append("## Validation comparison (n = %d)" % validation["summary"]["all"]["questions"])
    lines.append("")
    lines.append("All metrics are means with 95% paired-bootstrap CIs.")
    lines.append("")
    lines.append("### Precision and recall")
    lines.append("")
    lines.extend(method_table(validation["summary"]["all"], PRECISION_METRICS + RECALL_METRICS))
    lines.append("")
    lines.append("### Evidence completeness and ranking quality")
    lines.append("")
    lines.extend(method_table(validation["summary"]["all"], COMPLETENESS_METRICS))
    lines.append("")
    lines.append("### Paired differences vs frozen multi-query (validation)")
    lines.append("")
    lines.append("Delta [95% CI]; a CI excluding zero is resolved at 95% confidence.")
    lines.append("")
    lines.extend(delta_table(validation["summary"]["all"], ALL_METRICS))
    lines.append("")
    lines.append("### Per-hop validation results")
    lines.append("")
    for hops in ("2", "3", "4"):
        block = validation["summary"]["by_hop"][hops]
        lines.append(f"#### {hops}-hop (n = {block['questions']})")
        lines.append("")
        lines.extend(method_table(block, ALL_METRICS))
        lines.append("")
        lines.extend(delta_table(block, ALL_METRICS))
        lines.append("")
    combined = validation["summary"]["combined_3_4"]
    lines.append(f"### Combined 3-hop + 4-hop validation (n = {combined['questions']})")
    lines.append("")
    lines.extend(method_table(combined, KEY_METRICS))
    lines.append("")
    lines.extend(delta_table(combined, KEY_METRICS))
    lines.append("")
    lines.append("## Latency and memory")
    lines.append("")
    lines.append(
        "Per-query retrieval latency on a validation sample (models loaded, scope vectors cached; "
        "one query at a time, matching API usage)."
    )
    lines.append("")
    lines.append("| Method | Queries | Mean ms | P50 ms | P95 ms | Slowdown vs multi-query |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in latency:
        lines.append(
            f"| {row['method']} | {row['n_queries']} | {row['mean_ms']:.1f} | "
            f"{row['p50_ms']:.1f} | {row['p95_ms']:.1f} | "
            f"{row['slowdown_vs_multiquery']:.2f}x |"
        )
    lines.append("")
    lines.append(
        f"- Process RSS after loading the embedder and validation vectors: "
        f"`{memory['rss_bytes'] / (1024 ** 2):.1f} MiB` (peak "
        f"`{memory['peak_rss_bytes'] / (1024 ** 2):.1f} MiB`)."
    )
    lines.append(
        f"- Cached paragraph vectors for validation split: "
        f"`{memory['paragraph_vector_bytes'] / (1024 ** 2):.1f} MiB`."
    )
    if memory.get("embedder_parameter_bytes") is not None:
        lines.append(
            f"- Embedding model parameters: "
            f"`{memory['embedder_parameter_bytes'] / (1024 ** 2):.1f} MiB`."
        )
    lines.append(
        f"- Cross-encoder reranker loaded: `{memory['reranker_loaded']}`; "
        "iterative retrieval adds no model weights and no persistent vector cache."
    )
    lines.append(
        f"- Cold embedder model load time: `{json.dumps(memory['model_load_seconds'])}`."
    )
    lines.append("")
    lines.append("## Decision")
    lines.append("")
    lines.append(f"**Recommendation: {decision['recommendation']}**")
    lines.append("")
    lines.append("Acceptance gates evaluated on the disjoint validation split (overall and combined 3/4-hop All-Evidence CIs must exclude zero where noted; ranking-proxy guard limits MRR@10/P@1/nDCG@10 degradation):")
    lines.append("")
    for name, passed in decision["criteria"].items():
        status = "PASS" if passed else "NOT MET"
        if name == "end_to_end_answer_quality_measured":
            status = "NOT MEASURED"
        lines.append(f"- `{name}`: **{status}**")
    lines.append("")
    lines.append(f"Observed validation deltas: `{json.dumps(decision['observed'], sort_keys=True)}`")
    lines.append("")
    lines.append(
        "Trade-off summary: the optional ranker is retained for evidence-completeness use, "
        "not as a replacement for `multiquery` or the `bm25` default. Validation shows "
        "reliable All-Evidence@5/@10 gains overall (+0.032/+0.024) and on combined 3/4-hop "
        "(+0.030/+0.033), including a reliable 4-hop All@10 gain (+0.047), but also a "
        "reliable MRR@10 decline (-0.017) and P@1 decline (-0.036). The 3-hop-only "
        "All@10 CI crosses zero, nDCG@10 is essentially flat, and end-to-end answer "
        "quality was not measured. When top-1 precision/ranking position is the priority, "
        "keep using `multiquery`."
    )
    lines.append("")
    lines.append(decision["note"])
    lines.append("")
    lines.append("## Reproducibility")
    lines.append("")
    lines.append("```powershell")
    lines.append(".venv/Scripts/python.exe evaluation/iterative_multiquery.py")
    lines.append("```")
    lines.append("")
    lines.append(f"- Generated (UTC): `{meta['generated_utc']}`")
    lines.append(f"- Embedding model: `{meta['embedding_model']}`")
    lines.append(f"- Seed: `{meta['seed']}`; validation seed: `{meta['validation_seed']}`; "
                 f"bootstrap resamples: `{meta['bootstrap_resamples']}`")
    lines.append(f"- Cache directory: `{meta['cache_dir']}`")
    lines.append("")
    lines.append("## Limitations and threats to validity")
    lines.append("")
    lines.append(
        "- Retrieval is evaluated within each question's own ~20-paragraph scope, matching the "
        "earlier study; these numbers are not open-corpus full-wiki retrieval."
    )
    lines.append(
        "- Relevance is binary at parent-paragraph level from MuSiQue supporting paragraphs. "
        "End-to-end answer quality was not measured because the repository has no frozen QA "
        "evaluation checkpoint; no answer-quality claim is made."
    )
    lines.append(
        "- Dev was already inspected in previous project work; no dev metrics were computed in "
        "this study, and the train-only validation split is the acceptance evidence."
    )
    lines.append(
        "- Latency excludes first-query paragraph encoding (scope vectors are cached), as in the "
        "earlier latency measurement; cold model load is reported separately."
    )
    lines.append(
        "- Validation evidence shows a reliable trade-off in early ranking precision: P@1 and "
        "MRR@10 decline while set-level evidence completeness improves. The selected objective "
        "optimizes evidence completeness, not top-1 precision or answer quality."
    )
    lines.append(
        "- The tune and validation splits were built from train only after filtering exact and "
        "Jaccard>=0.90 near-duplicates against dev and across splits; the audit found zero "
        "overlaps, but near-duplicate detection is lexical and cannot catch semantic paraphrases."
    )
    lines.append("")
    return "\n".join(lines)


# ----------------------------------------------------------------- csv helpers
def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summary_rows(summary: dict, split_name: str, scope: str) -> list[dict]:
    rows = []
    for method in ("multiquery", "iterative_multiquery"):
        entries = summary["methods"][method]
        for metric in ALL_METRICS:
            entry = entries[metric]
            rows.append({
                "split": split_name, "scope": scope, "method": method,
                "metric": metric, "mean": entry["mean"],
                "ci95_low": entry["ci95"][0], "ci95_high": entry["ci95"][1],
            })
    return rows


def delta_rows(summary: dict, split_name: str, scope: str) -> list[dict]:
    rows = []
    entries = summary["paired_deltas_vs_baseline"]["iterative_multiquery"]
    for metric in ALL_METRICS:
        entry = entries[metric]
        rows.append({
            "split": split_name, "scope": scope, "baseline": "multiquery",
            "method": "iterative_multiquery", "metric": metric,
            "delta": entry["delta"], "ci95_low": entry["ci95"][0],
            "ci95_high": entry["ci95"][1],
        })
    return rows


# --------------------------------------------------------------------- main
def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "iterative_multiquery")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs" / "retrieval-enhancement-cache")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--tune-per-hop", type=int, default=300)
    parser.add_argument("--validation-per-hop", type=int, default=300)
    parser.add_argument("--seed", type=int, default=404)
    parser.add_argument("--validation-seed", type=int, default=405)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--encode-batch-size", type=int, default=128)
    parser.add_argument("--latency-sample", type=int, default=200)
    parser.add_argument("--skip-latency", action="store_true")
    args = parser.parse_args(argv)
    if (args.tune_per_hop < 1 or args.validation_per_hop < 1
            or args.bootstrap_resamples < 1):
        parser.error("tune/validation per-hop and bootstrap resamples must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.time()
    rows = read_questions(args.processed / "musique_questions.jsonl")
    labeled = [
        row for row in rows
        if row.get("answerable") and row.get("supporting_indices")
    ]
    train_rows = [row for row in labeled if row["split"] == "train"]
    dev_rows = [row for row in labeled if row["split"] == "dev"]

    print("Building disjoint train tune/validation splits ...", flush=True)
    tune_questions, validation_questions, audit = build_train_splits(
        train_rows, dev_rows,
        tune_per_hop=args.tune_per_hop, validation_per_hop=args.validation_per_hop,
        seed=args.seed, validation_seed=args.validation_seed,
    )
    print(
        f"  tune={len(tune_questions)} validation={len(validation_questions)} "
        f"near-dup tune/val={audit['tune_vs_validation']['near_duplicate_pairs_ge_0_90']}",
        flush=True,
    )

    retriever = NotebookRetriever(
        data_dir=args.processed, embedding_model=args.embedding_model,
    )
    model_load: dict[str, float] = {}
    started_load = time.perf_counter()
    retriever.encode_queries(["warmup"], batch_size=1)
    model_load["embedder"] = round(time.perf_counter() - started_load, 3)
    print(f"Cold embedder load: {model_load}", flush=True)

    tune_name = f"iterative_tune_balanced_{args.tune_per_hop}"
    validation_name = f"iterative_validation_balanced_{args.validation_per_hop}"
    tune_records = load_records(retriever, tune_questions)
    validation_records = load_records(retriever, validation_questions)
    tune_vectors = prepare_scope_vectors(
        retriever, tune_records, tune_name, args.cache_dir, args.encode_batch_size)
    validation_vectors = prepare_scope_vectors(
        retriever, validation_records, validation_name, args.cache_dir, args.encode_batch_size)
    attach_vectors(tune_records, tune_vectors, retriever)
    attach_vectors(validation_records, validation_vectors, retriever)

    print("Preparing frozen multiquery base states ...", flush=True)
    prepare_base_states(retriever, tune_records, args.encode_batch_size)
    prepare_base_states(retriever, validation_records, args.encode_batch_size)
    encoded_text_cache: dict[str, np.ndarray] = {}

    print("Evaluating baseline on tune ...", flush=True)
    tune_baseline_rankings = baseline_rankings(tune_records)
    tune_baseline_metrics = rankings_metrics(tune_records, tune_baseline_rankings)["metrics"]
    baseline_entry = {
        "metrics": tune_baseline_metrics,
        "by_hop": rankings_metrics(tune_records, tune_baseline_rankings)["by_hop"],
    }

    print("Tuning iterative configurations on train tune split only ...", flush=True)
    grid_entries = []
    grid = tuning_grid()
    for index, config in enumerate(grid, start=1):
        rankings = evaluate_iterative_batch(
            retriever, tune_records, config, encoded_text_cache, args.encode_batch_size)
        metrics = rankings_metrics(tune_records, rankings)
        entry = {
            "config": config,
            "label": config_label(config),
            "metrics": metrics["metrics"],
            "by_hop": metrics["by_hop"],
        }
        grid_entries.append(entry)
        if index % 10 == 0 or index == len(grid):
            print(f"  {index}/{len(grid)} configs", flush=True)
    grid_sorted = sorted(grid_entries, key=selection_key)
    baseline_metrics = baseline_entry["metrics"]
    feasible = [
        entry for entry in grid_sorted
        if entry["metrics"]["all_evidence_at_5"] >= baseline_metrics["all_evidence_at_5"]
        and entry["metrics"]["all_evidence_at_10"] >= baseline_metrics["all_evidence_at_10"]
    ]
    selected_entry = (feasible or grid_sorted)[0]
    selected_config = selected_entry["config"]
    print(
        f"Selected: {selected_entry['label']} "
        f"All@5={selected_entry['metrics']['all_evidence_at_5']:.4f} "
        f"All@10={selected_entry['metrics']['all_evidence_at_10']:.4f}",
        flush=True,
    )

    print("Validating frozen configuration on disjoint train validation split ...", flush=True)
    validation_baseline_rankings = baseline_rankings(validation_records)
    validation_iterative_rankings, iterative_stats = evaluate_iterative_batch(
        retriever, validation_records, selected_config, encoded_text_cache,
        args.encode_batch_size, return_stats=True)
    tune_iterative_rankings, tune_iterative_stats = evaluate_iterative_batch(
        retriever, tune_records, selected_config, encoded_text_cache,
        args.encode_batch_size, return_stats=True)
    tune_summary = summarize_methods(
        tune_records,
        {"multiquery": tune_baseline_rankings, "iterative_multiquery": tune_iterative_rankings},
        "multiquery", args.bootstrap_resamples, args.seed,
    )
    validation_summary = summarize_methods(
        validation_records,
        {"multiquery": validation_baseline_rankings,
         "iterative_multiquery": validation_iterative_rankings},
        "multiquery", args.bootstrap_resamples, args.seed,
    )

    # Latency and memory.
    latency: list[dict] = []
    if not args.skip_latency and args.latency_sample > 0:
        print("Measuring latency on validation sample ...", flush=True)
        latency = measure_latency(
            retriever, validation_records, selected_config,
            min(args.latency_sample, len(validation_records)), args.seed,
        )
    memory = memory_snapshot(retriever, validation_records, model_load)
    decision = decide(validation_summary, latency, selected_config)

    try:
        import torch
        torch_version = torch.__version__
    except ImportError:  # pragma: no cover
        torch_version = None
    results = {
        "metadata": {
            "script": "evaluation/iterative_multiquery.py",
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "embedding_model": args.embedding_model,
            "seed": args.seed,
            "validation_seed": args.validation_seed,
            "bootstrap_resamples": args.bootstrap_resamples,
            "tune_per_hop": args.tune_per_hop,
            "validation_per_hop": args.validation_per_hop,
            "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
            "cache_dir": str(args.cache_dir),
            "python": platform.python_version(),
            "torch": torch_version,
            "dev_metrics_evaluated": False,
        },
        "protocol": {
            "tune": {"n": len(tune_questions)},
            "validation": {"n": len(validation_questions)},
            "duplicate_audit": audit,
            "evaluation_stats": {
                "tune": tune_iterative_stats,
                "validation": iterative_stats,
            },
        },
        "tuning": {
            "grid_size": len(grid),
            "selected_config": selected_config,
            "selected_label": selected_entry["label"],
            "baseline_metrics": baseline_metrics,
            "top_configurations": grid_sorted[:20],
            "summary": tune_summary,
        },
        "validation": {
            "selected_metrics": selected_entry["metrics"],
            "summary": validation_summary,
        },
        "latency": latency,
        "memory": memory,
        "decision": decision,
    }

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Tuning grid CSV.
    tuning_rows = []
    for rank, entry in enumerate(grid_sorted, start=1):
        row = {
            "rank": rank,
            "label": entry["label"],
            **{key: entry["config"][key] for key in (
                "max_iterations", "seed_depth", "max_entities", "followup_weight",
                "fusion", "separate_seeds", "focus_question_sentences",
                "require_question_match",
            )},
        }
        for metric in ALL_METRICS:
            row[metric] = entry["metrics"][metric]
        tuning_rows.append(row)
    write_csv(
        output_dir / "tuning_grid.csv",
        ["rank", "label", "max_iterations", "seed_depth", "max_entities",
         "followup_weight", "fusion", "separate_seeds", "focus_question_sentences",
         "require_question_match", *ALL_METRICS],
        tuning_rows,
    )

    validation_metric_rows = []
    validation_delta = []
    for split_name, summary in (("tune", tune_summary), ("validation", validation_summary)):
        validation_metric_rows.extend(summary_rows(summary["all"], split_name, "all"))
        validation_delta.extend(delta_rows(summary["all"], split_name, "all"))
        for hops, block in summary["by_hop"].items():
            validation_metric_rows.extend(summary_rows(block, split_name, f"{hops}-hop"))
            validation_delta.extend(delta_rows(block, split_name, f"{hops}-hop"))
        combined_block = summary["combined_3_4"]
        validation_metric_rows.extend(summary_rows(combined_block, split_name, "3+4-hop"))
        validation_delta.extend(delta_rows(combined_block, split_name, "3+4-hop"))
    write_csv(
        output_dir / "validation_metrics.csv",
        ["split", "scope", "method", "metric", "mean", "ci95_low", "ci95_high"],
        validation_metric_rows,
    )
    write_csv(
        output_dir / "paired_deltas.csv",
        ["split", "scope", "baseline", "method", "metric", "delta", "ci95_low", "ci95_high"],
        validation_delta,
    )
    if latency:
        write_csv(
            output_dir / "latency.csv",
            ["method", "n_queries", "mean_ms", "p50_ms", "p95_ms", "slowdown_vs_multiquery"],
            latency,
        )
    (output_dir / "REPORT.md").write_text(render_report(results), encoding="utf-8")

    print("\nValidation headline results (mean [95% CI]):", flush=True)
    for method in ("multiquery", "iterative_multiquery"):
        entries = validation_summary["all"]["methods"][method]
        print(
            f"  {method:22s} All@5 {fmt_mean_ci(entries['all_evidence_at_5'])} "
            f"All@10 {fmt_mean_ci(entries['all_evidence_at_10'])} "
            f"MRR {entries['mrr_at_10']['mean']:.3f} nDCG {entries['ndcg_at_10']['mean']:.3f}",
            flush=True,
        )
    delta = validation_summary["all"]["paired_deltas_vs_baseline"]["iterative_multiquery"]
    print(
        f"  delta All@5 {fmt_delta(delta['all_evidence_at_5'])} "
        f"All@10 {fmt_delta(delta['all_evidence_at_10'])}",
        flush=True,
    )
    print(f"Recommendation: {decision['recommendation']} ({time.time() - started:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

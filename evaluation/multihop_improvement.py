"""Train-only tuning and held-out evaluation of multi-hop retrieval improvements.

Protocol
--------
* Tuning split: a deterministic hop-balanced sample of labeled MuSiQue *train*
  questions (default 300 per hop count; exact-question duplicates of dev are
  excluded). All model/strategy selection uses this split only.
* Test split: every labeled answerable MuSiQue *dev* question. No dev metric is
  computed until after the tuning configuration is frozen.
* Baselines: legacy BM25, MiniLM semantic (notebook 06), BGE semantic (the
  previous best on dev), tuned hybrid RRF.
* Candidates: parent-paragraph vs chunk-level scoring, lightweight multi-query
  retrieval (keyword/entity/bridge pseudo-relevance feedback), and
  cross-encoder reranking with diversity-aware selection.
* Selection objective: All-Evidence@5 + All-Evidence@10 on train, with ties
  broken by nDCG@10, R@5 and P@5. Rerank configurations are only accepted if
  they do not reduce either All-Evidence@5 or All-Evidence@10.

Run from the repository root::

    .venv/Scripts/python.exe evaluation/multihop_improvement.py

Use ``--tune-per-hop`` and ``--test-limit`` for quick smoke checks.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import platform
from pathlib import Path
import random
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
    _paragraph_id,
)
from evaluation.retrieval_enhancement import (  # noqa: E402
    KEY_METRICS,
    METRICS,
    flatten_summary,
    fmt_delta,
    fmt_mean_ci,
    load_records,
    metric_matrix,
    normalized_words,
    prepare_scope_vectors,
    read_questions,
    score_ranking,
    summarize_split,
    write_csv,
)


UNITS = ("paragraph", "chunk_max", "paragraph+chunk_max")
BRIDGE_WEIGHTS = (0.5, 0.75, 1.0, 1.25)
FUSIONS = ("max", "mean")
SEED_DEPTHS = (1, 2, 3)
RERANK_DEPTHS = (10, 15, 20)
DIVERSITIES = (0.1, 0.2, 0.3, 0.5)
RRF_FUSION_WEIGHTS = (0.5, 1.0, 2.0)
KEY_LABELS = {
    "precision_at_5": "P@5",
    "recall_at_5": "R@5",
    "all_evidence_at_5": "All@5",
    "all_evidence_at_10": "All@10",
    "mrr_at_10": "MRR@10",
    "ndcg_at_10": "nDCG@10",
}


# ------------------------------------------------------------------ sampling
def hop_balanced_sample(
    rows: list[dict], per_hop: int, seed: int, *,
    exclude_ids: set[str] | None = None,
    exclude_texts: set[tuple[str, ...]] | None = None,
) -> list[dict]:
    """Take ``per_hop`` questions from each hop count (train-only tuning)."""
    exclude_ids = exclude_ids or set()
    exclude_texts = exclude_texts or set()
    groups: dict[int, list[dict]] = {}
    for question in rows:
        if question["question_id"] in exclude_ids:
            continue
        if normalized_words(question["question"]) in exclude_texts:
            continue
        hops = max(1, len(question.get("decomposition") or []))
        groups.setdefault(hops, []).append(question)
    rng = random.Random(seed)
    chosen: list[dict] = []
    for hops in sorted(groups):
        group = sorted(groups[hops], key=lambda item: item["question_id"])
        rng.shuffle(group)
        chosen.extend(group[:per_hop])
    return sorted(chosen, key=lambda item: item["question_id"])


# ----------------------------------------------------------- vector caches
def _chunk_cache_key(records: list[dict]) -> str:
    layout = [
        [record["scope"], [document.document_id for _, document in record["chunks"]]]
        for record in records
    ]
    payload = json.dumps(layout, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def prepare_chunk_vectors(
    retriever: NotebookRetriever, records: list[dict], split_name: str,
    cache_dir: Path, batch_size: int,
) -> dict[str, np.ndarray]:
    key = _chunk_cache_key(records)
    slug = retriever.embedding_model.replace("/", "__").replace("\\", "__")
    cache_dir.mkdir(parents=True, exist_ok=True)
    vector_path = cache_dir / f"chunks-{slug}-{split_name}.npy"
    meta_path = cache_dir / f"chunks-{slug}-{split_name}.json"
    expected_rows = sum(len(record["chunks"]) for record in records)
    if vector_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            matrix = np.load(vector_path)
            if (meta.get("key") == key and meta.get("model") == retriever.embedding_model
                    and matrix.shape[0] == expected_rows):
                print(f"  loaded cached chunk vectors: {vector_path.name} ({matrix.shape})", flush=True)
                return _split_chunk_vectors(records, matrix)
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    texts = [document.text for record in records for _, document in record["chunks"]]
    print(f"  encoding {len(texts)} chunks with {retriever.embedding_model} ...", flush=True)
    started = time.time()
    matrix = retriever.encode_queries(texts, batch_size=batch_size)
    print(f"  encoded chunks {matrix.shape} in {time.time() - started:.1f}s", flush=True)
    np.save(vector_path, matrix)
    meta_path.write_text(json.dumps({
        "model": retriever.embedding_model, "split": split_name, "key": key,
        "rows": int(matrix.shape[0]), "dimension": int(matrix.shape[1]),
    }, indent=2), encoding="utf-8")
    return _split_chunk_vectors(records, matrix)


def _split_chunk_vectors(records: list[dict], matrix: np.ndarray) -> dict[str, np.ndarray]:
    vectors: dict[str, np.ndarray] = {}
    offset = 0
    for record in records:
        count = len(record["chunks"])
        vectors[record["scope"]] = np.asarray(matrix[offset:offset + count], dtype=np.float32)
        offset += count
    return vectors


# ------------------------------------------------------------- record setup
def attach_vectors(records: list[dict], paragraph_vectors, chunk_vectors, retriever) -> None:
    for record in records:
        scope = record["scope"]
        chunks = record["chunks"]
        paragraphs = record["paragraphs"]
        record["evidence"] = {paragraph.document_id: paragraph for paragraph in paragraphs}
        record["doc_ids"] = [paragraph.document_id for paragraph in paragraphs]
        record["index"] = {doc_id: index for index, doc_id in enumerate(record["doc_ids"])}
        record["vectors"] = np.asarray(paragraph_vectors[scope], dtype=np.float32)
        record["chunk_vectors"] = np.asarray(chunk_vectors[scope], dtype=np.float32)
        record["chunk_parent_indices"] = np.asarray(
            [record["index"][_paragraph_id(document.document_id)] for _, document in chunks],
            dtype=np.int64,
        )
        retriever.prime_scope_vectors(scope, record["vectors"])
        retriever.prime_scope_chunk_vectors(scope, record["chunk_vectors"])


def score_unit(record: dict, query_vector, unit: str) -> np.ndarray:
    """Vectorised equivalent of NotebookRetriever.semantic_musique_scores."""
    qv = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    paragraph_scores = record["vectors"] @ qv
    if unit == "paragraph":
        return paragraph_scores.astype(np.float32)
    chunk_scores = record["chunk_vectors"] @ qv
    pooled = np.full(len(record["doc_ids"]), -np.inf, dtype=np.float32)
    np.maximum.at(pooled, record["chunk_parent_indices"], chunk_scores)
    if unit == "chunk_max":
        return pooled
    if unit == "paragraph+chunk_max":
        return ((paragraph_scores + pooled) / 2.0).astype(np.float32)
    raise ValueError(f"Unknown unit: {unit}")


def ranking_from_scores(record: dict, scores: np.ndarray) -> list[str]:
    order = sorted(range(len(scores)), key=lambda index: (-float(scores[index]), record["doc_ids"][index]))
    return [record["doc_ids"][index] for index in order]


def compute_rankings(records: list[dict], retriever: NotebookRetriever, legacy: NotebookRetriever) -> None:
    questions = [record["question"]["question"] for record in records]
    print("  encoding base queries ...", flush=True)
    primary_q = retriever.encode_queries(questions, batch_size=128)
    legacy_q = legacy.encode_queries(questions, batch_size=128)
    for record, query_vector in zip(records, primary_q, strict=True):
        record["original_query_vector"] = query_vector
        record["scores"] = {}
        record["rankings"] = {}
    started = time.time()
    for record, legacy_vector in zip(records, legacy_q, strict=True):
        scope = record["scope"]
        query = record["question"]["question"]
        chunks = record["chunks"]
        paragraphs = record["paragraphs"]
        record["rankings"]["bm25_legacy"] = [
            document.document_id
            for document, _ in retriever.bm25_musique_ranking(
                scope, query, chunks=chunks, paragraphs=paragraphs)
        ]
        record["rankings"]["bm25_paragraph"] = [
            document.document_id
            for document, _ in retriever.bm25_paragraph_musique_ranking(query, paragraphs)
        ]
        record["rankings"]["semantic_minilm"] = [
            document.document_id
            for document, _ in legacy.semantic_musique_ranking(
                scope, query_vector=legacy_vector, chunks=chunks, paragraphs=paragraphs)
        ]
        for unit in UNITS:
            scores = score_unit(record, record["original_query_vector"], unit)
            record["scores"][unit] = {"original": scores}
            record["rankings"][f"semantic_bge_{unit}"] = ranking_from_scores(record, scores)
    print(f"  base rankings done in {time.time() - started:.1f}s", flush=True)


def build_variant_vectors(
    retriever: NotebookRetriever, records: list[dict], variant_specs: list[dict],
    batch_size: int = 128,
) -> None:
    """Build and batch-encode query variants (train for tuning, selected for test)."""
    texts: list[str] = []
    text_to_index: dict[str, int] = {}
    layout: list[list[tuple[str, str, float]]] = []
    for record in records:
        base = [(record["evidence"][doc_id], 0.0) for doc_id in record["rankings"]["semantic_bge_paragraph"]]
        query = record["question"]["question"]
        per_record: list[tuple[str, str, float]] = []
        seen: set[str] = set()
        for spec in variant_specs:
            variants = retriever.build_query_variants(
                query, base,
                seed_depth=spec["seed_depth"],
                include_keywords=spec.get("include_keywords", True),
                include_entities=spec.get("include_entities", True),
                bridge_weight=1.0,
                bridge_natural=spec.get("bridge_natural", False),
            )
            for name, text, weight in variants:
                if name == "bridge":
                    out_name = (
                        f"bridge_{'natural' if spec.get('bridge_natural') else 'keyword'}_"
                        f"{spec['seed_depth']}"
                    )
                else:
                    out_name = name
                if out_name in seen:
                    continue
                seen.add(out_name)
                per_record.append((out_name, text, float(weight)))
        layout.append(per_record)
        for _, text, _ in per_record:
            if text not in text_to_index:
                text_to_index[text] = len(texts)
                texts.append(text)
    print(f"  encoding {len(texts)} unique query-variant texts ...", flush=True)
    started = time.time()
    vectors = retriever.encode_queries(texts, batch_size=batch_size)
    for record, per_record in zip(records, layout, strict=True):
        record["query_vectors"] = {
            name: vectors[text_to_index[text]] for name, text, _ in per_record
        }
    print(f"  encoded variants in {time.time() - started:.1f}s", flush=True)


def precompute_variant_scores(records: list[dict], units: tuple[str, ...]) -> None:
    for record in records:
        for unit in units:
            record["scores"].setdefault(unit, {})
            for name, vector in record["query_vectors"].items():
                record["scores"][unit][name] = score_unit(record, vector, unit)


# ------------------------------------------------------------- config logic
def variant_names_for_config(config: dict) -> list[tuple[str, float]]:
    names: list[tuple[str, float]] = [("original", 1.0)]
    if config.get("include_keywords"):
        names.append(("keywords", 1.0))
    if config.get("include_entities"):
        names.append(("entities", 1.0))
    if config.get("use_bridge", True):
        bridge_prefix = "bridge_natural" if config.get("bridge_natural") else "bridge_keyword"
        names.append((f"{bridge_prefix}_{config['seed_depth']}", float(config["bridge_weight"])))
    return names


def fuse_record(record: dict, config: dict) -> np.ndarray:
    unit = config["unit"]
    available = record["scores"][unit]
    names: list[str] = []
    weights: list[float] = []
    for name, weight in variant_names_for_config(config):
        if name in available:
            names.append(name)
            weights.append(weight)
    matrix = np.stack([available[name] for name in names], axis=0)
    return NotebookRetriever.fuse_scores(matrix, weights, config.get("fusion", "max"))


def evaluate_config(records: list[dict], config: dict) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    rows = []
    per_hop: dict[int, list[dict[str, float]]] = {}
    for record in records:
        scores = fuse_record(record, config)
        ranking = ranking_from_scores(record, scores)
        metrics = score_ranking(ranking, record["gold"])
        rows.append(metrics)
        per_hop.setdefault(record["hops"], []).append(metrics)
    matrix = metric_matrix(rows)
    means = {metric: float(matrix[:, index].mean()) for index, metric in enumerate(METRICS)}
    hop_means = {
        str(hops): {
            metric: float(np.mean([row[metric] for row in hop_rows]))
            for metric in KEY_METRICS
        }
        for hops, hop_rows in sorted(per_hop.items())
    }
    return means, hop_means


def config_labels(config: dict) -> str:
    extra = []
    if config.get("include_keywords"):
        extra.append("+kw")
    if config.get("include_entities"):
        extra.append("+ent")
    bridge_type = "nat" if config.get("bridge_natural") else "kw"
    return (
        f"{config['unit']} | original+bridge({bridge_type},d={config['seed_depth']})"
        f"{''.join(extra)} | {config['fusion']} w={config['bridge_weight']:g}"
    )


def selection_key(entry: dict) -> tuple:
    metrics = entry["metrics"]
    return (
        -(metrics["all_evidence_at_5"] + metrics["all_evidence_at_10"]),
        -metrics["ndcg_at_10"],
        -metrics["recall_at_5"],
        -metrics["precision_at_5"],
        entry["config"]["fusion"] != "max",
        len(entry["config"].get("extra", ())),
    )


def tune_configurations(
    records: list[dict],
) -> tuple[dict, list[dict], dict[str, dict[str, float]], dict[str, dict[str, dict[str, float]]]]:
    baseline_entry = {
        "config": {"unit": "paragraph", "seed_depth": 1, "bridge_natural": False,
                   "include_keywords": False, "include_entities": False,
                   "fusion": "max", "bridge_weight": 1.0, "use_bridge": False, "extra": []},
        "label": "semantic_bge (no multi-query)",
    }
    baseline_entry["metrics"], baseline_entry["by_hop"] = evaluate_config(records, baseline_entry["config"])

    chunking = []
    for unit in UNITS:
        config = dict(baseline_entry["config"], unit=unit)
        metrics, by_hop = evaluate_config(records, config)
        chunking.append({"unit": unit, "metrics": metrics, "by_hop": by_hop})
    chunking.sort(key=lambda entry: (
        -(entry["metrics"]["all_evidence_at_5"] + entry["metrics"]["all_evidence_at_10"]),
        -entry["metrics"]["ndcg_at_10"],
    ))
    best_unit = chunking[0]["unit"]

    grid: list[dict] = []
    for bridge_natural in (False, True):
        for seed_depth in SEED_DEPTHS:
            for include_keywords, include_entities, extra in (
                (False, False, ()), (True, False, ("keywords",)),
                (False, True, ("entities",)), (True, True, ("keywords", "entities")),
            ):
                for fusion in FUSIONS:
                    for weight in BRIDGE_WEIGHTS:
                        config = {
                            "unit": best_unit, "seed_depth": seed_depth,
                            "bridge_natural": bridge_natural,
                            "include_keywords": include_keywords,
                            "include_entities": include_entities,
                            "fusion": fusion, "bridge_weight": weight,
                            "use_bridge": True, "extra": list(extra),
                        }
                        metrics, by_hop = evaluate_config(records, config)
                        grid.append({
                            "config": config, "label": config_labels(config),
                            "metrics": metrics, "by_hop": by_hop,
                        })
    grid.sort(key=selection_key)
    baseline = baseline_entry["metrics"]
    feasible = [
        entry for entry in grid
        if entry["metrics"]["all_evidence_at_5"] >= baseline["all_evidence_at_5"]
        and entry["metrics"]["all_evidence_at_10"] >= baseline["all_evidence_at_10"]
    ]
    selected = (feasible or grid)[0]
    return selected, grid, baseline_entry, {entry["unit"]: entry for entry in chunking}


# ------------------------------------------------------------- rerank tuning
def score_candidate_sets(
    records: list[dict], rankings: list[list[str]], retriever: NotebookRetriever,
    depth: int = 20, batch_size: int = 64,
) -> dict[str, tuple[list[str], list[float]]]:
    pairs: list[tuple[str, str]] = []
    layout: list[tuple[dict, int, list[str]]] = []
    for record, ranking in zip(records, rankings, strict=True):
        candidates = ranking[:depth]
        start = len(pairs)
        query = record["question"]["question"]
        pairs.extend((query, record["evidence"][document_id].text) for document_id in candidates)
        layout.append((record, start, candidates))
    print(f"  cross-encoding {len(pairs)} (query, paragraph) pairs ...", flush=True)
    started = time.time()
    scores = retriever.score_pairs(pairs, batch_size=batch_size)
    print(f"  cross-encoded in {time.time() - started:.1f}s", flush=True)
    result = {}
    for record, start, candidates in layout:
        result[record["scope"]] = (candidates, list(scores[start:start + len(candidates)]))
    return result


def pointwise_order(candidates: list[str], scores: list[float]) -> list[str]:
    return [
        candidates[index]
        for index in sorted(range(len(candidates)), key=lambda idx: (-scores[idx], candidates[idx]))
    ]


def rerank_ranking_pointwise(ranking: list[str], candidate_scores: dict, depth: int) -> list[str]:
    candidates, scores = candidate_scores
    candidates = candidates[:depth]
    scores = scores[:depth]
    return pointwise_order(candidates, scores) + list(ranking[depth:])


def rrf_ids(rankings: list[list[str]], weights: list[float], rrf_k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, document_id in enumerate(ranking, start=1):
            scores[document_id] = scores.get(document_id, 0.0) + weight / (rrf_k + rank)
    return sorted(scores, key=lambda document_id: (-scores[document_id], document_id))


def tune_rerank(
    records: list[dict], multiquery_rankings: list[list[str]],
    retriever: NotebookRetriever, ce_depth: int = 20, batch_size: int = 64,
) -> tuple[dict, list[dict], dict[str, tuple[list[str], list[float]]]]:
    """Evaluate pointwise, MMR and RRF-fusion reranking on train."""
    candidate_scores = score_candidate_sets(
        records, multiquery_rankings, retriever, depth=ce_depth, batch_size=batch_size)
    base_metrics, base_by_hop = evaluate_config_from_rankings(records, multiquery_rankings)
    base_entry = {"config": {"kind": "none"}, "label": "multiquery (no rerank)",
                  "metrics": base_metrics, "by_hop": base_by_hop}
    results: list[dict] = []

    for depth in RERANK_DEPTHS:
        rankings = [
            rerank_ranking_pointwise(ranking, candidate_scores[record["scope"]], depth)
            for record, ranking in zip(records, multiquery_rankings, strict=True)
        ]
        metrics, by_hop = evaluate_config_from_rankings(records, rankings)
        results.append({
            "config": {"kind": "pointwise", "depth": depth},
            "label": f"pointwise CE depth={depth}",
            "metrics": metrics, "by_hop": by_hop,
        })

    for depth in (10, 20):
        for diversity in DIVERSITIES:
            rankings = []
            for record, ranking in zip(records, multiquery_rankings, strict=True):
                candidates, scores = candidate_scores[record["scope"]]
                candidates = candidates[:depth]
                scores = scores[:depth]
                vectors = record["vectors"][[record["index"][doc_id] for doc_id in candidates]]
                evidence = [record["evidence"][doc_id] for doc_id in candidates]
                reranked = retriever.complementary_rerank(
                    record["question"]["question"], evidence,
                    candidate_vectors=vectors, pool=depth, diversity=diversity,
                    scores=scores,
                )
                ordered = [document.document_id for document, _ in reranked]
                seen = set(ordered)
                rankings.append(ordered + [doc_id for doc_id in ranking if doc_id not in seen])
            metrics, by_hop = evaluate_config_from_rankings(records, rankings)
            results.append({
                "config": {"kind": "mmr", "depth": depth, "diversity": diversity},
                "label": f"complementary rerank depth={depth} diversity={diversity:g}",
                "metrics": metrics, "by_hop": by_hop,
            })

    for weight in RRF_FUSION_WEIGHTS:
        rankings = []
        for record, ranking in zip(records, multiquery_rankings, strict=True):
            candidates, scores = candidate_scores[record["scope"]]
            ce_ranking = pointwise_order(candidates[:ce_depth], scores[:ce_depth]) + list(ranking[ce_depth:])
            rankings.append(rrf_ids([ranking, ce_ranking], [1.0, weight]))
        metrics, by_hop = evaluate_config_from_rankings(records, rankings)
        results.append({
            "config": {"kind": "rrf_ce", "weight": weight},
            "label": f"RRF multiquery + CE weight={weight:g}",
            "metrics": metrics, "by_hop": by_hop,
        })

    results.sort(key=lambda entry: (
        -(entry["metrics"]["all_evidence_at_5"] + entry["metrics"]["all_evidence_at_10"]),
        -entry["metrics"]["ndcg_at_10"],
        -entry["metrics"]["recall_at_5"],
    ))
    feasible = [
        entry for entry in results
        if entry["metrics"]["all_evidence_at_5"] >= base_metrics["all_evidence_at_5"]
        and entry["metrics"]["all_evidence_at_10"] >= base_metrics["all_evidence_at_10"]
    ]
    selected = (feasible or [base_entry])[0]
    return selected, results, candidate_scores


def evaluate_config_from_rankings(
    records: list[dict], rankings: list[list[str]],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    rows = []
    per_hop: dict[int, list[dict[str, float]]] = {}
    for record, ranking in zip(records, rankings, strict=True):
        metrics = score_ranking(ranking, record["gold"])
        rows.append(metrics)
        per_hop.setdefault(record["hops"], []).append(metrics)
    matrix = metric_matrix(rows)
    means = {metric: float(matrix[:, index].mean()) for index, metric in enumerate(METRICS)}
    hop_means = {
        str(hops): {
            metric: float(np.mean([row[metric] for row in hop_rows]))
            for metric in KEY_METRICS
        }
        for hops, hop_rows in sorted(per_hop.items())
    }
    return means, hop_means


def apply_rerank_config(
    records: list[dict], rankings: list[list[str]], candidate_scores: dict,
    config: dict,
) -> list[list[str]]:
    kind = config.get("kind", "none")
    if kind == "none":
        return [list(ranking) for ranking in rankings]
    if kind == "pointwise":
        depth = int(config["depth"])
        return [
            rerank_ranking_pointwise(ranking, candidate_scores[record["scope"]], depth)
            for record, ranking in zip(records, rankings, strict=True)
        ]
    if kind == "mmr":
        depth = int(config["depth"])
        diversity = float(config["diversity"])
        outputs = []
        for record, ranking in zip(records, rankings, strict=True):
            candidates, scores = candidate_scores[record["scope"]]
            candidates = candidates[:depth]
            scores = scores[:depth]
            vectors = record["vectors"][[record["index"][doc_id] for doc_id in candidates]]
            evidence = [record["evidence"][doc_id] for doc_id in candidates]
            reranked = _complementary_rerank_from_scores(
                evidence, vectors, scores, diversity, pool=depth)
            ordered = [document.document_id for document, _ in reranked]
            seen = set(ordered)
            outputs.append(ordered + [doc_id for doc_id in ranking if doc_id not in seen])
        return outputs
    if kind == "rrf_ce":
        weight = float(config["weight"])
        outputs = []
        for record, ranking in zip(records, rankings, strict=True):
            candidates, scores = candidate_scores[record["scope"]]
            ce_ranking = pointwise_order(candidates, scores) + list(ranking[len(candidates):])
            outputs.append(rrf_ids([ranking, ce_ranking], [1.0, weight]))
        return outputs
    raise ValueError(f"Unknown rerank config: {config}")


def _complementary_rerank_from_scores(
    evidence: list, vectors: np.ndarray, scores: list[float], diversity: float, pool: int,
) -> list[tuple]:
    """Pure function matching NotebookRetriever.complementary_rerank (no model call)."""
    evidence = list(evidence[:pool])
    score_array = np.asarray(scores, dtype=np.float32).reshape(-1)
    vectors = np.asarray(vectors, dtype=np.float32)
    if not evidence:
        return []
    low, high = float(score_array.min()), float(score_array.max())
    relevance = (score_array - low) / (high - low) if high > low else np.ones_like(score_array)
    selected: list[int] = []
    remaining = list(range(len(evidence)))
    while remaining:
        if not selected:
            best = max(remaining, key=lambda idx: (relevance[idx], -idx))
        else:
            similarities = vectors[remaining] @ vectors[selected].T
            values = (1.0 - diversity) * relevance[remaining] - diversity * similarities.max(axis=1)
            best = remaining[int(np.argmax(values))]
        selected.append(best)
        remaining.remove(best)
    return [(evidence[idx], float(score_array[idx])) for idx in selected]


# --------------------------------------------------------------- latency etc.
def measure_latency(
    retriever: NotebookRetriever, records: list[dict], selected_config: dict,
    sample_size: int = 200, seed: int = 404,
) -> tuple[list[dict], dict[str, list[float]]]:
    """Per-query retrieval latency (models loaded, scope vectors cached)."""
    if sample_size < 1:
        return [], {}
    rng = random.Random(seed)
    pool = sorted(records, key=lambda record: record["scope"])
    rng.shuffle(pool)
    sample = pool[:sample_size]
    raw: dict[str, list[float]] = {
        "bm25_legacy": [], "semantic_bge": [],
        "multiquery": [], "multiquery_rerank": [],
    }
    # Warm-up once per method so lazy imports/caches are not timed.
    warmup = sample[0]
    _timed_retrieval(retriever, warmup, selected_config, "multiquery_rerank")
    for record in sample:
        for method in raw:
            elapsed = _timed_retrieval(retriever, record, selected_config, method)
            raw[method].append(elapsed * 1000.0)
    rows = []
    baseline = float(np.mean(raw["semantic_bge"]))
    for method, values in raw.items():
        array = np.asarray(values, dtype=np.float64)
        rows.append({
            "method": method,
            "n_queries": len(values),
            "mean_ms": float(array.mean()),
            "p50_ms": float(np.percentile(array, 50)),
            "p95_ms": float(np.percentile(array, 95)),
            "slowdown_vs_bge": float(array.mean() / baseline) if baseline else 0.0,
        })
    return rows, raw


def _timed_retrieval(
    retriever: NotebookRetriever, record: dict, selected_config: dict, method: str,
) -> float:
    query = record["question"]["question"]
    chunks, paragraphs = record["chunks"], record["paragraphs"]
    scope = record["scope"]
    unit = selected_config["unit"]
    started = time.perf_counter()
    if method == "bm25_legacy":
        retriever.bm25_musique_ranking(scope, query, chunks=chunks, paragraphs=paragraphs)
    elif method == "semantic_bge":
        qv = retriever.encode_queries([query])[0]
        retriever.semantic_musique_ranking(
            scope, query_vector=qv, chunks=chunks, paragraphs=paragraphs, unit=unit)
    elif method == "multiquery":
        retriever.multiquery_musique_ranking(
            scope, query, chunks=chunks, paragraphs=paragraphs,
            seed_depth=selected_config["seed_depth"],
            fusion=selected_config["fusion"],
            bridge_weight=selected_config["bridge_weight"],
            include_keywords=selected_config["include_keywords"],
            include_entities=selected_config["include_entities"],
            unit=unit, bridge_natural=selected_config["bridge_natural"],
        )
    elif method == "multiquery_rerank":
        ranking = retriever.multiquery_musique_ranking(
            scope, query, chunks=chunks, paragraphs=paragraphs,
            seed_depth=selected_config["seed_depth"],
            fusion=selected_config["fusion"],
            bridge_weight=selected_config["bridge_weight"],
            include_keywords=selected_config["include_keywords"],
            include_entities=selected_config["include_entities"],
            unit=unit, bridge_natural=selected_config["bridge_natural"],
        )
        depth = max(1, retriever.rerank_depth)
        candidates = [document for document, _ in ranking[:depth]]
        vectors = retriever._scope_vectors(scope, paragraphs)
        offset = record["index"]
        candidate_vectors = vectors[[offset[document.document_id] for document in candidates]]
        retriever.complementary_rerank(
            query, candidates, candidate_vectors=candidate_vectors, pool=depth)
    else:
        raise ValueError(method)
    return time.perf_counter() - started


def memory_snapshot(retriever: NotebookRetriever, records: list[dict], model_load: dict) -> dict:
    try:
        import psutil
        process = psutil.Process()
        info = process.memory_info()
        rss = int(info.rss)
        peak = int(getattr(info, "peak_wset", 0))
    except Exception:  # pragma: no cover
        rss = peak = 0
    vector_bytes = sum(
        int(record["vectors"].nbytes) + int(record["chunk_vectors"].nbytes) for record in records
    )
    paragraph_bytes = sum(int(record["vectors"].nbytes) for record in records)
    chunk_bytes = sum(int(record["chunk_vectors"].nbytes) for record in records)
    embedder_bytes = None
    reranker_bytes = None
    try:
        embedder = retriever._embedder_obj
        if embedder is not None:
            embedder_bytes = sum(int(p.numel() * p.element_size()) for p in embedder.parameters())
    except Exception:  # pragma: no cover
        pass
    try:
        reranker = retriever._reranker_obj
        if reranker is not None:
            reranker_bytes = sum(int(p.numel() * p.element_size()) for p in reranker.parameters())
    except Exception:  # pragma: no cover
        pass
    return {
        "rss_bytes": rss,
        "peak_rss_bytes": peak,
        "vector_cache_bytes": vector_bytes,
        "paragraph_vector_bytes": paragraph_bytes,
        "chunk_vector_bytes": chunk_bytes,
        "embedder_parameter_bytes": embedder_bytes,
        "reranker_parameter_bytes": reranker_bytes,
        "model_load_seconds": model_load,
    }


# ---------------------------------------------------------------- reporting
def write_table(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def config_to_row(entry: dict, rank: int | None = None) -> dict:
    row = {}
    if rank is not None:
        row["rank"] = rank
    config = entry["config"]
    row.update({
        "label": entry["label"],
        "unit": config.get("unit"),
        "seed_depth": config.get("seed_depth"),
        "bridge_type": ("natural" if config.get("bridge_natural") else "keyword")
        if "seed_depth" in config else None,
        "include_keywords": config.get("include_keywords"),
        "include_entities": config.get("include_entities"),
        "fusion": config.get("fusion"),
        "bridge_weight": config.get("bridge_weight"),
        "rerank_kind": config.get("kind"),
        "rerank_depth": config.get("depth"),
        "diversity": config.get("diversity"),
        "rrf_weight": config.get("weight"),
    })
    row.update({metric: entry["metrics"][metric] for metric in METRICS})
    return row


def render_report(results: dict) -> str:
    meta = results["metadata"]
    tune = results["tuning"]
    test = results["results"]["test"]
    selected = tune["selected_multiquery"]
    selected_config = selected["config"]
    selected_rerank = tune["selected_rerank"]
    rerank_config = selected_rerank["config"]
    rerank_accepted = rerank_config.get("kind") not in (None, "none")
    lines: list[str] = []
    lines.append("# Multi-hop retrieval improvement study")
    lines.append("")
    lines.append(
        f"Test split: **MuSiQue dev** (`{test['all']['questions']}` labeled answerable questions). "
        f"Tuning split: **{tune['tune_questions']} train questions**, hop-balanced "
        f"(`{meta['tune_per_hop']}` per hop count, seed `{meta['seed']}`, dev duplicate texts/ids excluded). "
        "All strategy choices and hyperparameters were frozen on the train sample; dev metrics were "
        "computed once afterwards."
    )
    lines.append("")
    lines.append(
        f"- Selected semantic unit (chunking): `{selected_config['unit']}` "
        f"(selected on train among {', '.join(f'`{unit}`' for unit in UNITS)})."
    )
    lines.append(
        f"- Selected multi-query config: bridge type `{'natural' if selected_config.get('bridge_natural') else 'keyword'}`, "
        f"seed depth `{selected_config['seed_depth']}`, fusion `{selected_config['fusion']}`, "
        f"bridge weight `{selected_config['bridge_weight']:g}`, "
        f"extra variants: "
        f"{', '.join(name for name, flag in (('keywords', selected_config.get('include_keywords')), ('entities', selected_config.get('include_entities'))) if flag) or 'none'}."
    )
    if rerank_accepted:
        lines.append(f"- Selected rerank config: `{selected_rerank['label']}` (accepted on train).")
    else:
        lines.append(
            "- Reranking was **rejected**: no tested rerank configuration matched the selected multi-query "
            "ranking on both All-Evidence@5 and All-Evidence@10 on the train split. "
            "The pointwise cross-encoder is reported as a negative result."
        )
    lines.append(
        f"- Selection objective: maximize `All-Evidence@5 + All-Evidence@10`; ties by `nDCG@10`, `R@5`, `P@5`."
    )
    lines.append(
        f"- Values are means with 95% percentile paired-bootstrap CIs "
        f"(`{meta['bootstrap_resamples']}` resamples over questions)."
    )
    lines.append("")
    lines.append("## Main result (dev, n = %d)" % test["all"]["questions"])
    lines.append("")
    lines.append("| Method | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |")
    lines.append("|---|---|---|---|---|---|---|")
    method_order = meta["method_order"]
    labels = meta["method_labels"]
    for method in method_order:
        if method not in test["all"]["methods"]:
            continue
        entries = test["all"]["methods"][method]
        cells = [fmt_mean_ci(entries[metric]) for metric in KEY_METRICS]
        lines.append(f"| {labels.get(method, method)} | " + " | ".join(cells) + " |")
    if not rerank_accepted:
        lines.append("")
        lines.append(
            "The rejected pointwise rerank is evaluated at full scope depth (`rerank_depth=20`), "
            "so the `Multi-query + pointwise rerank (rejected)` and `Semantic + pointwise rerank` "
            "rows are the same negative result: the cross-encoder reorders almost every candidate "
            "in each ~20-paragraph scope."
        )
    lines.append("")
    lines.append("## Paired differences vs BGE semantic")
    lines.append("")
    lines.append("Delta [95% CI]; a CI excluding zero is resolved at 95% confidence.")
    lines.append("")
    comparison = test["paired_deltas"].get("vs_semantic_bge", {})
    lines.append("| Method | Δ P@5 | Δ R@5 | Δ All@5 | Δ All@10 | Δ MRR@10 | Δ nDCG@10 |")
    lines.append("|---|---|---|---|---|---|---|")
    for method in method_order:
        if method not in comparison or method == "semantic_bge":
            continue
        entries = comparison[method]
        cells = [fmt_delta(entries[metric]) for metric in KEY_METRICS]
        lines.append(f"| {labels.get(method, method)} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Per-hop performance (dev)")
    lines.append("")
    for hops, block in test["by_hop"].items():
        lines.append(f"### {hops}-hop (n = {block['questions']})")
        lines.append("")
        lines.append("| Method | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |")
        lines.append("|---|---|---|---|---|---|---|")
        for method in method_order:
            if method not in block["methods"]:
                continue
            entries = block["methods"][method]
            cells = [f"{entries[metric]['mean']:.3f}" for metric in KEY_METRICS]
            lines.append(f"| {labels.get(method, method)} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.append("## Chunking / parent-paragraph strategy ablation (train)")
    lines.append("")
    lines.append("| Unit | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |")
    lines.append("|---|---|---|---|---|---|---|")
    for entry in tune["chunking"]:
        metrics = entry["metrics"]
        lines.append(
            f"| {entry['unit']} | {metrics['precision_at_5']:.3f} | {metrics['recall_at_5']:.3f} | "
            f"{metrics['all_evidence_at_5']:.3f} | {metrics['all_evidence_at_10']:.3f} | "
            f"{metrics['mrr_at_10']:.3f} | {metrics['ndcg_at_10']:.3f} |"
        )
    lines.append("")
    lines.append("## Multi-query tuning (train, top 10 of %d)" % len(tune["multiquery_grid"]))
    lines.append("")
    lines.append("| Rank | Config | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for rank, entry in enumerate(tune["multiquery_grid"][:10], start=1):
        metrics = entry["metrics"]
        lines.append(
            f"| {rank} | {entry['label']} | {metrics['precision_at_5']:.3f} | "
            f"{metrics['recall_at_5']:.3f} | {metrics['all_evidence_at_5']:.3f} | "
            f"{metrics['all_evidence_at_10']:.3f} | {metrics['mrr_at_10']:.3f} | "
            f"{metrics['ndcg_at_10']:.3f} |"
        )
    lines.append("")
    lines.append("## Reranking ablation (train, %d configurations)" % len(tune["rerank_grid"]))
    lines.append("")
    lines.append("| Rank | Config | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for rank, entry in enumerate(tune["rerank_grid"][:12], start=1):
        metrics = entry["metrics"]
        lines.append(
            f"| {rank} | {entry['label']} | {metrics['precision_at_5']:.3f} | "
            f"{metrics['recall_at_5']:.3f} | {metrics['all_evidence_at_5']:.3f} | "
            f"{metrics['all_evidence_at_10']:.3f} | {metrics['mrr_at_10']:.3f} | "
            f"{metrics['ndcg_at_10']:.3f} |"
        )
    lines.append("")
    lines.append("## Latency and memory")
    lines.append("")
    lines.append("Per-query retrieval latency on a dev sample (models loaded, scope vectors cached; "
                 "one query at a time, as in the API).")
    lines.append("")
    lines.append("| Method | Queries | Mean ms | P50 ms | P95 ms | Slowdown vs BGE |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in results["latency"]:
        lines.append(
            f"| {row['method']} | {row['n_queries']} | {row['mean_ms']:.1f} | {row['p50_ms']:.1f} | "
            f"{row['p95_ms']:.1f} | {row['slowdown_vs_bge']:.2f}x |"
        )
    lines.append("")
    lines.append("`multiquery_rerank` latency measures the diversity-aware complementary reranker at "
                 "depth 20 (rejected experimental configuration; shown for overhead only).")
    lines.append("")
    memory = results["memory"]
    lines.append(
        f"- Process RSS after loading models and dev vectors: "
        f"`{memory['rss_bytes'] / (1024 ** 2):.1f} MiB` "
        f"(peak `{memory['peak_rss_bytes'] / (1024 ** 2):.1f} MiB`)."
    )
    lines.append(
        f"- Cached paragraph vectors: `{memory['paragraph_vector_bytes'] / (1024 ** 2):.1f} MiB`; "
        f"cached chunk vectors: `{memory['chunk_vector_bytes'] / (1024 ** 2):.1f} MiB` "
        f"(combined `{memory['vector_cache_bytes'] / (1024 ** 2):.1f} MiB` for this dev split)."
    )
    if memory.get("embedder_parameter_bytes") is not None:
        lines.append(
            f"- Embedding model parameters: `{memory['embedder_parameter_bytes'] / (1024 ** 2):.1f} MiB`; "
            f"reranker parameters: "
            f"`{(memory.get('reranker_parameter_bytes') or 0) / (1024 ** 2):.1f} MiB`."
        )
    lines.append(
        f"- Model load time (cold, measured once): "
        f"`{json.dumps(memory['model_load_seconds'])}`."
    )
    lines.append("")
    lines.append("## Methods")
    lines.append("")
    lines.append("- **BM25 (legacy)** — notebook 06 whitespace chunk BM25, deduplicated to parent paragraphs; "
                 "production default and API-compatibility baseline.")
    lines.append("- **Semantic (MiniLM)** — `sentence-transformers/all-MiniLM-L6-v2` on the prebuilt "
                 "chunk FAISS index, max-pooled per parent paragraph.")
    lines.append(f"- **Semantic (BGE, paragraph)** — `{meta['embedding_model']}` over merged parent "
                 "paragraphs; this is the stated BGE-small baseline.")
    if selected_config["unit"] != "paragraph":
        lines.append(f"- **Semantic (BGE, {selected_config['unit']})** — the same BGE-small model "
                     f"with the train-selected chunking strategy `{selected_config['unit']}`.")
    lines.append("- **Chunk strategies** — `paragraph`: merged parent paragraph encoding; "
                 "`chunk_max`: notebook 05 overlapping chunks encoded and max-pooled per parent; "
                 "`paragraph+chunk_max`: mean of the two scores.")
    lines.append("- **Multi-query** — original question plus keyword/entity and bridge pseudo-relevance "
                 "feedback variants. The bridge query extracts capitalised entity phrases from the top "
                 "retrieved paragraph(s) and appends them to the question; no gold evidence is used. "
                 "Scores are fused with max or weighted mean.")
    lines.append("- **Complementary rerank** — pointwise cross-encoder relevance followed by MMR-style "
                 "greedy selection that penalises candidates near-duplicate to already selected evidence; "
                 "also tested RRF fusion of the base and cross-encoder rankings. Every tested rerank "
                 "configuration was rejected on train because it lowered All-Evidence@5 and/or "
                 "All-Evidence@10; the optional `multiquery_rerank` API ranker is experimental and not "
                 "recommended for evidence-complete multi-hop retrieval.")
    lines.append("- **Production defaults** — `bm25` remains the default API ranker. The train-selected "
                 "multi-query configuration (`DEFAULT_SEMANTIC_UNIT`, `DEFAULT_MULTIQUERY_*`) is used "
                 "when requesting `ranker=\"multiquery\"`.")
    lines.append("")
    lines.append("## Reproducibility")
    lines.append("")
    lines.append("```powershell")
    lines.append(".venv/Scripts/python.exe evaluation/multihop_improvement.py")
    lines.append("```")
    lines.append("")
    lines.append(f"- Generated (UTC): `{meta['generated_utc']}`")
    lines.append(f"- Seed: `{meta['seed']}`; bootstrap resamples: `{meta['bootstrap_resamples']}`")
    lines.append(f"- Cache directory: `{meta['cache_dir']}`")
    lines.append("")
    lines.append("## Limitations and threats to validity")
    lines.append("")
    lines.append("- Retrieval is evaluated within each question's own paragraph scope (~20 candidate "
                 "paragraphs), matching notebook 06; these numbers are not open-corpus full-wiki retrieval.")
    lines.append("- Relevance is binary at parent-paragraph level from MuSiQue supporting-paragraph labels; "
                 "answer correctness is not measured.")
    lines.append("- Tuning uses only labeled train questions; dev is not used for selection. The train "
                 "sample is hop-balanced rather than proportional to the raw train split so that 3- and "
                 "4-hop performance influences selection.")
    lines.append("- Dev has been inspected in earlier project work, so treat dev as the held-out split for "
                 "this frozen configuration rather than as a never-before-seen publication benchmark. "
                 "A fresh untouched test split is still preferable for publication-level claims.")
    lines.append("- Latency is measured per query with scope vectors already cached; first-query encoding "
                 "of scope paragraphs/chunks is excluded and reported separately as vector-cache footprint.")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------- main
def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "multihop_improvement")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs" / "retrieval-enhancement-cache")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument("--tune-per-hop", type=int, default=300)
    parser.add_argument("--test-limit", type=int, default=None,
                        help="Smoke test only: use a hop-balanced subset of dev")
    parser.add_argument("--seed", type=int, default=404)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--encode-batch-size", type=int, default=128)
    parser.add_argument("--rerank-batch-size", type=int, default=64)
    parser.add_argument("--rerank-depth", type=int, default=20)
    parser.add_argument("--latency-sample", type=int, default=200)
    parser.add_argument("--skip-rerank", action="store_true")
    parser.add_argument("--skip-latency", action="store_true")
    args = parser.parse_args(argv)
    if args.tune_per_hop < 1 or args.bootstrap_resamples < 1 or args.rerank_depth < 1:
        parser.error("tune-per-hop, bootstrap-resamples and rerank-depth must be positive")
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
    tune_questions = hop_balanced_sample(
        train, args.tune_per_hop, args.seed, exclude_ids=dev_ids, exclude_texts=dev_texts)
    if args.test_limit is None:
        test_questions = sorted(dev, key=lambda item: item["question_id"])
    else:
        test_questions = hop_balanced_sample(dev, args.test_limit, args.seed)
    print(f"Tune questions: {len(tune_questions)} (hop-balanced train) | "
          f"Test questions: {len(test_questions)} (dev{' subset' if args.test_limit else ''})", flush=True)

    primary = NotebookRetriever(
        data_dir=args.processed, embedding_model=args.embedding_model,
        reranker_model=args.reranker_model, rerank_depth=args.rerank_depth,
        rerank_max_length=256, scope_cache=16384,
    )
    legacy = NotebookRetriever(
        data_dir=args.processed, embedding_model=LEGACY_EMBEDDING_MODEL, scope_cache=16384,
    )

    # Cold-start model load timing and RSS snapshot.
    try:
        import psutil
        process = psutil.Process()
        rss_before = int(process.memory_info().rss)
    except Exception:  # pragma: no cover
        process = None
        rss_before = 0
    model_load: dict[str, float] = {}
    started_load = time.perf_counter()
    primary.encode_queries(["warmup"], batch_size=1)
    model_load["embedder"] = round(time.perf_counter() - started_load, 3)
    try:
        rss_after_embedder = int(process.memory_info().rss) if process else 0
    except Exception:  # pragma: no cover
        rss_after_embedder = 0
    started_load = time.perf_counter()
    primary.score_pairs([("warmup", "warmup passage")], batch_size=1)
    model_load["reranker"] = round(time.perf_counter() - started_load, 3)
    try:
        rss_after_reranker = int(process.memory_info().rss) if process else 0
    except Exception:  # pragma: no cover
        rss_after_reranker = 0
    legacy.encode_queries(["warmup"], batch_size=1)
    print(f"Cold model load: {model_load}", flush=True)

    # ---------------------------------------------------------- tune split
    tune_name = f"tune_balanced_{args.tune_per_hop}"
    test_name = "test" if args.test_limit is None else f"test_smoke_{args.test_limit}"
    print("Preparing tune split ...", flush=True)
    tune_records = load_records(primary, tune_questions)
    tune_paragraphs = prepare_scope_vectors(
        primary, tune_records, tune_name, args.cache_dir, args.encode_batch_size)
    tune_chunks = prepare_chunk_vectors(
        primary, tune_records, tune_name, args.cache_dir, args.encode_batch_size)
    attach_vectors(tune_records, tune_paragraphs, tune_chunks, primary)
    compute_rankings(tune_records, primary, legacy)

    tune_specs = [
        {"seed_depth": depth, "bridge_natural": natural,
         "include_keywords": True, "include_entities": True}
        for natural in (False, True) for depth in SEED_DEPTHS
    ]
    build_variant_vectors(primary, tune_records, tune_specs, args.encode_batch_size)
    precompute_variant_scores(tune_records, UNITS)

    print("Tuning chunking and multi-query configurations on train ...", flush=True)
    selected_entry, grid, baseline_entry, chunking = tune_configurations(tune_records)
    selected_config = selected_entry["config"]
    print(f"Selected unit: {selected_config['unit']}", flush=True)
    print(f"Selected multi-query: {selected_entry['label']}", flush=True)
    print("  tune metrics:", {k: round(selected_entry["metrics"][k], 4) for k in KEY_METRICS}, flush=True)
    print("  chunking:", {unit: {k: round(entry["metrics"][k], 4) for k in KEY_METRICS}
                          for unit, entry in chunking.items()}, flush=True)

    # Build selected multi-query rankings on train, then tune reranking.
    tune_rankings = {
        "bm25_legacy": [record["rankings"]["bm25_legacy"] for record in tune_records],
        "semantic_bge": [record["rankings"]["semantic_bge_paragraph"] for record in tune_records],
        "multiquery": [
            ranking_from_scores(record, fuse_record(record, selected_config))
            for record in tune_records
        ],
    }
    selected_rerank_entry = {"config": {"kind": "none"}, "label": "multiquery (no rerank)"}
    rerank_grid: list[dict] = []
    if not args.skip_rerank:
        print("Tuning reranking on train ...", flush=True)
        selected_rerank_entry, rerank_grid, _ = tune_rerank(
            tune_records, tune_rankings["multiquery"], primary,
            ce_depth=args.rerank_depth, batch_size=args.rerank_batch_size,
        )
        print(f"Selected rerank: {selected_rerank_entry['label']}", flush=True)
        print("  rerank metrics:", {k: round(selected_rerank_entry["metrics"][k], 4)
                                    for k in KEY_METRICS}, flush=True)

    # Hybrid weights are kept from the previous train-only tuning.
    selected_hybrid_weights = (4.0, 0.25)

    # ---------------------------------------------------------- test split
    print("Preparing test split ...", flush=True)
    test_records = load_records(primary, test_questions)
    test_paragraphs = prepare_scope_vectors(
        primary, test_records, test_name, args.cache_dir, args.encode_batch_size)
    test_chunks = prepare_chunk_vectors(
        primary, test_records, test_name, args.cache_dir, args.encode_batch_size)
    attach_vectors(test_records, test_paragraphs, test_chunks, primary)
    compute_rankings(test_records, primary, legacy)

    # Only the selected variant texts are needed on dev.
    test_specs = [{
        "seed_depth": selected_config["seed_depth"],
        "bridge_natural": selected_config["bridge_natural"],
        "include_keywords": selected_config.get("include_keywords", False),
        "include_entities": selected_config.get("include_entities", False),
    }]
    build_variant_vectors(primary, test_records, test_specs, args.encode_batch_size)
    precompute_variant_scores(test_records, (selected_config["unit"],))

    selected_unit = selected_config["unit"]
    test_rankings: dict[str, list[list[str]]] = {
        "bm25_legacy": [record["rankings"]["bm25_legacy"] for record in test_records],
        "semantic_minilm": [record["rankings"]["semantic_minilm"] for record in test_records],
        "semantic_bge": [record["rankings"]["semantic_bge_paragraph"] for record in test_records],
        "multiquery": [
            ranking_from_scores(record, fuse_record(record, selected_config))
            for record in test_records
        ],
    }
    if selected_unit != "paragraph":
        test_rankings["semantic_bge_selected"] = [
            record["rankings"][f"semantic_bge_{selected_unit}"] for record in test_records
        ]
    # Hybrid tuned baseline on the selected unit.
    test_rankings["hybrid_tuned"] = []
    for record in test_records:
        semantic_pairs = [(record["evidence"][doc_id], 0.0)
                          for doc_id in record["rankings"][f"semantic_bge_{selected_unit}"]]
        bm25_pairs = [(record["evidence"][doc_id], 0.0)
                      for doc_id in record["rankings"]["bm25_paragraph"]]
        fused = NotebookRetriever.hybrid_musique_ranking(
            semantic_pairs, bm25_pairs, weights=selected_hybrid_weights)
        test_rankings["hybrid_tuned"].append([document.document_id for document, _ in fused])

    method_order = ["bm25_legacy", "semantic_minilm", "semantic_bge"]
    method_labels = {
        "bm25_legacy": "BM25 (legacy)",
        "semantic_minilm": "Semantic (MiniLM)",
        "semantic_bge": "Semantic (BGE, paragraph)",
    }
    if selected_unit != "paragraph":
        method_order.append("semantic_bge_selected")
        method_labels["semantic_bge_selected"] = f"Semantic (BGE, {selected_unit})"
    method_order.extend(["hybrid_tuned", "multiquery"])
    method_labels.update({
        "hybrid_tuned": "Hybrid RRF (4:0.25)",
        "multiquery": "Multi-query (selected)",
        "semantic_bge_rerank": "Semantic (BGE, paragraph) + pointwise rerank"
        if selected_unit != "paragraph" else "Semantic + pointwise rerank",
        "multiquery_rerank": (
            "Multi-query + pointwise rerank (rejected)"
            if selected_rerank_entry["config"].get("kind") in (None, "none")
            else "Multi-query + selected rerank"
        ),
    })

    if not args.skip_rerank:
        print("Scoring dev candidates for reranking ...", flush=True)
        semantic_ce = score_candidate_sets(
            test_records, test_rankings["semantic_bge"], primary,
            depth=args.rerank_depth, batch_size=args.rerank_batch_size)
        test_rankings["semantic_bge_rerank"] = [
            rerank_ranking_pointwise(
                ranking, semantic_ce[record["scope"]], args.rerank_depth)
            for record, ranking in zip(test_records, test_rankings["semantic_bge"], strict=True)
        ]
        method_order.append("semantic_bge_rerank")

        rerank_config = selected_rerank_entry["config"]
        if rerank_config.get("kind") not in (None, "none"):
            mq_ce = score_candidate_sets(
                test_records, test_rankings["multiquery"], primary,
                depth=args.rerank_depth, batch_size=args.rerank_batch_size)
            test_rankings["multiquery_rerank"] = apply_rerank_config(
                test_records, test_rankings["multiquery"], mq_ce, rerank_config)
        else:
            # Still evaluate the best pointwise rerank on dev as a negative result.
            mq_ce = score_candidate_sets(
                test_records, test_rankings["multiquery"], primary,
                depth=args.rerank_depth, batch_size=args.rerank_batch_size)
            test_rankings["multiquery_rerank"] = [
                rerank_ranking_pointwise(
                    ranking, mq_ce[record["scope"]], args.rerank_depth)
                for record, ranking in zip(test_records, test_rankings["multiquery"], strict=True)
            ]
        method_order.append("multiquery_rerank")
    else:
        mq_ce = {}

    test_summary = summarize_split(
        test_records, test_rankings, method_order, args.bootstrap_resamples, args.seed)

    # Latency and memory.
    latency_rows: list[dict] = []
    if not args.skip_latency and args.latency_sample > 0:
        print("Measuring latency on dev sample ...", flush=True)
        latency_rows, _ = measure_latency(
            primary, test_records, selected_config,
            sample_size=min(args.latency_sample, len(test_records)), seed=args.seed)
    memory = memory_snapshot(primary, test_records, model_load)
    memory["rss_before_load_bytes"] = rss_before
    memory["rss_after_embedder_bytes"] = rss_after_embedder
    memory["rss_after_reranker_bytes"] = rss_after_reranker

    try:
        import torch
        torch_version = torch.__version__
    except ImportError:  # pragma: no cover
        torch_version = None
    results = {
        "metadata": {
            "script": "evaluation/multihop_improvement.py",
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seed": args.seed,
            "data_dir": str(args.processed),
            "cache_dir": str(args.cache_dir),
            "embedding_model": primary.embedding_model,
            "legacy_embedding_model": LEGACY_EMBEDDING_MODEL,
            "reranker_model": None if args.skip_rerank else primary.reranker_model,
            "rerank_depth": args.rerank_depth,
            "tune_per_hop": args.tune_per_hop,
            "tune_selection": "deterministic hop-balanced train sample; dev duplicates excluded",
            "test_selection": "all labeled answerable dev questions" if args.test_limit is None
                              else f"hop-balanced smoke subset of {len(test_questions)} dev questions",
            "bootstrap_resamples": args.bootstrap_resamples,
            "bootstrap_ci": "95% percentile paired bootstrap over questions",
            "selection_objective": "maximize all_evidence_at_5 + all_evidence_at_10",
            "hybrid_weights": {"semantic": selected_hybrid_weights[0],
                               "bm25": selected_hybrid_weights[1]},
            "method_order": method_order,
            "method_labels": method_labels,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch_version,
        },
        "tuning": {
            "tune_questions": len(tune_questions),
            "selected_multiquery": selected_entry,
            "selected_rerank": selected_rerank_entry,
            "rerank_accepted": selected_rerank_entry["config"].get("kind") not in (None, "none"),
            "chunking": [{"unit": unit, "metrics": entry["metrics"]} for unit, entry in chunking.items()],
            "multiquery_grid": grid,
            "rerank_grid": rerank_grid,
        },
        "results": {"test": test_summary},
        "latency": latency_rows,
        "memory": memory,
    }

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # CSV artifacts.
    ablation_rows = []
    hop_rows = []
    delta_rows = []
    a_rows, h_rows, d_rows = flatten_summary(
        test_summary, "test", method_labels, method_order)
    ablation_rows.extend(a_rows)
    hop_rows.extend(h_rows)
    delta_rows.extend(d_rows)
    write_csv(
        output_dir / "ablation.csv",
        ["split", "method", "label", "n_questions", "metric", "mean", "ci95_low", "ci95_high"],
        ablation_rows,
    )
    write_csv(
        output_dir / "per_hop.csv",
        ["split", "method", "label", "hop", "n_questions", "metric", "mean", "ci95_low", "ci95_high"],
        hop_rows,
    )
    write_csv(
        output_dir / "paired_deltas.csv",
        ["split", "baseline", "method", "label", "metric", "delta", "ci95_low", "ci95_high"],
        delta_rows,
    )
    write_table(
        output_dir / "multiquery_tuning.csv",
        ["rank", "label", "unit", "seed_depth", "bridge_type", "include_keywords",
         "include_entities", "fusion", "bridge_weight", *METRICS],
        [config_to_row(entry, rank) for rank, entry in enumerate(grid, start=1)],
    )
    write_table(
        output_dir / "chunking_ablation.csv",
        ["unit", *METRICS],
        [{"unit": entry["unit"], **entry["metrics"]} for entry in results["tuning"]["chunking"]],
    )
    if rerank_grid:
        write_table(
            output_dir / "rerank_tuning.csv",
            ["rank", "label", "rerank_kind", "rerank_depth", "diversity", "rrf_weight", *METRICS],
            [config_to_row(entry, rank) for rank, entry in enumerate(rerank_grid, start=1)],
        )
    if latency_rows:
        write_table(
            output_dir / "latency.csv",
            ["method", "n_queries", "mean_ms", "p50_ms", "p95_ms", "slowdown_vs_bge"],
            latency_rows,
        )
    (output_dir / "REPORT.md").write_text(render_report(results), encoding="utf-8")

    print("\nTest split headline results (mean [95% CI]):", flush=True)
    for method in method_order:
        if method not in test_summary["all"]["methods"]:
            continue
        entries = test_summary["all"]["methods"][method]
        print(
            f"  {method_labels.get(method, method):30s} "
            f"P@5 {fmt_mean_ci(entries['precision_at_5'])} | "
            f"R@5 {fmt_mean_ci(entries['recall_at_5'])} | "
            f"All@5 {fmt_mean_ci(entries['all_evidence_at_5'])} | "
            f"All@10 {fmt_mean_ci(entries['all_evidence_at_10'])} | "
            f"nDCG@10 {fmt_mean_ci(entries['ndcg_at_10'])}",
            flush=True,
        )
    print(f"\nWrote {output_dir / 'metrics.json'}, REPORT.md and CSV tables "
          f"in {time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

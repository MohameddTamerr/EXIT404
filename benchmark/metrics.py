"""Metrics. App-level metrics are computed here (correctness, latency, tokens, cost).
Quality scores (relevance / faithfulness / groundedness) come from Menna's evaluator,
so we don't duplicate her work — we only aggregate it.
"""
from __future__ import annotations

import re
import statistics
from typing import Optional

ABSTAIN_MARKERS = ("don't have", "do not have", "not enough", "no information", "cannot", "can't", "not sure")


def keyword_recall(answer: str, expected: list[str]) -> Optional[float]:
    if not expected:
        return None
    a = answer.lower()
    hits = sum(1 for k in expected if re.search(rf"\b{re.escape(k.lower())}", a))
    return round(hits / len(expected), 3)


def is_correct(answer: str, expected: list[str], category: str) -> bool:
    if category == "out_of_scope":
        return any(m in answer.lower() for m in ABSTAIN_MARKERS)
    r = keyword_recall(answer, expected)
    return r is not None and r >= 0.67


def retrieval_hit(documents: list[dict], expected_puzzle: Optional[str]) -> Optional[bool]:
    if expected_puzzle is None:
        return None
    return any(d.get("puzzle_id") == expected_puzzle for d in documents)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[f] + (s[c] - s[f]) * (k - f), 2)


def _mean(values) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return round(statistics.mean(vals), 3) if vals else None


def summarize(rows: list[dict], price_in_per_1m: float = 0.0, price_out_per_1m: float = 0.0) -> list[dict]:
    """One summary row per system."""
    out = []
    for system in dict.fromkeys(r["system"] for r in rows):
        rs = [r for r in rows if r["system"] == system]
        lat = [r["latency_ms"] for r in rs]
        tin = sum(r["tokens_in"] for r in rs)
        tout = sum(r["tokens_out"] for r in rs)
        out.append({
            "system": system,
            "n": len(rs),
            "accuracy": _mean([1.0 if r["correct"] else 0.0 for r in rs]),
            "keyword_recall": _mean(r["keyword_recall"] for r in rs),
            "retrieval_hit_rate": _mean(None if r["retrieval_hit"] is None else float(r["retrieval_hit"]) for r in rs),
            "relevance": _mean(r["relevance_score"] for r in rs),
            "faithfulness": _mean(r["faithfulness_score"] for r in rs),
            "groundedness": _mean(r["groundedness_score"] for r in rs),
            "latency_mean_ms": round(statistics.mean(lat), 2),
            "latency_p50_ms": percentile(lat, 50),
            "latency_p95_ms": percentile(lat, 95),
            "tokens_in_avg": round(tin / len(rs), 1),
            "tokens_out_avg": round(tout / len(rs), 1),
            "tokens_total_avg": round((tin + tout) / len(rs), 1),
            "avg_retries": _mean(r["retries"] for r in rs),
            "avg_llm_calls": _mean(r["llm_calls"] for r in rs),
            "est_cost_usd_per_query": round(((tin * price_in_per_1m) + (tout * price_out_per_1m)) / 1e6 / len(rs), 6),
        })
    return out

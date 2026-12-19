"""Automated benchmark pipeline.

Usage:
    python -m benchmark.run_benchmark                       # all systems, 1 run, mock components
    python -m benchmark.run_benchmark --runs 3              # repeat to get stable latency numbers
    python -m benchmark.run_benchmark --systems rag agentic_rag
    python -m benchmark.run_benchmark --price-in 0.05 --price-out 0.08   # $ per 1M tokens for cost estimate

Outputs (in results/):
    benchmark_runs.csv       one row per (system, question, run)
    benchmark_summary.csv    one row per system
    benchmark_summary.json   same + metadata (used by the dashboard)
    benchmark_traces.jsonl   agent execution traces (used by notebook 14 for per-node latency)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from app.adapters import Components, build_components

from .dataset import load_questions
from .metrics import is_correct, keyword_recall, retrieval_hit, summarize
from .pipelines import SYSTEMS

RESULTS_DIR = Path(os.getenv("EXIT404_RESULTS_DIR", "results"))


def run_benchmark(
    systems: list[str] | None = None, runs: int = 1, dataset: Optional[str] = None,
    components: Optional[Components] = None, out_dir: Path = RESULTS_DIR,
    price_in: float = 0.0, price_out: float = 0.0,
    progress: Optional[Callable[[int, int], None]] = None,
) -> dict:
    systems = systems or list(SYSTEMS)
    c = components or build_components()
    questions = load_questions(dataset)
    rows, traces = [], []
    total, done = len(systems) * len(questions) * runs, 0

    for run in range(1, runs + 1):
        for q in questions:
            for system in systems:
                res = SYSTEMS[system](c, q["question"], q["room_id"])
                # quality scores from the evaluator (Menna). Same evaluator for all systems = fair.
                ev = c.evaluator.evaluate(q["question"], res["documents"], res["answer"]) if res["documents"] else {}
                rows.append({
                    "run": run, "system": system, "question_id": q["id"], "category": q["category"],
                    "question": q["question"], "answer": res["answer"][:500],
                    "correct": is_correct(res["answer"], q["expected_keywords"], q["category"]),
                    "keyword_recall": keyword_recall(res["answer"], q["expected_keywords"]),
                    "retrieval_hit": None if system == "llm" else retrieval_hit(res["documents"], q.get("expected_puzzle")),
                    "relevance_score": ev.get("relevance_score"),
                    "faithfulness_score": ev.get("faithfulness_score"),
                    "groundedness_score": ev.get("groundedness_score"),
                    "latency_ms": res["latency_ms"], "tokens_in": res["tokens_in"], "tokens_out": res["tokens_out"],
                    "retries": res["retries"], "llm_calls": res["llm_calls"], "num_documents": len(res["documents"]),
                })
                if res["trace"]:
                    traces.append({"run": run, "system": system, "question_id": q["id"], "trace": res["trace"]})
                done += 1
                if progress:
                    progress(done, total)

    summary = summarize(rows, price_in, price_out)
    meta = {"generated_at": datetime.now(timezone.utc).isoformat(), "runs": runs, "systems": systems,
            "num_questions": len(questions), "components": c.sources,
            "llm_model": getattr(c.llm, "name", "unknown"),
            "note": "MOCK components — numbers are for pipeline testing only"
            if "mock" in c.sources.values() else "real components"}

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "benchmark_runs.csv", rows)
    _write_csv(out_dir / "benchmark_summary.csv", summary)
    (out_dir / "benchmark_summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2))
    with open(out_dir / "benchmark_traces.jsonl", "w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t) + "\n")
    return {"meta": meta, "summary": summary, "rows": rows}


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="EXIT404 benchmark: LLM vs RAG vs Agentic RAG")
    p.add_argument("--systems", nargs="+", choices=list(SYSTEMS), default=list(SYSTEMS))
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--dataset", default=None, help="optional JSON file with questions")
    p.add_argument("--out", default=str(RESULTS_DIR))
    p.add_argument("--price-in", type=float, default=0.0, help="USD per 1M input tokens")
    p.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output tokens")
    a = p.parse_args(argv)

    t0 = time.time()
    res = run_benchmark(a.systems, a.runs, a.dataset, out_dir=Path(a.out), price_in=a.price_in, price_out=a.price_out,
                        progress=lambda d, t: print(f"\r  {d}/{t}", end="", file=sys.stderr))
    print(file=sys.stderr)
    print(f"Components: {res['meta']['components']}")
    print(f"Note: {res['meta']['note']}\n")
    cols = ["system", "accuracy", "keyword_recall", "retrieval_hit_rate", "faithfulness",
            "latency_p50_ms", "latency_p95_ms", "tokens_total_avg", "avg_retries"]
    print(" | ".join(f"{c:>18}" for c in cols))
    for s in res["summary"]:
        print(" | ".join(f"{str(s[c]):>18}" for c in cols))
    print(f"\nSaved to {a.out}/ in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

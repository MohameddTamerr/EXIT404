# Create paired comparisons and uncertainty intervals after the final runs finish.

import csv
from collections import Counter
import json
from math import comb
import random

from evaluation.accuracy_protocol import RESULTS, SEED
from evaluation.research_benchmark import write_json
from evaluation.research_metrics import answer_tokens, paragraph_number


LABELS = {
    "baseline": "Baseline", "cross5": "Cross-encoder L6", "cross12": "Cross-encoder L12",
    "cross_second": "Dense first hop + cross-encoder second hop",
    "multiquery_second": "Dense first hop + multi-query second hop",
    "dense3": "Dense k=3", "dense10": "Dense k=10", "dense15": "Dense k=15", "dense20": "Dense k=20",
    "hybrid": "BM25 + MiniLM", "e5": "E5-Small-v2", "fusion": "Three-retriever fusion + cross-encoder",
    "multiquery": "Multi-query fusion + cross-encoder", "titles": "Title-aware cross-encoder",
    "dense_rank": "Candidate scores with dense retrieval", "cross_rank": "Candidate scores with cross-encoder",
    "typed": "Candidate scores + type check", "nli": "Candidate scores + NLI", "beam": "Three-path search",
    "joint": "Joint final question", "windows": "Compressed sentence windows",
    "rewrite_rank": "Reader-only query rewrite", "retry": "Per-hop retry",
    "context2": "Small with two passages", "base_context": "Base with two passages",
    "distil": "DistilBERT extractive QA", "ensemble": "Extractive + FLAN agreement",
    "learned": "Trained answer ranker", "passage_ranker": "Trained passage ranker",
    "passage_ranker_distil": "Trained passage ranker + DistilBERT",
    "tuned": "Decoder pilot + candidate ranking",
}


def load_runs(group):
    return {path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((RESULTS / group).glob("*.json"))}


def paired_statistics(control, challenger, metric):
    changes = []
    for before, after in zip(control, challenger, strict=True):
        assert before["question_id"] == after["question_id"]
        changes.append(int(after["scores"][metric]) - int(before["scores"][metric]))
    gains, losses = changes.count(1), changes.count(-1)
    switched = gains + losses
    p_value = min(1, 2 * sum(comb(switched, i) for i in range(min(gains, losses) + 1)) / 2**switched)
    rng = random.Random(SEED)
    n = len(changes)
    samples = sorted(sum(rng.choices(changes, k=n)) / n for _ in range(10000))
    return {
        "gains": gains, "losses": losses, "difference": (gains - losses) / n,
        "bootstrap_95": [samples[250], samples[9749]], "mcnemar_exact_p": p_value
    }


def primary_observation(row):
    # The first measured failure can suggest propagation without proving it.
    if row["scores"]["final_em"]:
        return "final match"
    for i in range(2):
        if row["scores"][f"hop_{i+1}_em"]:
            continue
        label = f"hop {i+1}: "
        if i >= len(row["hops"]):
            return label + "not reached"
        hop = row["hops"][i]
        if not hop["answer"]:
            return label + "abstained"
        if row["support_rank"][i] is None:
            return label + "annotated passage absent"
        if any(paragraph_number(doc) == row["expected_paragraphs"][i] for doc in hop["sources"]):
            return label + "wrong answer from annotated source"
        chosen_ranks = [hop["retrieved"].index(doc) + 1 for doc in hop["sources"] if doc in hop["retrieved"]]
        if chosen_ranks and min(chosen_ranks) < row["support_rank"][i]:
            return label + "annotated passage ranked below chosen source"
        return label + "different source selected"
    return "final answer mismatch after both hop matches"


def compare_groups(groups):
    with (RESULTS / "paired_predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "group", "method", "question_id", "question", "label", "baseline", "prediction",
            "final_change", "baseline_chain", "chain", "complete_evidence", "primary_observation",
            "seconds", "support_rank_1", "support_rank_2", "hop_1_answer", "hop_2_answer",
            "hop_1_candidate_match", "hop_2_candidate_match"
        ])
        for group, methods in groups.items():
            baseline = methods["baseline"]["predictions"]
            for name, run in methods.items():
                for before, after in zip(baseline, run["predictions"], strict=True):
                    assert before["question_id"] == after["question_id"]
                    a, b = before["scores"], after["scores"]
                    direction = ("same" if a["final_em"] == b["final_em"]
                                 else "gain" if b["final_em"] else "loss")
                    answers = [None, None]
                    matches = [None, None]
                    for i, hop in enumerate(after["hops"]):
                        answers[i] = hop["answer"]
                        expected = answer_tokens(after["expected_hops"][i])
                        matches[i] = any(answer_tokens(item["answer"]) == expected for item in hop["candidates"])
                    writer.writerow([
                        group, name, after["question_id"], after["question"], after["expected_answer"],
                        before["answer"], after["answer"], direction, a["correct_chain"],
                        b["correct_chain"], b["complete_evidence"], primary_observation(after),
                        after["seconds"], *after["support_rank"], *answers, *matches
                    ])


def ratio(count, total):
    return f"{count}/{total} ({count / total:.1%})" if total else "0/0"


def evidence_checks(runs):
    results = {}
    for name, run in runs.items():
        predictions = run["predictions"]
        both_cited = sum(
            len(row["hops"]) == 2 and all(
                any(paragraph_number(doc) == expected for doc in hop["sources"])
                for hop, expected in zip(row["hops"], row["expected_paragraphs"], strict=True)
            ) for row in predictions
        )
        results[name] = {
            "both_annotated_passages_cited": both_cited,
            "final_misses_with_complete_retrieved_evidence": sum(
                row["scores"]["complete_evidence"] and not row["scores"]["final_em"] for row in predictions
            ),
        }
    return results


def metric_table(groups, chosen):
    dev = groups["dev"]
    holdout = groups["holdout"]
    ordered = list(dict.fromkeys(["baseline", "cross5", chosen, *dev]))
    overview = [
        "| Method | Dev final EM | Final holdout EM | Both hops | Complete evidence | Median seconds | Status |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    details = [
        "| Development method | Hop 1 EM | Hop 2 EM | Hop 1 recall | Hop 2 recall | Completion | Answered-only EM | Token F1 | NDCG | MRR | Raw mean s | Raw median s | Peak MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ordered:
        run = dev[name]["summary"]
        counts = run["counts"]
        n = run["total"]
        label = f"[{LABELS.get(name, name)}](dev/{name}.json)"
        test = holdout[name]["summary"] if name in holdout else None
        sample = test or run
        source = "holdout" if test else "dev"
        test_em = (f"[{ratio(test['counts']['final_em'], test['total'])}](holdout/{name}.json)"
                   if test else "Not tested")
        seconds = sample.get("median_seconds_with_reused_cost", sample["median_seconds"])
        time = f"{'~' if not test and run.get('candidate_cache_hits') else ''}{seconds:.3f} ({source})"
        status = "Default" if name == "baseline" else "Frozen candidate" if name == chosen else "Experimental"
        metrics = [ratio(sample["counts"][key], sample["total"])
                   for key in ("correct_chain", "complete_evidence")]
        overview.append("| " + " | ".join([label, ratio(counts["final_em"], n), test_em,
                                            *metrics, time, status]) + " |")
        metrics = [ratio(counts[key], n) for key in ("hop_1_em", "hop_2_em", "hop_1_evidence",
                                                     "hop_2_evidence", "completion")]
        metrics += [ratio(run["answered_correct"], counts["completion"]), f'{run["token_f1"]:.1%}',
                    f'{run["support_ndcg"]:.3f}', f'{run["support_mrr"]:.3f}',
                    f'{run["mean_seconds"]:.3f}', f'{run["median_seconds"]:.3f}',
                    str(run["sampled_peak_rss_mib"])]
        details.append("| " + " | ".join([label, *metrics]) + " |")
    return (
        "The chain and evidence columns use the sample listed beside the time. The tilde marks dev latency "
        "as an estimate that adds back recorded shared generation work. The holdout compares the frozen "
        "candidate and controls.\n\n" + "\n".join(overview) + "\n\n### Development detail\n\n"
        + "\n".join(details) + "\n"
    )


def plot_tradeoffs(runs, winner):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8.3, 4.6), layout="constrained")
    for name, run in runs.items():
        s = run["summary"]
        x = s.get("median_seconds_with_reused_cost", s["median_seconds"])
        y = 100 * s["counts"]["final_em"] / s["total"]
        chosen = name in {winner, "baseline", "cross5"}
        color = "#087b68" if name == winner else "#24405c" if chosen else "#a7b3be"
        axis.scatter(x, y, color=color, s=78 if chosen else 42, zorder=4 if chosen else 3)
        if chosen:
            offset = (4, -28) if name == "cross5" and name != winner else (8, 7)
            axis.annotate(LABELS.get(name, name.replace("_", " ")), (x, y), xytext=offset,
                          textcoords="offset points", color=color, zorder=5)
    axis.set(title="Development accuracy and latency",
             xlabel="Median seconds per question (reused generation cost included)",
             ylabel="Final exact match (%)")
    axis.set_axisbelow(True)
    axis.grid(alpha=0.23)
    axis.margins(x=0.17, y=0.23)
    figure.savefig(RESULTS / "dev_tradeoffs.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    groups = {group: load_runs(group) for group in ("dev", "holdout")}
    selection = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
    holdout = groups["holdout"]
    baseline = holdout["baseline"]["predictions"]
    statistics = {
        name: {metric: paired_statistics(baseline, result["predictions"], metric)
               for metric in ("final_em", "correct_chain")}
        for name, result in holdout.items() if name != "baseline"
    }
    for name, result in holdout.items():
        if name not in {"baseline", "cross5"}:
            statistics[f"{name}_vs_cross5"] = {
                metric: paired_statistics(holdout["cross5"]["predictions"], result["predictions"], metric)
                for metric in ("final_em", "correct_chain")
            }
    write_json(RESULTS / "uncertainty.json", statistics)
    long_rows = {
        f"{group}/{name}": [
            {"question_id": row["question_id"], "wall_seconds": row["seconds"],
             "process_cpu_seconds": row.get("process_cpu_seconds")}
            for row in run["predictions"] if row["seconds"] > 60
        ]
        for group, runs in groups.items() for name, run in runs.items()
    }
    write_json(RESULTS / "timing_flags.json", {key: rows for key, rows in long_rows.items() if rows})
    compare_groups(groups)
    failures = {
        f"{group}/{name}": dict(Counter(primary_observation(row) for row in run["predictions"]
                                         if not row["scores"]["final_em"]))
        for group, methods in groups.items() for name, run in methods.items()
    }
    write_json(RESULTS / "failure_counts.json", failures)
    write_json(RESULTS / "evidence_checks.json", {group: evidence_checks(runs) for group, runs in groups.items()})
    plot_tradeoffs(groups["dev"], selection["selected"])
    smoke = load_runs("smoke")["smol"]["summary"]
    smoke_note = (
        "\n### Two-question smoke test\n\n"
        f"[SmolLM2-135M](smoke/smol.json) completed {smoke['counts']['completion']}/{smoke['total']} questions, "
        f"with {smoke['counts']['final_em']}/{smoke['total']} final matches and "
        f"{smoke['mean_seconds']:.3f} mean seconds per question. It did not enter selection.\n"
    )
    (RESULTS / "method_comparison.md").write_text(
        "# Method comparison\n\n" + metric_table(groups, selection["selected"]) + smoke_note,
        encoding="utf-8"
    )
    print(json.dumps(statistics, indent=2))

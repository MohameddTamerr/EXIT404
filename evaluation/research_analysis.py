# Compare each saved run with the baseline on the same question IDs.

import csv
import json
from pathlib import Path


RESULTS = Path(__file__).resolve().parent / "research_results"


def load_runs(group):
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((RESULTS / group).glob("*.json"))
    }


def write_comparison(groups):
    fields = [
        "group", "method", "question_id", "question", "expected_answer", "baseline_answer",
        "answer", "change", "baseline_chain_correct", "chain_correct", "complete_evidence",
        "status", "seconds"
    ]
    with (RESULTS / "per_question_comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        for group, runs in groups.items():
            baseline = runs["baseline"]["predictions"]
            for method, run in runs.items():
                for first, second in zip(baseline, run["predictions"], strict=True):
                    assert first["question_id"] == second["question_id"]
                    a = first["scores"]
                    b = second["scores"]
                    change = "same" if a["final_em"] == b["final_em"] else ("gain" if b["final_em"] else "loss")
                    writer.writerow([
                        group, method, second["question_id"], second["question"], second["expected_answer"],
                        first["answer"], second["answer"], change, a["correct_chain"], b["correct_chain"],
                        b["complete_evidence"], second["status"], second["seconds"]
                    ])


def plot_development(runs, selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"baseline": "Baseline", "cross5": "Cross-encoder (5 passages)", "e5": "E5-Small-v2"}
    figure, axis = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for name, run in runs.items():
        summary = run["summary"]
        x = summary["mean_seconds"]
        y = 100 * summary["counts"]["final_em"] / summary["total"]
        highlight = name in (selected, "baseline", "e5")
        color = "#087b68" if name == selected else "#243b55" if highlight else "#a5b1bd"
        axis.scatter(x, y, color=color, s=70 if highlight else 40, zorder=4 if highlight else 3)
        if highlight:
            label = labels.get(name, name.replace("_", " "))
            offset = (8, -13) if name == "e5" else (8, 7)
            axis.annotate(label, (x, y), xytext=offset, textcoords="offset points", color=color)

    axis.set(title="Development accuracy and latency", xlabel="Mean seconds per question (CPU)",
             ylabel="Final exact match (%)")
    axis.set_axisbelow(True)
    axis.grid(alpha=0.23)
    axis.margins(x=0.18, y=0.24)
    figure.savefig(RESULTS / "dev_accuracy_latency.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    groups = {name: load_runs(name) for name in ("dev", "holdout")}
    selection = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
    write_comparison(groups)
    plot_development(groups["dev"], selection["selected"])
    print("Saved per-question comparisons and the development plot.")

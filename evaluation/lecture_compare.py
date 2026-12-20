# Compare final predictions question by question after both methods finish.

from evaluation.accuracy_analysis import paired_statistics
from evaluation.accuracy_protocol import components
from evaluation.lecture_benchmark import RESULTS, read_json
from evaluation.lecture_metrics import first_error, save_csv
from evaluation.research_benchmark import write_json


def one_question_per_component_group(predictions):
    # Questions in the same group share a source question directly or through another pair.
    groups = []
    for i, row in enumerate(predictions):
        parts = components(row["question_id"])
        indices = [i]
        for shared, previous in groups.copy():
            if parts & shared:
                parts.update(shared)
                indices.extend(previous)
                groups.remove((shared, previous))
        groups.append((parts, indices))
    return sorted(min(indices) for _, indices in groups)


def main():
    selected = read_json(RESULTS / "selection.json")["selected"]
    folder = RESULTS / "final"
    baseline = read_json(folder / "baseline.json")["predictions"]
    experiment = read_json(folder / f"{selected}.json")["predictions"]
    rows = []
    for before, after in zip(baseline, experiment, strict=True):
        assert before["question_id"] == after["question_id"]
        a, b = before["scores"], after["scores"]
        change = "same correctness"
        if a["final_em"] != b["final_em"]:
            change = "gain" if b["final_em"] else "loss"
        rows.append({"question_id": after["question_id"], "question": after["question"],
                     "reference": after["expected_answer"], "baseline": before["answer"],
                     "experiment": after["answer"], "final_change": change,
                     "baseline_chain": a["correct_chain"], "experiment_chain": b["correct_chain"],
                     "both_passages_retrieved": b["complete_evidence"],
                     "baseline_error": first_error(before), "experiment_error": first_error(after)})
    save_csv(folder / "changes.csv", rows)
    comparisons = {metric: paired_statistics(baseline, experiment, metric)
                   for metric in ("final_em", "correct_chain")}
    kept = one_question_per_component_group(experiment)
    sensitivity = paired_statistics([baseline[i] for i in kept], [experiment[i] for i in kept], "final_em")
    write_json(folder / "comparison.json", {"experiment": selected, **comparisons,
               "one_per_component_group": {"questions": len(kept), **sensitivity}})
    print(comparisons)


if __name__ == "__main__":
    main()

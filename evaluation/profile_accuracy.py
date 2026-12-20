# Measure retrieval and reranking separately on eight development questions.

from statistics import mean
from time import perf_counter
from unittest.mock import patch

import torch

from evaluation import accuracy_methods
from evaluation.accuracy_benchmark import METHODS, solve, stamp
from evaluation.accuracy_protocol import RESULTS, SEED, load_group
from evaluation.research_benchmark import write_json


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    development = load_group("dev")
    cross_order = accuracy_methods.cross_order
    ranking_seconds = []

    def time_ranking(*args, **kwargs):
        start = perf_counter()
        docs = cross_order(*args, **kwargs)
        ranking_seconds.append(perf_counter() - start)
        return docs

    def run_question(item, method):
        questions = [step["question"] for step in item["decomposition"]]
        return solve(item["question"], questions, item["question_id"], METHODS[method])

    report = {"sample": "first eight development questions", "methods": {}, **stamp()}
    for method in ("baseline", "cross5", "multiquery"):
        run_question(development[8], method)
        rows = []
        with patch.object(accuracy_methods, "cross_order", time_ranking):
            for item in development[:8]:
                ranking_seconds.clear()
                row = run_question(item, method)
                stages = row["profile"]
                ranking = round(sum(ranking_seconds), 4)
                rows.append({"question_id": row["question_id"], "wall": row["seconds"],
                             "retrieval_without_reranking": max(0.0, round(stages["retrieval"] - ranking, 4)),
                             "reranking": ranking, "generation": stages["generation"],
                             "verification": stages["verification"]})
        averages = {key: round(mean(row[key] for row in rows), 3) for key in rows[0] if key != "question_id"}
        report["methods"][method] = {"mean_seconds": averages, "rows": rows}
        print(method, averages, flush=True)
    write_json(RESULTS / "component_profile.json", report)


if __name__ == "__main__":
    main()

# Reserve new questions and run the lecture experiments in the existing reasoning loop.

import argparse
from hashlib import sha256
import json
import random
import sqlite3
from pathlib import Path
from time import perf_counter

import torch

from backend.reasoning.answer_generator import generate_answer
from backend.reasoning.multi_hop import run_sequential_reasoning
from backend.retrieval.real_retriever import real_retrieve
from evaluation.accuracy_protocol import DB, components, passage_signatures
from evaluation.benchmark_multi_hop import QUESTIONS
from evaluation.lecture_metrics import evaluate_row, save_csv, summarize
from evaluation.research_benchmark import load_aliases, read_jsonl, write_json


RESULTS = Path(__file__).with_name("lecture_results")
SEED = 2461
EXPERIMENTS = ("subject_order", "subject_window", "target_prompt", "target_prompt_base")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reserve():
    path = RESULTS / "split.json"
    if path.exists():
        return read_json(path)
    seen = set()
    for directory in ("multi_hop_results", "research_results", "accuracy_results"):
        for file in (RESULTS.parent / directory).rglob("*.json"):
            if file.name.endswith("_training.json"):
                continue
            saved = read_json(file)
            if not isinstance(saved, dict):
                continue
            for row in saved.get("predictions", []):
                seen.add(row["question_id"])
            for ids in saved.get("groups", {}).values():
                seen.update(ids)
            seen.update(saved.get("training_scope_ids", []))
    prior_components = set().union(*(components(scope) for scope in seen))
    pool = sorted(row["question_id"] for row in read_jsonl(QUESTIONS)
                  if row["split"] == "dev" and len(row["decomposition"]) == 2
                  and row["question_id"] not in seen and not components(row["question_id"]) & prior_components)
    with sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True) as db:
        prior_text = set().union(*(passage_signatures(db, scope) for scope in seen))
        signatures = {scope: passage_signatures(db, scope) for scope in pool}
    pool = [scope for scope in pool if signatures[scope] and not signatures[scope] & prior_text]
    random.Random(SEED).shuffle(pool)
    dev = pool[:32]
    dev_components = set().union(*(components(scope) for scope in dev))
    dev_text = set().union(*(signatures[scope] for scope in dev))
    final = [scope for scope in pool[32:] if not components(scope) & dev_components
             and not signatures[scope] & dev_text][:64]
    if len(dev) != 32 or len(final) != 64:
        raise ValueError(f"Too few separate labeled questions: {len(dev)} development and {len(final)} final.")
    groups = {"dev": dev, "final": final}
    manifest = {"seed": SEED, "source": "Local MuSiQue-Ans official development export",
                "groups": groups, "previous_question_ids": sorted(seen),
                "overlap_checks": "No shared question IDs, component IDs, or exact normalized indexed text across groups or with archived and training questions."}
    write_json(path, manifest)
    return manifest


def questions_by_id(ids):
    wanted = set(ids)
    return {row["question_id"]: row for row in read_jsonl(QUESTIONS) if row["question_id"] in wanted}


def predict(question, steps, scope, reader):
    answers = []

    def read_hop(query, docs):
        result = reader(query, docs, answers[-1]["answer"] if answers else "")
        answers.append(result)
        return result

    state = {"dataset": "musique", "scope_id": scope, "k": 5}
    start = perf_counter()
    result = run_sequential_reasoning(question, steps, real_retrieve, read_hop, state)
    seconds = perf_counter() - start
    hops = []
    for hop, answer in zip(result["hops"], answers, strict=True):
        hops.append({"question": hop["question"], "answer": hop["answer"],
                     "retrieved": [doc["document_id"] for doc in hop["documents"]],
                     "sources": answer["supporting_documents"], "reader": answer.get("reader", "flan")})
    return {"question_id": scope, "question": question, "answer": result["answer"],
            "status": result["status"], "hops": hops, "seconds": round(seconds, 4),
            "final_sources": answers[-1]["supporting_documents"] if result["answer"] else []}


def baseline(query, docs, subject):
    return generate_answer(query, docs)


def experimental(method):
    from evaluation import lecture_readers

    selected = getattr(lecture_readers, method)

    def reader(query, docs, subject):
        return selected(query, docs, subject) if subject else baseline(query, docs, subject)

    return reader


def evaluate(group, name, predictions, questions):
    aliases = load_aliases(group, [row["question_id"] for row in predictions])
    with sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True) as db:
        rows = [evaluate_row(row, questions[row["question_id"]], aliases[row["question_id"]], db)
                for row in predictions]
    summary = summarize(rows)
    folder = RESULTS / group
    folder.mkdir(parents=True, exist_ok=True)
    save_csv(folder / f"{name}.csv", rows)
    write_json(folder / f"{name}.json", {"summary": summary, "predictions": predictions})
    print(group, name, summary, flush=True)


def historical():
    folder = RESULTS.parent / "accuracy_results" / "holdout"
    for name in ("baseline", "cross5", "multiquery"):
        rows = read_json(folder / f"{name}.json")["predictions"]
        questions = questions_by_id([row["question_id"] for row in rows])
        evaluate("historical", name, rows, questions)


def run(group, name, reader):
    path = RESULTS / group / f"{name}.json"
    if path.exists():
        print("Using saved", group, name, flush=True)
        return
    ids = reserve()["groups"][group]
    questions = questions_by_id(ids)
    if name == "target_prompt_base":
        from evaluation.accuracy_methods import BASE, load_reader

        load_reader(BASE)
    warm = questions[ids[0]]
    predict(warm["question"], ["What does the passage say?", "What is #1?"], ids[0], reader)
    predictions = []
    for scope in ids:
        item = questions[scope]
        steps = [step["question"] for step in item["decomposition"]]
        predictions.append(predict(item["question"], steps, scope, reader))
    evaluate(group, name, predictions, questions)


def source_hash():
    names = ("evaluation/lecture_benchmark.py", "evaluation/lecture_readers.py", "evaluation/lecture_metrics.py",
             "evaluation/lecture_results/split.json", "backend/reasoning/multi_hop.py",
             "backend/reasoning/answer_generator.py", "backend/retrieval/real_retriever.py")
    root = RESULTS.parents[1]
    return sha256(b"".join((root / name).read_bytes() for name in names)).hexdigest()


def freeze():
    path = RESULTS / "selection.json"
    if path.exists():
        return read_json(path)
    candidates = {}
    for name in EXPERIMENTS:
        summary = read_json(RESULTS / "dev" / f"{name}.json")["summary"]
        counts = summary["counts"]
        candidates[name] = [counts["final_em"], counts["correct_chain"],
                            summary["token_f1"], -summary["median_seconds"]]
    choice = max(candidates, key=candidates.get)
    selection = {"selected": choice, "development_scores": candidates,
                 "rule": "Among the experimental methods, rank by final EM, chain EM, token F1, then lower median time.",
                 "source_sha256": source_hash()}
    write_json(path, selection)
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("reserve", "historical", "dev", "freeze", "final"))
    parser.add_argument("methods", nargs="*", choices=("baseline", *EXPERIMENTS))
    args = parser.parse_args()
    if args.methods and args.group != "dev":
        parser.error("Method arguments are used only for development.")
    torch.set_num_threads(2)
    if args.group == "reserve":
        print({key: len(ids) for key, ids in reserve()["groups"].items()})
    elif args.group == "historical":
        historical()
    elif args.group == "freeze":
        print(freeze())
    elif args.group == "final":
        selection = read_json(RESULTS / "selection.json")
        if selection["source_sha256"] != source_hash():
            parser.error("The benchmark sources changed after selection.")
        chosen = selection["selected"]
        run("final", "baseline", baseline)
        run("final", chosen, experimental(chosen))
    else:
        for name in args.methods or ["baseline"]:
            run("dev", name, baseline if name == "baseline" else experimental(name))


if __name__ == "__main__":
    main()

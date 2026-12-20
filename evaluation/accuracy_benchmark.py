# Run accuracy experiments without changing the production backend.

import argparse
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
import json
from math import log2
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter, process_time

import psutil
import torch

from backend.reasoning import answer_generator
from backend.reasoning.self_correction import run_self_correction
from backend.retrieval.real_retriever import real_retrieve
from evaluation.accuracy_methods import (
    BASE, CONTEXT_PROMPT, CROSS12, DISTIL, NLI, PROMPT, SMALL, SMOL, TUNED, extract_distil, read_context,
    prepare_titles, read_passages, relevant_windows, rerank_answers, search_passages
)
from evaluation.accuracy_protocol import RESULTS, SEED, load_group, prepare_split
from evaluation.benchmark_multi_hop import QUESTIONS
from evaluation.multi_hop_methods import CROSS_ENCODER
from evaluation.research_benchmark import load_aliases, write_json
from evaluation.research_methods import natural_question, prepare_e5_scope
from evaluation.research_metrics import paragraph_number, score_row, summarize


METHODS = {
    "baseline": {},
    "cross5": {"retrieval": "cross"},
    "cross12": {"retrieval": "cross12"},
    "cross_second": {"second_retrieval": "cross"},
    "multiquery_second": {"second_retrieval": "multiquery"},
    "dense3": {"k": 3},
    "dense10": {"k": 10},
    "dense15": {"k": 15},
    "dense20": {"k": 20},
    "hybrid": {"retrieval": "hybrid"},
    "e5": {"retrieval": "e5"},
    "fusion": {"retrieval": "fused"},
    "titles": {"retrieval": "titles"},
    "passage_ranker": {"retrieval": "passage_ranker"},
    "passage_ranker_distil": {"retrieval": "passage_ranker", "reader": "distil"},
    "multiquery": {"retrieval": "multiquery"},
    "dense_rank": {"reader": "rank"},
    "cross_rank": {"retrieval": "cross", "reader": "rank"},
    "typed": {"retrieval": "cross", "reader": "typed"},
    "nli": {"retrieval": "cross", "reader": "nli"},
    "beam": {"retrieval": "cross", "reader": "rank", "beam": 3},
    "joint": {"retrieval": "cross", "reader": "rank", "joint": True},
    "retry": {"retrieval": "cross", "reader": "rank", "retry": True},
    "rewrite_rank": {"retrieval": "cross", "reader": "rank", "rewrite_answer": True},
    "windows": {"retrieval": "cross", "reader": "rank", "windows": True},
    "context2": {"retrieval": "cross", "reader": "context"},
    "distil": {"retrieval": "cross", "reader": "distil"},
    "ensemble": {"retrieval": "cross", "reader": "ensemble"},
    "base_rank": {"retrieval": "cross", "reader": "rank", "checkpoint": BASE},
    "base_context": {"retrieval": "cross", "reader": "context", "checkpoint": BASE},
    "smol": {"retrieval": "cross", "reader": "context", "checkpoint": SMOL},
    "fused_rank": {"retrieval": "fused", "reader": "rank"},
    "fused_context": {"retrieval": "fused", "reader": "context"},
    "fused_typed": {"retrieval": "fused", "reader": "typed"},
    "fused_beam": {"retrieval": "fused", "reader": "rank", "beam": 3},
    "learned": {"retrieval": "cross", "reader": "learned"},
    "tuned": {"retrieval": "cross", "reader": "rank", "checkpoint": TUNED},
    "oracle_rank": {"oracle": "rank"},
    "oracle_hop1": {"oracle": "intermediate"},
    "oracle_passage": {"oracle": "passage"},
}


def trace_hop(query, docs, item, candidates):
    return {
        "question": query,
        "answer": item["answer"] if item else "",
        "status": "answered" if item else "insufficient_evidence",
        "retrieved": [doc["document_id"] for doc in docs],
        "sources": [item["doc"]["document_id"]] if item and item.get("doc") else [],
        "confidence": item.get("score") if item else None,
        "candidates": [
            {"answer": cand["answer"], "document": cand["doc"]["document_id"],
             "score": cand["score"], "entailment": cand.get("entailment")}
            for cand in candidates
        ],
    }


def solve(question, subquestions, scope, settings, weights=None, oracle=None, cache=None):
    state = {"dataset": "musique", "scope_id": scope, "k": settings.get("k", 5)}
    mode = settings.get("retrieval", "dense")
    reader = settings.get("reader", "first")
    checkpoint = settings.get("checkpoint", SMALL)
    timings = dict.fromkeys(("retrieval", "generation", "verification"), 0.0)
    calls = 0
    cache_hits = 0
    reused_seconds = 0.0
    start = perf_counter()
    cpu_start = process_time()

    def timed(stage, fn, *args):
        begin = perf_counter()
        output = fn(*args)
        timings[stage] += perf_counter() - begin
        return output

    def search(query, hop, search_state=state, search_mode=None):
        nonlocal calls
        calls += 1
        if oracle is not None and settings["oracle"] == "passage":
            return oracle["passages"][hop]
        if search_mode is None:
            search_mode = mode if hop == 0 else settings.get("second_retrieval", mode)
        docs = timed("retrieval", search_passages, query, search_state, search_mode, question)
        if oracle is not None and settings["oracle"] == "rank":
            gold = oracle["support"][hop]
            docs.sort(key=lambda doc: paragraph_number(doc["document_id"]) != gold)
        if settings.get("windows"):
            docs = timed("retrieval", relevant_windows, query, docs)
        return docs

    def candidates(query, docs):
        nonlocal cache_hits, reused_seconds
        if settings.get("rewrite_answer"):
            query = natural_question(query)
        if reader == "first":
            result = timed("generation", answer_generator.generate_answer, query, docs)
            if not result["answer"]:
                return []
            doc = next(doc for doc in docs if doc["document_id"] in result["supporting_documents"])
            return [{"answer": result["answer"], "doc": doc, "score": 0.0}]
        if reader == "context":
            item = timed("generation", read_context, query, docs, checkpoint)
            return [item] if item else []
        if reader == "distil":
            return timed("generation", extract_distil, query, docs)
        if cache is None:
            pool = timed("generation", read_passages, query, docs, checkpoint)
        else:
            key = (checkpoint, query, tuple((doc["document_id"], doc["content"]) for doc in docs))
            if key not in cache:
                begin = perf_counter()
                raw_pool = timed("generation", read_passages, query, docs, checkpoint)
                cache[key] = (raw_pool, perf_counter() - begin)
            else:
                cache_hits += 1
                reused_seconds += cache[key][1]
            pool = [item.copy() for item in cache[key][0]]
        ranked = timed("verification", rerank_answers, query, pool, reader, weights)
        if reader == "ensemble":
            if len(ranked) == 1:
                return ranked
            if len(ranked) > 1 and ranked[0]["score"] - ranked[1]["score"] >= 0.12:
                return ranked
            spans = timed("generation", extract_distil, query, docs)
            agreement = {item["answer"].casefold() for item in spans}
            agreed = [item for item in ranked if item["answer"].casefold() in agreement]
            return agreed or ranked or spans
        return ranked

    def get_hop(query, hop):
        if not settings.get("retry"):
            docs = search(query, hop)
            return docs, candidates(query, docs)
        ranked = []

        def retrieve(request, retry_state):
            if retry_state["retry_count"]:
                return search(request, hop, {**state, "k": 10}, "multiquery")
            return search(request, hop)

        def check(docs, retry_state):
            nonlocal ranked
            ranked = candidates(query, docs)
            passed = bool(ranked) and ranked[0]["confidence"] >= -0.65
            return {"passed": passed, "missing_information": []}

        result = run_self_correction(
            {**state, "query": query, "max_retries": 1}, retrieve, check,
            lambda request, missing: natural_question(request)
        )
        return result["retrieved_documents"], ranked

    first_query, second_template = subquestions
    if oracle is not None and settings["oracle"] == "intermediate":
        first_docs = search(first_query, 0)
        first = [{"answer": oracle["intermediate"], "doc": None, "score": 0.0}]
    else:
        first_docs, first = get_hop(first_query, 0)

    paths = []
    for item in first[:settings.get("beam", 1)]:
        next_query = second_template.replace("#1", item["answer"])
        second_docs, answers = get_hop(next_query, 1)
        second = answers[0] if answers else None
        trace = [trace_hop(first_query, first_docs, item, first if item.get("doc") else []),
                 trace_hop(next_query, second_docs, second, answers)]
        if second:
            score = item["score"] + second["score"]
            paths.append((score, trace, item, second))
        else:
            paths.append((float("-inf"), trace, item, None))
    if paths:
        _, trace, first_item, final = max(paths, key=lambda path: path[0])
    else:
        trace, first_item, final = [trace_hop(first_query, first_docs, None, [])], None, None

    if settings.get("joint") and final:
        docs = list({item["doc"]["document_id"]: item["doc"] for item in (first_item, final)}.values())
        final = timed("generation", read_context, question, docs, checkpoint) or final
    return {
        "question_id": scope, "question": question,
        "answer": final["answer"] if final else "",
        "status": "answered" if final else "insufficient_evidence",
        "final_sources": [final["doc"]["document_id"]] if final else [],
        "hops": trace, "alternatives": [
            {"score": score if second else None, "hops": hops}
            for score, hops, _, second in paths if len(paths) > 1
        ],
        "seconds": round(perf_counter() - start, 4), "retrieval_calls": calls,
        "process_cpu_seconds": round(process_time() - cpu_start, 4),
        "candidate_cache_hits": cache_hits, "reused_generation_seconds": round(reused_seconds, 4),
        "profile": {stage: round(seconds, 4) for stage, seconds in timings.items()},
    }


def oracle_inputs(question, kind):
    data = {"support": [hop["paragraph_support_idx"] for hop in question["decomposition"]]}
    if kind == "intermediate":
        data["intermediate"] = question["decomposition"][0]["answer"]
    if kind == "passage":
        scope = {"dataset": "musique", "scope_id": question["question_id"], "k": 20}
        passages = real_retrieve("Find a passage.", {**scope, "k": 1000})
        data["passages"] = [[doc for doc in passages if paragraph_number(doc["document_id"]) == gold]
                            for gold in data["support"]]
    return data


@lru_cache(maxsize=1)
def source_version():
    folder = Path(__file__).parent
    digest = sha256()
    for name in ("accuracy_benchmark.py", "accuracy_protocol.py", "accuracy_methods.py"):
        digest.update((folder / name).read_bytes())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=folder, text=True).strip()
    return {"repo_head": commit, "experimental_source_sha256": digest.hexdigest()}


def stamp():
    return {"utc": datetime.now(timezone.utc).isoformat(), **source_version()}


def trained_artifacts(settings):
    names = []
    if settings.get("reader") == "learned":
        names.append("ranker.json")
    if settings.get("retrieval") == "passage_ranker":
        names.append("passage_ranker.json")
    if settings.get("checkpoint") == TUNED:
        names.append("decoder_pilot.safetensors")
    return {name: sha256((RESULTS / name).read_bytes()).hexdigest() for name in names}


def run(group, name, questions, cache=None):
    settings = METHODS[name]
    if settings.get("oracle") and group != "diagnostic":
        raise ValueError("Oracle inputs are limited to diagnostic runs.")
    weights = None
    if settings.get("reader") == "learned":
        weights = json.loads((RESULTS / "ranker.json").read_text(encoding="utf-8"))
    setup = perf_counter()
    mode = settings.get("retrieval")
    retrieval_modes = {mode, settings.get("second_retrieval")}
    if retrieval_modes & {"titles", "passage_ranker"}:
        prepare_titles(QUESTIONS.with_name("musique_documents.jsonl"),
                       {item["question_id"] for item in questions})
    if retrieval_modes & {"e5", "fused"}:
        for item in questions:
            prepare_e5_scope({"dataset": "musique", "scope_id": item["question_id"], "k": 5})
    # Warm up each selected model on one example before collecting measurements.
    warm = questions[0]
    warm_input = ["What does the passage say?", "What is #1?"]
    warm_oracle = oracle_inputs(warm, settings["oracle"]) if settings.get("oracle") else None
    solve(warm["question"], warm_input, warm["question_id"], settings, weights, warm_oracle)
    setup_seconds = round(perf_counter() - setup, 3)

    process = psutil.Process()
    peak = round(process.memory_info().rss / 1024**2)
    rows = []
    for item in questions:
        steps = [step["question"] for step in item["decomposition"]]
        oracle = oracle_inputs(item, settings["oracle"]) if settings.get("oracle") else None
        rows.append(solve(item["question"], steps, item["question_id"], settings, weights, oracle, cache))
        peak = max(peak, round(process.memory_info().rss / 1024**2))
    aliases = load_aliases("diagnostic" if group == "diagnostic" else group,
                           [row["question_id"] for row in rows])
    for row, item in zip(rows, questions, strict=True):
        score_row(row, item, aliases[row["question_id"]])

    summary = summarize(rows, peak)
    summary["setup_seconds"] = setup_seconds
    summary["mean_process_cpu_seconds"] = round(sum(row["process_cpu_seconds"] for row in rows) / len(rows), 3)
    summary["support_ndcg"] = round(sum(
        1 / log2(rank + 1) for row in rows for rank in row["support_rank"] if rank
    ) / (2 * len(rows)), 4)
    summary["profile_mean_seconds"] = {
        stage: round(sum(row["profile"][stage] for row in rows) / len(rows), 3)
        for stage in ("retrieval", "generation", "verification")
    }
    summary["candidate_cache_hits"] = sum(row["candidate_cache_hits"] for row in rows)
    summary["median_seconds_with_reused_cost"] = round(median(
        row["seconds"] + row["reused_generation_seconds"] for row in rows
    ), 3)
    reader = settings.get("reader", "first")
    configuration = {
        "method": name, "group": group, "k": settings.get("k", 5), "seed": SEED,
        "reader": DISTIL if reader == "distil" else settings.get("checkpoint", SMALL),
        "additional_model": NLI if reader == "nli" else DISTIL if reader == "ensemble" else None,
        "reranker": CROSS12 if "cross12" in retrieval_modes else (
            CROSS_ENCODER if retrieval_modes & {"cross", "fused", "multiquery", "titles"} else None
        ),
        "prompt": CONTEXT_PROMPT if reader == "context" else PROMPT if reader != "distil" else None,
        "joint_prompt": CONTEXT_PROMPT if settings.get("joint") else None,
        "shared_development_cache": cache is not None,
        "trained_artifacts": trained_artifacts(settings),
        "decoding": {"do_sample": False, "max_new_tokens": 24 if reader == "context" else 40},
        "options": settings, **stamp(),
    }
    path = RESULTS / group / f"{name}.json"
    write_json(path, {"configuration": configuration, "summary": summary, "predictions": rows})
    print(group, name, summary, flush=True)


def freeze():
    path = RESULTS / "selection.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    studies = {file.stem: json.loads(file.read_text(encoding="utf-8"))
               for file in sorted((RESULTS / "dev").glob("*.json"))}
    control = studies["baseline"]["summary"]["counts"]
    candidates = []
    for name, run in studies.items():
        summary = run["summary"]
        counts = summary["counts"]
        if counts["completion"] >= 0.90 * summary["total"] and counts["correct_chain"] >= control["correct_chain"]:
            cost = summary.get("median_seconds_with_reused_cost", summary["median_seconds"])
            candidates.append((-counts["final_em"], -counts["correct_chain"], cost, name))
    chosen = min(candidates)[-1]
    chosen_counts = studies[chosen]["summary"]["counts"]
    if all(chosen_counts[key] == control[key] for key in ("final_em", "correct_chain")):
        chosen = "baseline"
    selection = {
        "selected": chosen, "tested": list(studies), "controls": ["baseline", "cross5"],
        "trained_artifacts": trained_artifacts(METHODS[chosen]),
        "rule": "Require 90% completion and baseline chain EM. Rank by final EM, chain EM, then median latency. Keep baseline when both accuracy measures tie.",
        **stamp(),
    }
    write_json(path, selection)
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("smoke", "diagnostic", "dev", "freeze", "holdout"))
    parser.add_argument("methods", nargs="*", choices=list(METHODS))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    source_version()
    if args.group == "freeze":
        print(freeze())
        return
    if args.group == "holdout":
        if args.methods:
            parser.error("The holdout evaluates the frozen candidate and controls.")
        selected = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
        if selected["experimental_source_sha256"] != source_version()["experimental_source_sha256"]:
            parser.error("The accuracy code changed after selection.")
        if selected["trained_artifacts"] != trained_artifacts(METHODS[selected["selected"]]):
            parser.error("A trained checkpoint changed after selection.")
        args.methods = list(dict.fromkeys(selected["controls"] + [selected["selected"]]))
    if not args.methods:
        parser.error("Choose at least one method.")
    questions = load_group("dev" if args.group == "smoke" else args.group)
    if args.group == "smoke":
        questions = questions[:2]
    cache = {} if args.group == "dev" else None
    for name in args.methods:
        if (RESULTS / args.group / f"{name}.json").exists() and args.group != "smoke":
            print("Using saved", args.group, name, flush=True)
        else:
            run(args.group, name, questions, cache)


if __name__ == "__main__":
    main()

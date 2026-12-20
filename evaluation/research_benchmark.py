# Run the EXIT404 research comparisons without changing the game backend.

import argparse
import json
from pathlib import Path
import random
from time import perf_counter

import psutil
import torch

from backend.reasoning import answer_generator
from backend.reasoning.multi_hop import run_sequential_reasoning
from backend.retrieval.real_retriever import real_retrieve, retrieve_by_sentence
from evaluation.benchmark_multi_hop import QUESTIONS, RESULTS as OLD_RESULTS
from evaluation.multi_hop_methods import CROSS_ENCODER, retrieve_with_cross_encoder, use_answer_model
from evaluation.research_methods import (
    E5_MODEL, FOCUSED_PROMPT, QA_MODEL, QA_REVISION, choose_span, extract_candidates, focused_answer,
    natural_question, prepare_e5_scope, retrieve_cross_10, retrieve_e5, retrieve_lexical, retry_retrieval
)
from evaluation.research_metrics import paragraph_number, score_row, summarize


RESULTS = Path(__file__).resolve().parent / "research_results"
RAW = QUESTIONS.parents[1] / "raw" / "MuSiQue" / "data"
SEED = 404
loaded_flan = answer_generator.MODEL_NAME
BASE_PROMPT = (
    "Answer the question using only the context. Give a short, direct answer. "
    "If unknown, say unknown.\nContext: {content}\nQuestion: {question}\nAnswer:"
)
METHODS = {
    "baseline": {},
    "oracle": {"oracle": True},
    "extractive": {"answer": "extractive"},
    "entity": {"answer": "entity"},
    "beam": {"answer": "extractive", "beam": 3},
    "bm25": {"retrieval": "bm25"},
    "hybrid": {"retrieval": "rrf"},
    "retry": {"answer": "extractive", "retry": True},
    "k3": {"k": 3},
    "k10": {"k": 10},
    "k15": {"k": 15},
    "sentence": {"retrieval": "sentence", "k": 10},
    "cross5": {"retrieval": "cross5"},
    "cross10": {"retrieval": "cross10"},
    "rewrite": {"rewrite": True},
    "agreement": {"answer": "agreement"},
    "cross_extract": {"answer": "extractive", "retrieval": "cross10"},
    "extract_rewrite": {"answer": "extractive", "rewrite": True},
    "focused": {"answer": "focused"},
    "base": {"model": "google/flan-t5-base"},
    "e5": {"retrieval": "e5"}
}


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def saved_ids(name):
    data = json.loads((OLD_RESULTS / f"{name}.json").read_text(encoding="utf-8"))
    return [row["question_id"] for row in data["predictions"]]


def make_split():
    # Reuse the diagnostic questions and reserve dev questions before running models.
    path = RESULTS / "split.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    diagnostic = saved_ids("baseline")
    earlier_dev = saved_ids("baseline_dev")
    pool = sorted(
        item["question_id"] for item in read_jsonl(QUESTIONS)
        if item["split"] == "dev" and len(item["decomposition"]) == 2
        and item["question_id"] not in earlier_dev
    )
    chosen = random.Random(SEED).sample(pool, 44)
    groups = {"diagnostic": diagnostic, "dev": earlier_dev + chosen[:4], "holdout": chosen[4:]}
    assert len({key for group in groups.values() for key in group}) == 84
    write_json(path, {"seed": SEED, "groups": groups})
    return {"seed": SEED, "groups": groups}


def load_group(group):
    ids = make_split()["groups"][group]
    wanted = set(ids)
    questions = {
        item["question_id"]: item for item in read_jsonl(QUESTIONS) if item["question_id"] in wanted
    }
    return [questions[key] for key in ids]


def load_aliases(group, ids):
    source_split = "train" if group == "diagnostic" else "dev"
    wanted = set(ids)
    aliases = {}
    for item in read_jsonl(RAW / f"musique_ans_v1.0_{source_split}.jsonl"):
        if item["id"] in wanted:
            aliases[item["id"]] = item["answer_aliases"]
        if len(aliases) == len(wanted):
            break
    assert len(aliases) == len(wanted)
    return aliases


def retrieve_for(settings):
    name = settings.get("retrieval", "dense")
    if name in ("bm25", "rrf"):
        return lambda question, state: retrieve_lexical(question, state, hybrid=name == "rrf")
    return {
        "dense": real_retrieve, "sentence": retrieve_by_sentence,
        "cross5": retrieve_with_cross_encoder, "cross10": retrieve_cross_10,
        "e5": retrieve_e5
    }[name]


def answer_for(settings):
    name = settings.get("answer", "flan")
    if name == "flan":
        return answer_generator.generate_answer
    if name == "focused":
        return focused_answer
    return lambda question, docs: choose_span(question, docs, name)


def hop_record(question, docs, answer):
    return {
        "question": question,
        "answer": answer["answer"],
        "status": answer["status"],
        "retrieved": [doc["document_id"] for doc in docs],
        "sources": answer["supporting_documents"],
        "confidence": answer.get("confidence"),
    }


def candidate_paths(subquestions, state, retrieve, answer, limit):
    # Try at most three different generated hop 1 answers.
    first_docs = retrieve(subquestions[0], state)
    paths = []
    seen = set()
    for first in extract_candidates(subquestions[0], first_docs):
        if first["answer"].casefold() in seen:
            continue
        seen.add(first["answer"].casefold())
        second_question = subquestions[1].replace("#1", first["answer"])
        second_docs = retrieve(second_question, state)
        second = answer(second_question, second_docs)
        paths.append({
            "hops": [
                hop_record(subquestions[0], first_docs, first),
                hop_record(second_question, second_docs, second)
            ],
            "score": first["confidence"] * second.get("confidence", 0),
            "answer": second["answer"],
            "status": second["status"],
        })
        if len(paths) == limit:
            break
    if not paths:
        result = {"answer": "", "status": "insufficient_evidence",
                  "hops": [hop_record(subquestions[0], first_docs, answer(subquestions[0], []))]}
    else:
        result = max(paths, key=lambda path: path["score"]).copy()
    result["alternatives"] = paths
    return result


def predict(question_id, question, subquestions, settings, retrieve, answer, oracle=None):
    # Predict using only the prompt inputs and the selected retrieval callback.
    retrieval_calls = 0
    trace = []
    state = {"dataset": "musique", "scope_id": question_id, "k": settings.get("k", 5)}
    if settings.get("rewrite"):
        subquestions = [natural_question(step) for step in subquestions]
    start = perf_counter()

    def search(query, search_state):
        nonlocal retrieval_calls
        retrieval_calls += 1
        return retrieve(query, search_state)

    def get_docs(query, search_state):
        if oracle is not None:
            return oracle[len(trace)]
        if settings.get("retry"):
            return retry_retrieval(query, search_state, search, answer)
        return search(query, search_state)

    def answer_and_record(query, docs):
        result = answer(query, docs)
        trace.append(hop_record(query, docs, result))
        return result

    if settings.get("beam"):
        result = candidate_paths(subquestions, state, search, answer, settings["beam"])
    else:
        result = run_sequential_reasoning(question, subquestions, get_docs, answer_and_record, state)
        result["hops"] = trace

    return {
        "question_id": question_id, "question": question,
        "answer": result["answer"], "status": result["status"], "hops": result["hops"],
        "alternatives": result.get("alternatives", []), "retrieval_calls": retrieval_calls,
        "seconds": round(perf_counter() - start, 4)
    }


def oracle_evidence(question):
    # This diagnostic alone takes annotated supporting paragraphs as input.
    state = {"dataset": "musique", "scope_id": question["question_id"], "k": 1000}
    docs = real_retrieve("Find a passage.", state)
    return [
        [doc for doc in docs if paragraph_number(doc["document_id"]) == hop["paragraph_support_idx"]]
        for hop in question["decomposition"]
    ]


def run(group, name, questions):
    global loaded_flan
    settings = METHODS[name]
    if settings.get("oracle") and group != "diagnostic":
        raise ValueError("The oracle is restricted to the original diagnostic group.")
    retrieve = retrieve_for(settings)
    answer = answer_for(settings)
    task = settings.get("answer", "flan")
    generator = settings.get("model", answer_generator.MODEL_NAME)
    if task in ("flan", "focused") and loaded_flan != generator:
        use_answer_model(generator)
        loaded_flan = generator

    # Warm up the index and models outside the timed questions.
    start_setup = perf_counter()
    state = {"dataset": "musique", "scope_id": questions[0]["question_id"], "k": settings.get("k", 5)}
    if settings.get("retrieval") == "e5":
        for item in questions:
            prepare_e5_scope({**state, "scope_id": item["question_id"]})
    retrieve("Find a passage.", state)
    answer("When did the library open?", [{"document_id": "warmup", "content": "The library opened in 1995."}])
    setup_seconds = round(perf_counter() - start_setup, 3)
    process = psutil.Process()
    rows = []
    peak = round(process.memory_info().rss / 1024**2)
    for item in questions:
        steps = [hop["question"] for hop in item["decomposition"]]
        oracle = oracle_evidence(item) if settings.get("oracle") else None
        rows.append(predict(item["question_id"], item["question"], steps, settings, retrieve, answer, oracle))
        peak = max(peak, round(process.memory_info().rss / 1024**2))

    aliases = load_aliases(group, [row["question_id"] for row in rows])
    for row, item in zip(rows, questions):
        score_row(row, item, aliases[row["question_id"]])

    configuration = {
        "method": name, "group": group, "seed": SEED, "k": settings.get("k", 5),
        "embedding": E5_MODEL if settings.get("retrieval") == "e5" else "sentence-transformers/all-MiniLM-L6-v2",
        "retrieval": "oracle" if settings.get("oracle") else settings.get("retrieval", "dense"),
        "answer_model": generator if task in ("flan", "focused") else f"{QA_MODEL}@{QA_REVISION}",
        "prompt": FOCUSED_PROMPT if task == "focused" else BASE_PROMPT if task == "flan" else "Extract a span from the question and passage.",
        "decoding": {"do_sample": False, "max_new_tokens": 40, "max_length": 512}
        if task in ("flan", "focused") else {
            "top_spans_per_passage": 1, "max_seq_len": 384, "max_answer_len": 20,
            "abstention": "best span score must exceed the first-token null score"
        },
        "cpu_threads": torch.get_num_threads(), "options": settings
    }
    if settings.get("retrieval") in ("cross5", "cross10"):
        configuration["reranker"] = CROSS_ENCODER
    summary = summarize(rows, peak)
    summary["setup_seconds"] = setup_seconds
    write_json(RESULTS / group / f"{name}.json", {
        "configuration": configuration, "summary": summary, "predictions": rows
    })
    print(group, name, summary, flush=True)


def freeze_selection():
    # Use development results only and keep the decision once written.
    path = RESULTS / "selection.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    summaries = {
        result.stem: json.loads(result.read_text(encoding="utf-8"))["summary"]
        for result in sorted((RESULTS / "dev").glob("*.json"))
    }
    baseline = summaries["baseline"]
    eligible = [
        name for name, summary in summaries.items()
        if summary["counts"]["completion"] * 10 >= summary["total"] * 9
        and summary["counts"]["correct_chain"] >= baseline["counts"]["correct_chain"]
    ]
    winner = min(
        eligible,
        key=lambda name: (
            -summaries[name]["counts"]["final_em"],
            -summaries[name]["counts"]["correct_chain"],
            summaries[name]["median_seconds"],
            name
        )
    )
    if all(summaries[winner]["counts"][key] == baseline["counts"][key]
           for key in ("final_em", "correct_chain")):
        winner = "baseline"
    selection = {
        "selected": winner,
        "rule": "At least 90% completion and baseline chain EM. Rank by final EM, chain EM, then median time. Keep baseline on a tie in both accuracy measures.",
        "reviewed": list(summaries),
        "eligible": eligible,
    }
    write_json(path, selection)
    return selection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("prepare", "diagnostic", "dev", "freeze", "holdout"))
    parser.add_argument("methods", nargs="*", choices=list(METHODS))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    if args.group == "prepare":
        print({key: len(ids) for key, ids in make_split()["groups"].items()})
    elif args.group == "freeze":
        print(freeze_selection())
    else:
        if args.group == "holdout":
            selection = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
            required = list(dict.fromkeys(["baseline", selection["selected"]]))
            if args.methods and args.methods != required:
                parser.error("Run exactly the frozen baseline and selected method.")
            args.methods = required
        if not args.methods:
            parser.error("Choose at least one method.")
        questions = load_group(args.group)
        for name in args.methods:
            if args.group == "holdout" and (RESULTS / "holdout" / f"{name}.json").exists():
                print("Using the existing frozen holdout result for", name)
                continue
            run(args.group, name, questions)

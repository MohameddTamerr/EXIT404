# Fix new evaluation groups and inspect old predictions before tuning.

import csv
import json
import random
import re
import sqlite3
from collections import Counter
from hashlib import sha256
from pathlib import Path

from backend.retrieval.real_retriever import VECTOR_PATH
from evaluation.benchmark_multi_hop import QUESTIONS
from evaluation.research_benchmark import BASE_PROMPT, RESULTS as PREVIOUS, read_jsonl, write_json
from evaluation.research_metrics import paragraph_number


RESULTS = Path(__file__).resolve().parent / "accuracy_results"
SEED = 2404
DB = (VECTOR_PATH / "musique_full_lookup.db").resolve()


def components(scope):
    return set(scope.split("__", 1)[1].split("_"))


def passage_signatures(db, scope):
    rows = db.execute("SELECT text FROM documents WHERE scope_id = ?", (scope,))
    return {
        sha256(" ".join(re.findall(r"\w+", text.casefold())).encode()).hexdigest()
        for (text,) in rows
    }


def prepare_split():
    path = RESULTS / "split.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    previous = json.loads((PREVIOUS / "split.json").read_text(encoding="utf-8"))["groups"]
    excluded = set().union(*map(set, previous.values()))
    prior_components = set().union(*(components(scope) for scope in excluded))
    pool = sorted(
        item["question_id"] for item in read_jsonl(QUESTIONS)
        if item["split"] == "dev" and len(item["decomposition"]) == 2
        and item["question_id"] not in excluded
        and not components(item["question_id"]) & prior_components
    )
    with sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True) as db:
        prior_passages = set().union(*(passage_signatures(db, scope) for scope in excluded))
        passages = {scope: passage_signatures(db, scope) for scope in pool}
    pool = [scope for scope in pool if passages[scope] and not passages[scope] & prior_passages]
    random.Random(SEED).shuffle(pool)
    dev = pool[:40]
    dev_components = set().union(*(components(scope) for scope in dev))
    dev_passages = set().union(*(passages[scope] for scope in dev))
    holdout_pool = [
        scope for scope in pool[40:]
        if not components(scope) & dev_components and not passages[scope] & dev_passages
    ]
    holdout = holdout_pool[:80]
    assert len(dev) == 40 and len(holdout) == 80
    manifest = {
        "seed": SEED,
        "groups": {"diagnostic": previous["diagnostic"], "dev": dev, "holdout": holdout},
        "previously_inspected_questions": sorted(excluded),
        "pool_excluding_prior_passages": len(pool),
        "holdout_pool_excluding_dev_passages": len(holdout_pool),
        "match_rule": "Different IDs, no shared component IDs or exact normalized indexed passage chunks across the new groups or with the previous groups."
    }
    write_json(path, manifest)
    return manifest


def load_group(group):
    ids = prepare_split()["groups"][group]
    wanted = set(ids)
    rows = {q["question_id"]: q for q in read_jsonl(QUESTIONS) if q["question_id"] in wanted}
    return [rows[scope] for scope in ids]


def source_text(db, doc_id, scope):
    row = db.execute(
        "SELECT text FROM documents WHERE scope_id = ? AND document_id = ?", (scope, doc_id)
    ).fetchone()
    return row[0] if row else ""


def inspect_hop(db, tokenizer, row, hop_index):
    if hop_index >= len(row["hops"]):
        return {"finding": "not reached"}
    hop = row["hops"][hop_index]
    gold = row["expected_paragraphs"][hop_index]
    key = f"hop_{hop_index+1}_em"
    rank = row["support_rank"][hop_index]
    sources = hop["sources"]
    source_rank = [hop["retrieved"].index(doc) + 1 for doc in sources if doc in hop["retrieved"]]
    selected_gold = any(paragraph_number(doc) == gold for doc in sources)
    texts = [source_text(db, doc, row["question_id"]) for doc in sources]
    # The baseline puts its question after the passage and truncates at 512 tokens.
    truncated = any(len(tokenizer.encode(BASE_PROMPT.format(content=body, question=hop["question"]),
                                         verbose=False)) > 512 for body in texts)
    literal = bool(hop["answer"]) and any(hop["answer"].casefold() in body.casefold() for body in texts)
    if row["scores"][key]:
        finding = "exact match"
    elif not hop["answer"]:
        finding = "abstained"
    elif not literal:
        finding = "selected source lacks literal answer"
    elif rank is None:
        finding = "no annotated passage in candidates"
    elif selected_gold:
        finding = "wrong answer from annotated passage"
    elif source_rank and rank > min(source_rank):
        finding = "annotated passage ranked below selected source"
    else:
        finding = "other source selected despite earlier annotated passage"
    both_years = all(re.fullmatch(r"\d{4}", value.strip())
                     for value in (hop["answer"], row["expected_hops"][hop_index]))
    return {
        "query": hop["question"], "answer": hop["answer"],
        "expected": row["expected_hops"][hop_index], "finding": finding,
        "gold_rank": rank, "source_ids": " ".join(sources), "literal_match": literal,
        "prompt_over_512": truncated, "wrong_year": both_years and not row["scores"][key],
        "unresolved_placeholder": bool(re.search(r"#\d+", hop["question"])),
    }


def audit_existing():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
    observations = []
    totals = {}
    with sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True) as db:
        for group, methods in (("diagnostic", ("baseline",)), ("dev", ("baseline", "cross5")),
                               ("holdout", ("baseline", "cross5"))):
            for method in methods:
                saved = json.loads((PREVIOUS / group / f"{method}.json").read_text(encoding="utf-8"))
                counts = Counter()
                for row in saved["predictions"]:
                    one, two = [inspect_hop(db, tokenizer, row, i) for i in range(2)]
                    scores = row["scores"]
                    counts["questions"] += 1
                    counts["final_miss"] += not scores["final_em"]
                    counts["miss_with_complete_evidence"] += not scores["final_em"] and scores["complete_evidence"]
                    counts["long_selected_prompt"] += any(hop.get("prompt_over_512") for hop in (one, two))
                    counts["unresolved_placeholder"] += any(hop.get("unresolved_placeholder") for hop in (one, two))
                    counts["alias_or_normalization_credit"] += scores["final_em"] and not scores["legacy_final_em"]
                    counts["wrong_year_hop"] += sum(bool(hop.get("wrong_year")) for hop in (one, two))
                    if scores["final_em"]:
                        primary = "final match"
                    elif not scores["hop_1_em"]:
                        primary = "hop 1: " + one["finding"]
                    else:
                        primary = "hop 2: " + two["finding"]
                    counts[primary] += 1
                    record = {
                        "group": group, "method": method, "question_id": row["question_id"],
                        "question": row["question"], "final_answer": row["answer"],
                        "expected_final": row["expected_answer"], "official_em": scores["final_em"],
                        "legacy_em": scores["legacy_final_em"], "primary_observation": primary,
                        "possible_propagation": not scores["hop_1_em"] and not scores["hop_2_em"],
                        "complete_evidence": scores["complete_evidence"],
                    }
                    for i, hop in enumerate((one, two), 1):
                        record.update({f"hop_{i}_{key}": value for key, value in hop.items()})
                    observations.append(record)
                totals[f"{group}/{method}"] = dict(counts)

    fields = list(dict.fromkeys(key for row in observations for key in row))
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "prior_errors.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(observations)
    write_json(RESULTS / "audit_summary.json", totals)
    return totals


if __name__ == "__main__":
    manifest = prepare_split()
    print("Groups:", {key: len(ids) for key, ids in manifest["groups"].items()}, flush=True)
    print(json.dumps(audit_existing(), indent=2))

# Inspect the existing baseline answers and their selected evidence.

import csv
import json
import sqlite3

from backend.retrieval.real_retriever import VECTOR_PATH
from evaluation.benchmark_multi_hop import QUESTIONS, RESULTS as OLD_RESULTS, normalize
from evaluation.research_benchmark import RESULTS, load_aliases, read_jsonl
from evaluation.research_metrics import paragraph_number, score_row


def inspect_hop(row, index, db):
    if index >= len(row["hops"]):
        return {"result": "not reached"}
    hop = row["hops"][index]
    gold = row["expected_paragraphs"][index]
    matched = row["scores"][f"hop_{index+1}_em"]
    known_sources = {paragraph_number(doc_id) for doc_id in hop["sources"]}
    literal = False
    for doc_id in hop["sources"]:
        text = db.execute(
            "SELECT text FROM documents WHERE scope_id = ? AND document_id = ?",
            (row["question_id"], doc_id)
        ).fetchone()
        literal |= bool(hop["answer"] and text and hop["answer"].casefold() in text[0].casefold())

    if matched:
        result = "exact match"
        if normalize(hop["answer"]) != normalize(row["expected_hops"][index]):
            result = "formatting match under official rules"
    elif not hop["answer"]:
        result = "abstention"
    elif not row["scores"][f"hop_{index+1}_evidence"]:
        result = "annotated evidence missing"
    elif gold not in known_sources:
        result = "other source selected"
    else:
        result = "wrong span in annotated source"

    return {
        "query": hop["question"],
        "predicted": hop["answer"],
        "expected": row["expected_hops"][index],
        "result": result,
        "annotated_rank": row["support_rank"][index],
        "literal_source_match": literal,
        "sources": " ".join(hop["sources"])
    }


def main():
    archived = {
        group: json.loads((OLD_RESULTS / f"{filename}.json").read_text(encoding="utf-8"))["predictions"]
        for group, filename in (("diagnostic", "baseline"), ("earlier_dev", "baseline_dev"))
    }
    wanted = {row["question_id"] for rows in archived.values() for row in rows}
    questions = {item["question_id"]: item for item in read_jsonl(QUESTIONS) if item["question_id"] in wanted}
    oracle = json.loads((RESULTS / "diagnostic" / "oracle.json").read_text(encoding="utf-8"))
    oracle_rows = {row["question_id"]: row["scores"]["final_em"] for row in oracle["predictions"]}
    database = (VECTOR_PATH / "musique_full_lookup.db").resolve()

    rows = []
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
        for group, predictions in archived.items():
            aliases = load_aliases(group, [row["question_id"] for row in predictions])
            for row in predictions:
                key = row["question_id"]
                score_row(row, questions[key], aliases[key])
                scores = row["scores"]
                finding = {
                    "group": group, "question_id": key, "question": row["question"],
                    "final_answer": row["answer"], "gold_answer": row["expected_answer"],
                    "legacy_final_em": scores["legacy_final_em"], "official_final_em": scores["final_em"],
                    "complete_evidence": scores["complete_evidence"],
                    "oracle_final_em": oracle_rows.get(key),
                    "possible_propagation": not scores["hop_1_em"] and not scores["hop_2_em"],
                    "final_correct_chain_mismatch": scores["final_em"] and not scores["correct_chain"],
                }
                for i in range(2):
                    for name, value in inspect_hop(row, i, db).items():
                        finding[f"hop_{i+1}_{name}"] = value
                rows.append(finding)

    with (RESULTS / "error_audit.csv").open("w", encoding="utf-8", newline="") as file:
        fields = list(dict.fromkeys(name for row in rows for name in row))
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("Audited baseline questions:", len(rows))


if __name__ == "__main__":
    main()

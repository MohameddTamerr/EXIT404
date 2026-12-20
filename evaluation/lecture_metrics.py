# Score saved answers and evidence after prediction.

import csv
from collections import Counter
from itertools import zip_longest
from statistics import mean, median

from evaluation.accuracy_methods import grounded
from evaluation.accuracy_protocol import source_text
from evaluation.research_metrics import answer_tokens, paragraph_number, score_row


def token_overlap(answer, references):
    predicted = answer_tokens(answer)
    scores = []
    for reference in references:
        expected = answer_tokens(reference)
        if not predicted or not expected:
            same = float(predicted == expected)
            scores.append((same, same, same))
            continue
        matches = sum((Counter(predicted) & Counter(expected)).values())
        precision = matches / len(predicted)
        recall = matches / len(expected)
        f1 = 2 * matches / (len(predicted) + len(expected))
        scores.append((precision, recall, f1))
    return max(scores, key=lambda score: score[2])


def retrieval_metrics(hops, relevant):
    # Alternate ranks from the two hop lists and count each original paragraph once.
    ranking = []
    for rank in zip_longest(*(hop["retrieved"] for hop in hops)):
        for doc_id in rank:
            if doc_id is not None and paragraph_number(doc_id) not in ranking:
                ranking.append(paragraph_number(doc_id))
    metrics = {"ranked_paragraphs": len(ranking)}
    for k in (1, 3, 5, 10):
        top = ranking[:k]
        hits = len(relevant.intersection(top))
        metrics[f"returned_at_{k}"] = len(top)
        metrics[f"precision_at_{k}"] = hits / len(top) if top else 0.0
        metrics[f"recall_at_{k}"] = hits / len(relevant) if relevant else 0.0
    metrics["rr"] = next((1 / rank for rank, p in enumerate(ranking, 1) if p in relevant), 0.0)
    return metrics


def first_error(row):
    if row["scores"]["final_em"]:
        return "final match"
    for i, rank in enumerate(row["support_rank"]):
        if row["scores"][f"hop_{i + 1}_em"]:
            continue
        label = f"hop {i + 1}: "
        if i >= len(row["hops"]):
            return label + "unreached"
        hop = row["hops"][i]
        if not hop["answer"]:
            return label + "abstained"
        if rank is None:
            return label + "support absent"
        gold = row["expected_paragraphs"][i]
        if any(paragraph_number(doc) == gold for doc in hop["sources"]):
            return label + "wrong answer from annotated passage"
        return label + "different passage selected"
    return "final mismatch after correct hops"


def evaluate_row(row, question, aliases, db):
    score_row(row, question, aliases)
    p, r, f1 = token_overlap(row["answer"], [question["answer"], *aliases])
    scores = row["scores"]
    hop1, hop2, final = scores["hop_1_em"], scores["hop_2_em"], scores["final_em"]
    last_hop = row["hops"][-1] if row["hops"] else {}
    scope = row["question_id"]
    sources = row.get("final_sources", last_hop.get("sources", []))
    retrieved = [doc for hop in row["hops"] for doc in hop["retrieved"]]
    return {
        "question_id": scope, "question": row["question"], "answer": row["answer"],
        "reference": question["answer"], "seconds": row["seconds"],
        **retrieval_metrics(row["hops"], set(question["supporting_indices"])),
        **scores, "token_precision": p, "token_recall": r, "token_f1": f1,
        "hop_1_wrong_hop_2_wrong": not hop1 and not hop2,
        "hop_1_correct_hop_2_wrong": hop1 and not hop2,
        "hop_1_wrong_final_correct": not hop1 and final,
        "both_passages_final_wrong": scores["complete_evidence"] and not final,
        "literal_in_retrieved": any(grounded(row["answer"], source_text(db, doc, scope)) for doc in retrieved),
        "literal_in_citation": any(grounded(row["answer"], source_text(db, doc, scope)) for doc in sources),
        "final_sources": " ".join(sources), "first_error": first_error(row),
        **{f"hop_{i}_rank": rank for i, rank in enumerate(row["support_rank"], 1)},
        **{f"hop_{i}_answer": hop.get("answer", "") for i, hop in enumerate((row["hops"] + [{}, {}])[:2], 1)},
        **{f"hop_{i}_query": hop.get("question", "") for i, hop in enumerate((row["hops"] + [{}, {}])[:2], 1)},
    }


def summarize(rows):
    counts = [key for key, value in rows[0].items() if isinstance(value, bool)]
    averages = [key for key in rows[0] if key.startswith(("precision_at_", "recall_at_", "token_", "returned_at_"))]
    result = {"total": len(rows), "counts": {key: sum(row[key] for row in rows) for key in counts}}
    result.update({key: round(mean(row[key] for row in rows), 5) for key in averages})
    result["mrr"] = round(mean(row["rr"] for row in rows), 5)
    result["mean_seconds"] = round(mean(row["seconds"] for row in rows), 3)
    result["median_seconds"] = round(median(row["seconds"] for row in rows), 3)
    result["first_errors"] = dict(Counter(row["first_error"] for row in rows))
    return result


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

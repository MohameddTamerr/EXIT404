# Score predictions after the model has finished answering.

from collections import Counter
import re
import string
from statistics import mean, median

from evaluation.benchmark_multi_hop import normalize


def answer_tokens(text):
    # Follow the MuSiQue answer scorer's punctuation and article rules.
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def token_f1(predicted, expected):
    if not predicted or not expected:
        return float(predicted == expected)
    common = sum((Counter(predicted) & Counter(expected)).values())
    return 2 * common / (len(predicted) + len(expected))


def paragraph_number(document_id):
    return int(document_id.rsplit("/", 1)[-1].split("_", 1)[0])


def score_row(row, question, aliases):
    steps = question["decomposition"]
    gold_paragraphs = set(question["supporting_indices"])
    hop_matches = []
    hop_recall = []
    support_rank = []
    all_found = set()
    for i, step in enumerate(steps):
        hop = row["hops"][i] if i < len(row["hops"]) else {}
        retrieved = [paragraph_number(doc_id) for doc_id in hop.get("retrieved", [])]
        all_found.update(retrieved)
        gold = step["paragraph_support_idx"]
        hop_recall.append(gold in retrieved)
        support_rank.append(retrieved.index(gold) + 1 if gold in retrieved else None)
        hop_matches.append(answer_tokens(hop.get("answer", "")) == answer_tokens(step["answer"]))

    references = [question["answer"], *aliases]
    reference_tokens = [answer_tokens(answer) for answer in references]
    predicted = answer_tokens(row["answer"])
    row["expected_answer"] = question["answer"]
    row["expected_hops"] = [step["answer"] for step in steps]
    row["expected_paragraphs"] = [step["paragraph_support_idx"] for step in steps]
    row["support_rank"] = support_rank
    row["scores"] = {
        "hop_1_em": hop_matches[0],
        "hop_2_em": hop_matches[1],
        "final_em": predicted in reference_tokens,
        "legacy_final_em": normalize(row["answer"]) == normalize(question["answer"]),
        "correct_chain": all(hop_matches),
        "hop_1_evidence": hop_recall[0],
        "hop_2_evidence": hop_recall[1],
        "complete_evidence": gold_paragraphs.issubset(all_found),
        "completion": row["status"] == "answered",
    }
    row["token_f1"] = max(token_f1(predicted, answer) for answer in reference_tokens)


def summarize(rows, peak_mib):
    counts = {key: sum(row["scores"][key] for row in rows) for key in rows[0]["scores"]}
    answered = [row for row in rows if row["scores"]["completion"]]
    latencies = [row["seconds"] for row in rows]
    ranks = [rank for row in rows for rank in row["support_rank"] if rank is not None]
    return {
        "total": len(rows),
        "counts": counts,
        "answered_correct": sum(row["scores"]["final_em"] for row in answered),
        "token_f1": round(mean(row["token_f1"] for row in rows), 4),
        "mean_seconds": round(mean(latencies), 3),
        "median_seconds": round(median(latencies), 3),
        "mean_retrieval_calls": round(mean(row["retrieval_calls"] for row in rows), 2),
        "support_mrr": round(sum(1 / rank for rank in ranks) / (2 * len(rows)), 4),
        "sampled_peak_rss_mib": peak_mib,
    }

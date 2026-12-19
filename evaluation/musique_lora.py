"""Train a local LoRA reranker and compare it to the frozen MiniLM checkpoint."""

import argparse
from collections import defaultdict
from contextlib import closing, nullcontext
from itertools import batched
import json
from math import sqrt
from pathlib import Path
import random
import re
import sqlite3
from statistics import mean, stdev

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
METRICS = ("precision_at_5", "recall_at_5", "precision_at_10", "recall_at_10",
           "all_evidence_at_5", "all_evidence_at_10")
RANK = 8
ALPHA = 16
MAX_LENGTH = 192


class LoRALinear(nn.Module):
    """Add a trainable low-rank update to a frozen attention projection."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.lora_down = nn.Linear(base.in_features, RANK, bias=False)
        self.lora_up = nn.Linear(RANK, base.out_features, bias=False)
        nn.init.zeros_(self.lora_up.weight)
        self.enabled = True

    def forward(self, features):
        original = self.base(features)
        if not self.enabled:
            return original
        return original + (ALPHA / RANK) * self.lora_up(self.lora_down(features))


def words(text):
    return re.findall(r"\w+", text.casefold())


def paragraph_number(document_id):
    return int(document_id.rsplit("_chunk_", 1)[0].rsplit("/", 1)[1])


def evidence_candidates(database, question):
    rows = database.execute(
        "SELECT document_id, text FROM documents WHERE scope_id = ? ORDER BY vector_id",
        (question["question_id"],),
    )
    expected_prefix = f'{question["split"]}/{question["question_id"]}/'
    documents = []
    for document_id, text in rows:
        if document_id.split("/", 1)[1].startswith(expected_prefix):
            documents.append((paragraph_number(document_id), text))
    if not set(question["supporting_indices"]) <= {number for number, _ in documents}:
        raise ValueError(f'Missing labeled evidence for {question["question_id"]}')
    return documents


def training_examples(database, questions, rng):
    examples = []
    for question in questions:
        docs = evidence_candidates(database, question)
        relevant = set(question["supporting_indices"])
        positives = [text for index, text in docs if index in relevant]
        negatives = [text for index, text in docs if index not in relevant]
        query = question["question"]
        terms = set(words(query))
        hard_negative = max(negatives, key=lambda text: len(terms.intersection(words(text))))
        examples.append((query, rng.choice(positives), hard_negative))
    return examples


def logits_for(model, tokenizer, device, queries, documents):
    inputs = tokenizer(queries, documents, padding=True, truncation=True,
                       max_length=MAX_LENGTH, return_tensors="pt").to(device)
    mixed = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" and torch.cuda.is_bf16_supported() else nullcontext()
    with mixed:
        return model(**inputs).logits.reshape(-1).float()


def measures(ranking, relevant):
    ranked_paragraphs = list(dict.fromkeys(ranking))
    hits_5 = len(set(ranked_paragraphs[:5]) & relevant)
    hits_10 = len(set(ranked_paragraphs[:10]) & relevant)
    return (hits_5 / 5, hits_5 / len(relevant), hits_10 / 10, hits_10 / len(relevant),
            hits_5 == len(relevant), hits_10 == len(relevant))


@torch.inference_mode()
def evaluate(model, tokenizer, device, adapters, rows, batch_size):
    comparison = {"frozen": defaultdict(list), "lora": defaultdict(list)}
    model.eval()
    for count, questions in enumerate(batched(rows, 24), start=1):
        pairs = [(question["question"], text) for question, docs in questions for _, text in docs]
        # Similar-length inputs share padding. Both models score exactly the same batches.
        order = sorted(range(len(pairs)), key=lambda idx: len(pairs[idx][1]))
        for name, enabled in (("frozen", False), ("lora", True)):
            for adapter in adapters:
                adapter.enabled = enabled
            scores = [0.0] * len(pairs)
            for group in batched(order, batch_size):
                queries, texts = zip(*(pairs[idx] for idx in group))
                logits = logits_for(model, tokenizer, device, list(queries), list(texts)).tolist()
                for idx, score in zip(group, logits, strict=True):
                    scores[idx] = score
            scores = iter(scores)
            for question, documents in questions:
                ranked = sorted(documents, key=lambda doc: next(scores), reverse=True)
                relevant = set(question["supporting_indices"])
                metrics = measures([index for index, _ in ranked], relevant)
                comparison[name]["all"].append(metrics)
                comparison[name][f'{len(question["decomposition"])}-hop'].append(metrics)
        if count % 10 == 0:
            print(f"Scored {min(count * 24, len(rows))}/{len(rows)} held-out questions", flush=True)
    return comparison


def summarize(comparison):
    summary = {}
    for name, slices in comparison.items():
        summary[name] = {label: {"questions": len(rows), **dict(zip(METRICS, map(mean, zip(*rows))))}
                         for label, rows in slices.items()}
    summary["paired_delta_95_ci"] = {}
    for metric, before, after in zip(METRICS, zip(*comparison["frozen"]["all"]), zip(*comparison["lora"]["all"])):
        delta = [b - a for a, b in zip(before, after, strict=True)]
        midpoint = mean(delta)
        radius = 1.96 * stdev(delta) / sqrt(len(delta)) if len(delta) > 1 else 0
        summary["paired_delta_95_ci"][metric] = [midpoint - radius, midpoint + radius]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("outputs/musique-lora"))
    parser.add_argument("--train-questions", type=int, default=800)
    parser.add_argument("--dev-limit", type=int, help="Smoke test only, default uses all labeled dev questions")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=404)
    args = parser.parse_args()
    if min(args.train_questions, args.batch_size) < 1 or (args.dev_limit is not None and args.dev_limit < 1):
        parser.error("question counts and batch size must be positive")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with (args.processed / "musique_questions.jsonl").open(encoding="utf-8") as file:
        questions = [q for line in file if (q := json.loads(line))["answerable"] and q["supporting_indices"]]
    dev = [q for q in questions if q["split"] == "dev"]
    dev_ids = {q["question_id"] for q in dev}
    dev_texts = {tuple(words(q["question"])) for q in dev}
    train = [q for q in questions if q["split"] == "train" and q["question_id"] not in dev_ids
             and tuple(words(q["question"])) not in dev_texts]
    if not dev or len(train) < args.train_questions:
        raise ValueError("The input does not contain enough separate train and dev questions")
    train = rng.sample(train, args.train_questions)
    held_out = dev if args.dev_limit is None else rng.sample(dev, min(args.dev_limit, len(dev)))
    lookup = (args.processed / "vector_store/musique_full_lookup.db").resolve()
    with closing(sqlite3.connect(lookup.as_uri() + "?mode=ro", uri=True)) as database:
        examples = training_examples(database, train, rng)
        rows = [(q, evidence_candidates(database, q)) for q in held_out]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, local_files_only=True)
    model.requires_grad_(False)
    adapters = []
    for layer in model.bert.encoder.layer:
        attention = layer.attention.self
        for name in ("query", "value"):
            adapter = LoRALinear(getattr(attention, name))
            setattr(attention, name, adapter)
            adapters.append(adapter)
    model.to(device)
    model.train()
    trainable = [param for param in model.parameters() if param.requires_grad]
    print(f"Training {sum(param.numel() for param in trainable):,} LoRA parameters on {device}", flush=True)
    optimizer = torch.optim.AdamW(trainable, lr=0.0003)
    for step, group in enumerate(batched(examples, 12), start=1):
        queries, pos, neg = zip(*group)
        logits = logits_for(model, tokenizer, device, list(queries) * 2, list(pos) + list(neg))
        good, bad = logits.chunk(2)
        loss = F.softplus(bad - good).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 20 == 0:
            print(f"Training step {step}, pairwise loss {loss.item():.4f}", flush=True)
    comparison = evaluate(model, tokenizer, device, adapters, rows, args.batch_size)
    report = summarize(comparison)
    report.update(model=MODEL, revision=model.config._commit_hash, torch=torch.__version__,
                  seed=args.seed, rank=RANK, alpha=ALPHA, max_length=MAX_LENGTH,
                  train_questions=len(train), dev_questions=len(held_out),
                  candidate_set="Known MuSiQue question scope with paragraph deduplication")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    torch.save({name: parameter.detach().cpu() for name, parameter in model.named_parameters()
                if parameter.requires_grad}, args.output / "adapter.pt")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

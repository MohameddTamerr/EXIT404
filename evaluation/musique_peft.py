"""Reproducible FLAN-T5 LoRA experiment for MuSiQue multi-hop QA.

The experiment is isolated from production retrieval and reasoning. It trains
one answer generator on train-split hop and final-answer examples, then
compares frozen and adapted weights on paired development inputs.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
import random
import re
import statistics
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from rank_bm25 import BM25Okapi
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = "google/flan-t5-small"
MODEL_REVISION = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"
MAX_INPUT_TOKENS = 384
MAX_TARGET_TOKENS = 48
SEED = 42
DEFAULT_OUTPUT = ROOT / "outputs" / "musique-peft"
MODEL_CACHE = ROOT / ".venv" / "hf_cache" / "hub"
MODES = {
    "smoke": {"train_questions": 8, "dev_questions": 4, "max_steps": 12},
    "practical": {"train_questions": 96, "dev_questions": 96, "max_steps": 64},
    "full": {"train_questions": 800, "dev_questions": None, "max_steps": None},
}


def load_split(path: Path, split: str, limit: int | None = None, seed: int = SEED) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row.get("split") != split:
                raise ValueError(f"Unexpected split {row.get('split')!r} in {path}")
            if not row.get("answerable") or not row.get("answer"):
                continue
            if len(row.get("question_decomposition", [])) < 2 or not row.get("paragraphs"):
                continue
            rows.append(row)
    if limit is not None:
        if len(rows) < limit:
            raise ValueError(f"Requested {limit} {split} rows but found {len(rows)}")
        rows = random.Random(seed).sample(rows, limit)
    return rows


def resolve_question(question: str, previous_answers: list[str]) -> str:
    """Resolve #1, #2, ... references from generated or training hop answers."""
    def replace(match: re.Match[str]) -> str:
        index = int(match.group(1)) - 1
        return previous_answers[index] if 0 <= index < len(previous_answers) else match.group(0)

    return re.sub(r"#(\d+)", replace, question)


def paragraph_map(row: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(p["idx"]): p for p in row.get("paragraphs", [])}


def paragraph_text(paragraphs: list[dict[str, Any]]) -> str:
    return "\n".join(f"{p.get('title', '')}: {p['paragraph_text']}" for p in paragraphs)


def training_examples(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Build hop-supervision plus final-answer targets from train rows only."""
    examples: list[dict[str, str]] = []
    for row in rows:
        paragraphs = paragraph_map(row)
        previous_answers: list[str] = []
        seen_supports: list[dict[str, Any]] = []
        for hop in row["question_decomposition"]:
            query = resolve_question(str(hop["question"]), previous_answers)
            support_index = int(hop["paragraph_support_idx"])
            support = paragraphs.get(support_index)
            if support is None:
                raise ValueError(f"Missing supporting paragraph {support_index} for {row['id']}")
            if support not in seen_supports:
                seen_supports.append(support)
            examples.append({
                "question_id": str(row["id"]),
                "stage": "hop",
                "question": query,
                "context": paragraph_text(seen_supports[-5:]),
                "answer": str(hop["answer"]),
            })
            previous_answers.append(str(hop["answer"]))
        # The final target is supervised with only the supporting passages in
        # this training row. Development labels never enter this builder.
        supports = [p for p in row["paragraphs"] if p.get("is_supporting")]
        examples.append({
            "question_id": str(row["id"]),
            "stage": "final",
            "question": str(row["question"]),
            "context": paragraph_text(supports[:5]),
            "answer": str(row["answer"]),
        })
    return examples


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_indices(row: dict[str, Any], query: str, top_k: int) -> list[int]:
    paragraphs = row["paragraphs"]
    tokenized = [tokenize_words(p["paragraph_text"]) for p in paragraphs]
    scores = BM25Okapi(tokenized).get_scores(tokenize_words(query))
    ranked = sorted(range(len(paragraphs)), key=lambda i: (-float(scores[i]), i))
    return ranked[: min(top_k, len(ranked))]


def bm25_context(
    row: dict[str, Any],
    query: str | None = None,
    top_k: int = 5,
    *,
    return_indices: bool = False,
) -> str | tuple[str, list[int]]:
    positions = bm25_indices(row, query or str(row["question"]), top_k)
    selected = [row["paragraphs"][i] for i in positions]
    context = paragraph_text(selected)
    indices = [int(p.get("idx", i)) for i, p in zip(positions, selected)]
    return (context, indices) if return_indices else context


def prompt(question: str, context: str) -> str:
    return (
        "Answer the question using only the evidence. If it is not clear, say unknown.\n"
        f"Question: {question}\nEvidence: {context}\nAnswer:"
    )


def new_model(allow_download: bool = False) -> tuple[Any, Any]:
    model_source = MODEL_NAME
    repo_cache = MODEL_CACHE / f"models--{MODEL_NAME.replace('/', '--')}" / "snapshots"
    if repo_cache.is_dir():
        snapshots = sorted(path for path in repo_cache.iterdir() if (path / "config.json").is_file())
        if snapshots:
            model_source = str(snapshots[-1])
    options = {"cache_dir": MODEL_CACHE, "local_files_only": not allow_download}
    if model_source == MODEL_NAME:
        options["revision"] = MODEL_REVISION
    tokenizer = AutoTokenizer.from_pretrained(model_source, **options)
    base = AutoModelForSeq2SeqLM.from_pretrained(model_source, **options)
    return tokenizer, base


def lora_config(seed: int = SEED) -> LoraConfig:
    return LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        target_modules=["q", "v"],
        bias="none",
        init_lora_weights=True,
        use_rslora=False,
        modules_to_save=None,
        inference_mode=False,
    )


def attach_lora(base: Any, seed: int = SEED) -> Any:
    torch.manual_seed(seed)
    # Keep the adapter portable even when loading the base from a local snapshot.
    base.config._name_or_path = MODEL_NAME
    if hasattr(base, "name_or_path"):
        base.name_or_path = MODEL_NAME
    model = get_peft_model(base, lora_config(seed))
    return model


def encode_batch(tokenizer: Any, examples: list[dict[str, str]], device: torch.device) -> dict[str, Any]:
    sources = [prompt(ex["question"], ex["context"]) for ex in examples]
    targets = [ex["answer"] for ex in examples]
    encoded = tokenizer(sources, return_tensors="pt", padding=True, truncation=True, max_length=MAX_INPUT_TOKENS)
    target_batch = tokenizer(text_target=targets, return_tensors="pt", padding=True, truncation=True, max_length=MAX_TARGET_TOKENS)
    labels = target_batch["input_ids"]
    labels[labels == tokenizer.pad_token_id] = -100
    return {"input_ids": encoded["input_ids"].to(device), "attention_mask": encoded["attention_mask"].to(device), "labels": labels.to(device)}


def train_model(
    model: Any,
    tokenizer: Any,
    examples: list[dict[str, str]],
    device: torch.device,
    *,
    batch_size: int,
    gradient_accumulation: int,
    max_steps: int | None,
    seed: int,
) -> dict[str, Any]:
    random.Random(seed).shuffle(examples)
    batches = [examples[i : i + batch_size] for i in range(0, len(examples), batch_size)]
    groups = [batches[i : i + gradient_accumulation] for i in range(0, len(batches), gradient_accumulation)]
    if max_steps is not None:
        groups = groups[:max_steps]
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3)
    model.train()
    losses: list[float] = []
    step_losses: list[float] = []
    for group in groups:
        optimizer.zero_grad(set_to_none=True)
        current_losses = []
        for batch in group:
            encoded = encode_batch(tokenizer, batch, device)
            loss = model(**encoded).loss
            current_losses.append(float(loss.detach().cpu()))
            (loss / len(group)).backward()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
        optimizer.step()
        losses.extend(current_losses)
        step_losses.append(sum(current_losses) / len(current_losses))
    model.eval()
    seen = sum(len(batch) for group in groups for batch in group)
    return {
        "losses": losses,
        "step_losses": step_losses,
        "optimizer_steps": len(step_losses),
        "microbatches": len(losses),
        "examples_seen": seen,
    }


def generate(
    model: Any,
    tokenizer: Any,
    question: str,
    context: str,
    device: torch.device,
    *,
    return_latency: bool = False,
) -> str | tuple[str, float]:
    encoded = tokenizer(prompt(question, context), return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS).to(device)
    started = time.perf_counter()
    with torch.inference_mode():
        tokens = model.generate(**encoded, do_sample=False, num_beams=1, max_new_tokens=MAX_TARGET_TOKENS)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latency = time.perf_counter() - started
    prediction = tokenizer.decode(tokens[0], skip_special_tokens=True).strip()
    return (prediction, latency) if return_latency else prediction


def normalize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def answer_scores(prediction: str, references: list[str] | str) -> dict[str, float]:
    if isinstance(references, str):
        references = [references]
    references = [str(ref) for ref in references if str(ref).strip()] or [""]
    pred_tokens = normalize(prediction)
    candidates = []
    for reference in references:
        gold_tokens = normalize(reference)
        common = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
        precision = common / len(pred_tokens) if pred_tokens else 0.0
        recall = common / len(gold_tokens) if gold_tokens else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        em = float(" ".join(pred_tokens) == " ".join(gold_tokens))
        candidates.append({"em": em, "precision": precision, "recall": recall, "f1": f1})
    return max(candidates, key=lambda metric: (metric["f1"], metric["em"]))


def score(prediction: str, reference: str) -> dict[str, float]:
    """Single-reference token precision/recall/F1 and normalized exact match."""
    return answer_scores(prediction, reference)


def references_for(row: dict[str, Any], hop_index: int | None = None) -> list[str]:
    if hop_index is not None:
        hop = row["question_decomposition"][hop_index]
        return [str(hop["answer"])]
    aliases = row.get("answer_aliases") or []
    return list(dict.fromkeys([str(row["answer"]), *[str(a) for a in aliases]]))


def support_indices(row: dict[str, Any]) -> set[int]:
    return {int(p["idx"]) for p in row["paragraphs"] if p.get("is_supporting")}


def retrieval_scores(row: dict[str, Any], retrieved: list[int]) -> dict[str, float]:
    support = support_indices(row)
    retrieved5 = set(retrieved[:5])
    retrieved10 = set(retrieved[:10])
    return {
        "precision_at_5": len(support & retrieved5) / 5,
        "recall_at_5": len(support & retrieved5) / len(support) if support else 0.0,
        "recall_at_10": len(support & retrieved10) / len(support) if support else 0.0,
        "complete_support_coverage": float(bool(support) and support <= retrieved10),
    }


def union_retrieval_scores(row: dict[str, Any], retrieved: set[int]) -> dict[str, float]:
    support = support_indices(row)
    return {
        "union_support_recall": len(support & retrieved) / len(support) if support else 0.0,
        "union_complete_support_coverage": float(bool(support) and support <= retrieved),
    }


def evaluate_model(model: Any, tokenizer: Any, rows: list[dict[str, Any]], device: torch.device, stage: str) -> dict[str, Any]:
    """Stage A uses one paired evidence snapshot; Stage B retrieves per hop."""
    if stage not in {"controlled", "end_to_end"}:
        raise ValueError("stage must be controlled or end_to_end")
    per_question = []
    final_direct_latencies: list[float] = []
    hop_latencies: list[float] = []
    chain_latencies: list[float] = []
    retrieval_rows: list[dict[str, float]] = []
    for row in rows:
        fixed_context, fixed_indices = bm25_context(row, str(row["question"]), 10, return_indices=True)
        previous_answers: list[str] = []
        hop_predictions: list[dict[str, Any]] = []
        union_retrieved: set[int] = set()
        for hop_index, hop in enumerate(row["question_decomposition"]):
            query = resolve_question(str(hop["question"]), previous_answers)
            if stage == "controlled":
                context, retrieved = fixed_context, fixed_indices
            else:
                context, retrieved = bm25_context(row, query, 10, return_indices=True)
            prediction, latency = generate(model, tokenizer, query, context, device, return_latency=True)
            scores = answer_scores(prediction, references_for(row, hop_index))
            hop_predictions.append({"prediction": prediction, "scores": scores, "latency_seconds": latency})
            previous_answers.append(prediction)
            hop_latencies.append(latency)
            union_retrieved.update(retrieved)
            retrieval_rows.append(retrieval_scores(row, retrieved))

        final_prediction, final_latency = generate(model, tokenizer, str(row["question"]), fixed_context, device, return_latency=True)
        final_direct_latencies.append(final_latency)
        final_scores = answer_scores(final_prediction, references_for(row))
        sequential_prediction = hop_predictions[-1]["prediction"]
        sequential_scores = answer_scores(sequential_prediction, references_for(row))
        hop_ems = [int(item["scores"]["em"]) for item in hop_predictions]
        chain_latency = sum(item["latency_seconds"] for item in hop_predictions)
        chain_latencies.append(chain_latency)
        per_question.append({
            "id": str(row["id"]),
            "question": str(row["question"]),
            "hop_count": len(hop_predictions),
            "final_direct_prediction": final_prediction,
            "final_direct": final_scores,
            "sequential_prediction": sequential_prediction,
            "sequential_final": sequential_scores,
            "hop_em": hop_ems,
            "all_hops_correct": int(all(hop_ems)),
            "two_hop_both_correct": int(len(hop_ems) == 2 and all(hop_ems)),
            "mean_hop_latency_seconds": statistics.mean(item["latency_seconds"] for item in hop_predictions),
            "multi_hop_chain_latency_seconds": chain_latency,
            "retrieval": union_retrieval_scores(row, union_retrieved),
        })
    metrics = aggregate_metrics(per_question, retrieval_rows)
    metrics["mean_final_direct_latency_seconds"] = statistics.mean(final_direct_latencies) if final_direct_latencies else 0.0
    metrics["median_final_direct_latency_seconds"] = statistics.median(final_direct_latencies) if final_direct_latencies else 0.0
    metrics["mean_hop_latency_seconds"] = statistics.mean(hop_latencies) if hop_latencies else 0.0
    metrics["median_hop_latency_seconds"] = statistics.median(hop_latencies) if hop_latencies else 0.0
    metrics["mean_multi_hop_chain_latency_seconds"] = statistics.mean(chain_latencies) if chain_latencies else 0.0
    metrics["median_multi_hop_chain_latency_seconds"] = statistics.median(chain_latencies) if chain_latencies else 0.0
    return {"metrics": metrics, "per_question": per_question}


def aggregate_metrics(per_question: list[dict[str, Any]], retrieval_rows: list[dict[str, float]]) -> dict[str, float]:
    count = len(per_question)
    if not count:
        return {}
    result: dict[str, float] = {"questions": float(count)}
    for prefix, key in (("final_direct", "final_direct"), ("sequential_final", "sequential_final")):
        for metric in ("em", "precision", "recall", "f1"):
            result[f"{prefix}_{metric}"] = statistics.mean(row[key][metric] for row in per_question)
    result["hop1_em"] = statistics.mean(row["hop_em"][0] for row in per_question)
    result["hop2_em"] = statistics.mean(row["hop_em"][1] for row in per_question)
    two_hop = [row for row in per_question if row["hop_count"] == 2]
    result["two_hop_both_correct"] = statistics.mean(row["two_hop_both_correct"] for row in two_hop) if two_hop else 0.0
    result["all_hops_correct"] = statistics.mean(row["all_hops_correct"] for row in per_question)
    result["completion_rate"] = statistics.mean(bool(row["final_direct_prediction"].strip()) for row in per_question)
    for key in ("precision_at_5", "recall_at_5", "recall_at_10", "complete_support_coverage"):
        result[key] = statistics.mean(row[key] for row in retrieval_rows) if retrieval_rows else 0.0
    return result


def save_per_question(
    path: Path,
    controlled_frozen: dict[str, Any],
    controlled_peft: dict[str, Any],
    e2e_frozen: dict[str, Any],
    e2e_peft: dict[str, Any],
) -> None:
    maps = [
        {row["id"]: row for row in result["per_question"]}
        for result in (controlled_frozen, controlled_peft, e2e_frozen, e2e_peft)
    ]
    with path.open("w", encoding="utf-8") as out:
        for qid in sorted(maps[3]):
            frozen_controlled, peft_controlled, frozen_e2e, peft_e2e = (mapping[qid] for mapping in maps)
            out.write(json.dumps({
                "id": qid,
                "question": peft_e2e["question"],
                "controlled_frozen_em": frozen_controlled["final_direct"]["em"],
                "controlled_peft_em": peft_controlled["final_direct"]["em"],
                "controlled_em_delta": peft_controlled["final_direct"]["em"] - frozen_controlled["final_direct"]["em"],
                "end_to_end_frozen_em": frozen_e2e["sequential_final"]["em"],
                "end_to_end_peft_em": peft_e2e["sequential_final"]["em"],
                "end_to_end_em_delta": peft_e2e["sequential_final"]["em"] - frozen_e2e["sequential_final"]["em"],
                "frozen_end_to_end_f1": frozen_e2e["sequential_final"]["f1"],
                "peft_end_to_end_f1": peft_e2e["sequential_final"]["f1"],
                "frozen_hop_em": frozen_e2e["hop_em"],
                "peft_hop_em": peft_e2e["hop_em"],
                "peft_retrieval": peft_e2e["retrieval"],
            }, ensure_ascii=False) + "\n")


def run_experiment(
    mode: str = "smoke",
    processed_dir: Path | None = None,
    output_dir: Path | None = None,
    *,
    seed: int = SEED,
    batch_size: int | None = None,
    gradient_accumulation: int | None = None,
    allow_download: bool = False,
) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    if not allow_download:
        os.environ["HF_HUB_OFFLINE"] = "1"
    settings = MODES[mode]
    processed_dir = processed_dir or ROOT / "data" / "processed"
    output_dir = output_dir or DEFAULT_OUTPUT / mode
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    train_rows = load_split(processed_dir / "musique_train.jsonl", "train", settings["train_questions"], seed)
    dev_rows = load_split(processed_dir / "musique_dev.jsonl", "dev", settings["dev_questions"], seed + 1)
    train_ids = {row["id"] for row in train_rows}
    dev_ids = {row["id"] for row in dev_rows}
    if train_ids & dev_ids:
        raise ValueError("Train/dev question IDs overlap")
    examples = training_examples(train_rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if batch_size is None:
        batch_size = 4 if device.type == "cuda" else 1
    if gradient_accumulation is None:
        gradient_accumulation = 2 if device.type == "cuda" else 4

    started = time.perf_counter()
    tokenizer, frozen = new_model(allow_download=allow_download)
    frozen.to(device).eval()
    controlled_frozen = evaluate_model(frozen, tokenizer, dev_rows, device, "controlled")
    e2e_frozen = evaluate_model(frozen, tokenizer, dev_rows, device, "end_to_end")
    del frozen
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tokenizer, base = new_model(allow_download=allow_download)
    model = attach_lora(base, seed).to(device)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    training_started = time.perf_counter()
    training = train_model(
        model,
        tokenizer,
        examples,
        device,
        batch_size=batch_size,
        gradient_accumulation=gradient_accumulation,
        max_steps=settings["max_steps"],
        seed=seed,
    )
    training_seconds = time.perf_counter() - training_started
    controlled_peft = evaluate_model(model, tokenizer, dev_rows, device, "controlled")
    e2e_peft = evaluate_model(model, tokenizer, dev_rows, device, "end_to_end")

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True, save_embedding_layers=False)
    model.get_base_model().config.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    check_question = dev_rows[0]
    check_context = bm25_context(check_question, str(check_question["question"]), 10)
    before_reload = generate(model, tokenizer, str(check_question["question"]), check_context, device)
    _, reload_base = new_model(allow_download=allow_download)
    reload_base = reload_base.to(device)
    reloaded = PeftModel.from_pretrained(reload_base, output_dir).eval()
    after_reload = generate(reloaded, tokenizer, str(check_question["question"]), check_context, device)
    reload_match = before_reload == after_reload
    if not reload_match:
        raise AssertionError("PEFT adapter reload changed deterministic inference")

    mode_pairs = {
        "controlled": (controlled_frozen, controlled_peft),
        "end_to_end": (e2e_frozen, e2e_peft),
    }
    comparison = {}
    for stage, (frozen_result, peft_result) in mode_pairs.items():
        comparison[stage] = {
            "frozen": frozen_result["metrics"],
            "peft": peft_result["metrics"],
            "delta_peft_minus_frozen": {
                key: peft_result["metrics"][key] - value
                for key, value in frozen_result["metrics"].items()
                if key in peft_result["metrics"]
            },
        }
    result = {
        "mode": mode,
        "seed": seed,
        "model": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "peft_task_type": "SEQ_2_SEQ_LM",
        "lora": {"r": 4, "alpha": 8, "dropout": 0.05, "target_modules": ["q", "v"]},
        "device": str(device),
        "train_questions_selected": len(train_rows),
        "dev_questions_evaluated": len(dev_rows),
        "train_ids_sha256": __import__("hashlib").sha256("\n".join(sorted(train_ids)).encode()).hexdigest(),
        "dev_ids_sha256": __import__("hashlib").sha256("\n".join(sorted(dev_ids)).encode()).hexdigest(),
        "training_examples_prepared": len(examples),
        "optimization_steps": training["optimizer_steps"],
        "microbatches": training["microbatches"],
        "training_examples_seen": training["examples_seen"],
        "batch_size": batch_size,
        "gradient_accumulation": gradient_accumulation,
        "training_loss_first": training["losses"][0] if training["losses"] else None,
        "training_loss_last": training["losses"][-1] if training["losses"] else None,
        "training_loss_mean": statistics.mean(training["losses"]) if training["losses"] else None,
        "optimizer_step_loss_first": training["step_losses"][0] if training["step_losses"] else None,
        "optimizer_step_loss_last": training["step_losses"][-1] if training["step_losses"] else None,
        "trainable_parameters": trainable,
        "training_seconds": round(training_seconds, 2),
        "total_seconds": round(time.perf_counter() - started, 2),
        "adapter_reload_match": reload_match,
        "adapter_dir": str(output_dir),
        "evaluation_protocol": {
            "controlled": "Frozen and adapted models use the same BM25 top-10 paragraph snapshot per question; hop inputs use each model's own generated intermediate answer.",
            "end_to_end": "Each model resolves hop references from its own predictions and independently retrieves top-10 evidence per hop using BM25.",
            "primary_task": "Answer generation; retrieval metrics are reported separately.",
            "dev_labels_used_in_inputs": False,
        },
        "comparison": comparison,
        "interpretation": "Smoke mode validates the pipeline only." if mode == "smoke" else "Measured subset; not the full 800/2417 experiment." if mode == "practical" else "Full 800-train/2417-dev evaluation.",
    }
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "training_losses.json").write_text(json.dumps(training["losses"], indent=2) + "\n", encoding="utf-8")
    (output_dir / "training_step_losses.json").write_text(json.dumps(training["step_losses"], indent=2) + "\n", encoding="utf-8")
    save_per_question(
        output_dir / "per_question.jsonl",
        controlled_frozen,
        controlled_peft,
        e2e_frozen,
        e2e_peft,
    )
    with (output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["stage", "metric", "frozen", "peft", "delta_peft_minus_frozen"])
        for stage, values in comparison.items():
            for key, frozen_value in values["frozen"].items():
                writer.writerow([stage, key, frozen_value, values["peft"][key], values["delta_peft_minus_frozen"][key]])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(MODES), default="smoke")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--gradient-accumulation", type=int)
    parser.add_argument("--allow-download", action="store_true", help="download FLAN-T5-Small if it is not cached locally")
    args = parser.parse_args()
    print(json.dumps(run_experiment(
        args.mode,
        output_dir=args.output_dir,
        seed=args.seed,
        batch_size=args.batch_size,
        gradient_accumulation=args.gradient_accumulation,
        allow_download=args.allow_download,
    ), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

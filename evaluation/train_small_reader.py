# A bounded training pilot on the last FLAN-T5-Small decoder block.

from hashlib import sha256
from pathlib import Path
import random
import sqlite3
from time import perf_counter, process_time

import psutil
from safetensors.torch import save_file
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from evaluation.accuracy_benchmark import stamp
from evaluation.accuracy_methods import PROMPT, SMALL, grounded
from evaluation.accuracy_protocol import DB, RESULTS, SEED
from evaluation.research_benchmark import write_json
from evaluation.research_metrics import paragraph_number
from evaluation.train_answer_ranker import training_questions


MAX_STEPS = 24
BATCH_SIZE = 3
MAX_CPU_SECONDS = 240


def training_examples():
    examples = []
    with sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True) as db:
        for question in training_questions()[:36]:
            scope = question["question_id"]
            docs = db.execute("SELECT document_id, text FROM documents WHERE scope_id = ?", (scope,)).fetchall()
            first, second = question["decomposition"]
            queries = [first["question"], second["question"].replace("#1", first["answer"])]
            for query, hop in zip(queries, (first, second), strict=True):
                for doc_id, text in docs:
                    if paragraph_number(doc_id) == hop["paragraph_support_idx"] and grounded(hop["answer"], text):
                        examples.append({
                            "scope": scope, "document": doc_id,
                            "prompt": PROMPT.format(question=query, content=text),
                            "answer": hop["answer"]
                        })
                        break
    random.Random(SEED).shuffle(examples)
    return examples


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(SMALL)
    model = AutoModelForSeq2SeqLM.from_pretrained(SMALL)
    model.requires_grad_(False)
    model.decoder.block[-1].requires_grad_(True)
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    optimizer = torch.optim.AdamW(trainable.values(), lr=0.00008)
    examples = training_examples()
    model.train()
    process = psutil.Process()
    losses = []
    wall_start = perf_counter()
    cpu_start = process_time()
    peak = process.memory_info().rss
    for i in range(0, min(len(examples), MAX_STEPS * BATCH_SIZE), BATCH_SIZE):
        if process_time() - cpu_start >= MAX_CPU_SECONDS:
            break
        batch = examples[i:i + BATCH_SIZE]
        inputs = tokenizer([row["prompt"] for row in batch], padding=True, truncation=True,
                           max_length=384, return_tensors="pt")
        outputs = tokenizer(text_target=[row["answer"] for row in batch], padding=True,
                            truncation=True, max_length=32, return_tensors="pt").input_ids
        outputs[outputs == tokenizer.pad_token_id] = -100
        optimizer.zero_grad(set_to_none=True)
        loss = model(**inputs, labels=outputs).loss
        loss.backward()
        optimizer.step()
        losses.append(round(float(loss.detach()), 5))
        peak = max(peak, process.memory_info().rss)
        if len(losses) in (1, 6, 12, 18, 24):
            print("Step", len(losses), "loss", losses[-1],
                  "CPU seconds", round(process_time() - cpu_start, 1), flush=True)

    trained = examples[:len(losses) * BATCH_SIZE]
    weights = RESULTS / "decoder_pilot.safetensors"
    save_file({name: param.detach().contiguous() for name, param in trainable.items()}, weights)
    result = {
        "checkpoint": SMALL, "trainable_parameters": sum(param.numel() for param in trainable.values()),
        "steps": len(losses), "examples_seen": len(trained), "batch_size": BATCH_SIZE,
        "cpu_seconds": round(process_time() - cpu_start, 3),
        "wall_seconds": round(perf_counter() - wall_start, 3),
        "sampled_peak_rss_mib": round(peak / 1024**2),
        "training_scope_ids": sorted({row["scope"] for row in trained}),
        "training_documents": [row["document"] for row in trained],
        "loss": losses, "weights_sha256": sha256(weights.read_bytes()).hexdigest(),
        "trainer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), **stamp()
    }
    write_json(RESULTS / "decoder_pilot.json", result)
    print(result)


if __name__ == "__main__":
    main()

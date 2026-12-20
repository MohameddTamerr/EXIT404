# MuSiQue Hugging Face PEFT experiment

## Run scope

This is an official Hugging Face PEFT LoRA answer-generation experiment using `google/flan-t5-small` at revision `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab`, `TaskType.SEQ_2_SEQ_LM`, rank 4, alpha 8, dropout 0.05, and `q`/`v` target modules. It is isolated from production retrieval and reasoning.

The practical run used seed 42, CPU PyTorch 2.15.0, 96 selected MuSiQue train questions, 96 different dev questions, and 64 optimizer steps. The 96 train questions produced 310 hop/final supervised examples; 256 examples were consumed before the 64-step cap. No dev answers were used as model inputs or training targets. The dataset files contain 19,938 train rows and 2,417 dev rows.

The selected train and dev question ID hashes are `9c46e363643bc74a809802ade9aed03305c7db6883b5c0342c32e2a9f2d86a9e` and `3c7493361221bbeb0b45b88fef040bc77f3aa7bfdec372ebe2cc5db41e986039`, respectively.

The adapter has 172,032 trainable parameters. Training took 157.83 seconds; the complete paired evaluation, training, save, and reload took 570.55 seconds. Adapter reload produced exactly the same deterministic answer. Files are saved under the ignored local path `outputs/musique-peft/practical/`.

## Controlled answer generation

Frozen and adapted models receive the same BM25 top-10 evidence snapshot per dev question. Hop questions are resolved using each model's generated prior answers. The direct final-answer row is a separate generation call with the original question and the shared evidence snapshot.

| Metric | Frozen FLAN-T5 | PEFT FLAN-T5 |
|---|---:|---:|
| Direct final Exact Match | 0.0625 | 0.0938 |
| Hop 1 Exact Match | 0.0938 | 0.2604 |
| Hop 2 Exact Match | 0.0729 | 0.1042 |
| Both hops correct (2-hop rows) | 0.0000 | 0.0392 |
| Direct answer token Precision | 0.1197 | 0.1701 |
| Direct answer token Recall | 0.1232 | 0.1580 |
| Direct answer token F1 | 0.1174 | 0.1602 |
| Completion rate | 1.0000 | 0.9896 |
| Mean direct generation latency (s) | 0.2476 | 0.2526 |
| Median direct generation latency (s) | 0.2351 | 0.2463 |

## End-to-end sequential multi-hop

Each model resolves the next hop from its own output and independently retrieves top-10 paragraphs with BM25 for that hop. Retrieval metrics below are average per-hop diagnostics; they are separate from answer scores.

| Metric | Frozen FLAN-T5 | PEFT FLAN-T5 |
|---|---:|---:|
| Final sequential Exact Match | 0.0625 | 0.2083 |
| Hop 1 Exact Match | 0.2188 | 0.3750 |
| Hop 2 Exact Match | 0.0833 | 0.1979 |
| Both hops correct (2-hop rows) | 0.0196 | 0.1176 |
| Final answer token Precision | 0.1125 | 0.2861 |
| Final answer token Recall | 0.1361 | 0.2713 |
| Final answer token F1 | 0.1122 | 0.2730 |
| Completion rate | 1.0000 | 0.9896 |
| Mean per-hop generation latency (s) | 0.3331 | 0.2593 |
| Median per-hop generation latency (s) | 0.2524 | 0.2435 |
| Retrieval Precision@5 | 0.2024 | 0.2222 |
| Retrieval Recall@5 | 0.3836 | 0.4177 |
| Retrieval Recall@10 | 0.5182 | 0.5711 |
| Complete support coverage@10 | 0.1548 | 0.2024 |

The end-to-end EM and F1 differences are +0.1458 and +0.1608 on this sampled cohort. Per-question comparison found 16 improved, 2 regressed, and 78 unchanged end-to-end EM cases; controlled direct EM had 4 improved, 1 regressed, and 91 unchanged. The sampled result suggests the adapter improved this run, especially on hop 1 and sequential completion. It is not a full-dataset or held-out test conclusion.

The 64-step training loss was noisy: mean microbatch loss 1.5386, first microbatch 1.0392, last microbatch 0.5699; mean optimizer-step loss averaged 1.8208 over the first eight steps and 1.5422 over the last eight. The final optimizer-step average (1.5791) was higher than the first (1.2396), so the full step curve should be reviewed rather than claiming monotonic convergence. Curves are in `training_losses.json` and `training_step_losses.json` beside the adapter.

## Reproduction

The base model is cached locally for offline runs. Use `--allow-download` on a machine that needs to fetch it.

```powershell
.venv\Scripts\python.exe -m evaluation.musique_peft --mode smoke
.venv\Scripts\python.exe -m evaluation.musique_peft --mode practical
.venv\Scripts\python.exe -m evaluation.musique_peft --mode full
```

Smoke is a pipeline check (8 train questions, 4 dev questions). Practical is the measured subset reported above (96/96, max 64 steps). Full mode selects 800 train questions and all 2,417 dev questions and writes the adapter to `outputs/musique-peft/full/`; it was not run here. The full command may take substantially longer on CPU. CUDA is unavailable in this environment.

The historical custom MiniLM cross-encoder LoRA reranker remains documented separately in Notebook 15 and is not included in the tables above.

## Validation

- PEFT-specific tests: **5 passed** (configuration, train-example construction, retrieval/input separation, answer metrics, and deterministic adapter save/reload).
- Notebook 15: all 7 code cells executed with the saved practical artifacts, without retraining; its report and adapter reload were verified.
- Notebook 10: the guarded PEFT adapter handoff cell loaded the practical adapter and generated a sample answer. The clean-checkout skip path is documented for missing artifacts.
- The final helper smoke mode also passed with save/reload verification (8 train questions, 4 dev questions, 7 optimizer steps).
- The full project suite passed **91 tests**; the focused PEFT suite passed **5 tests**.

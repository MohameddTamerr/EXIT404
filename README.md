# EXIT404

> The exit is not found. Yet.

## Project Overview

EXIT404 is an interactive Agentic RAG-powered escape room that combines
natural language processing, multi-hop reasoning, adaptive puzzle-solving,
self-correction, and human-AI collaboration.

[Project report (Word)](docs/EXIT404%20Project%20Report.docx) covers the eight
rooms, the RAG architecture, and the evaluation results.

## Core Features

- Semantic retrieval and vector databases
- Traditional RAG and Agentic RAG
- LangChain and LangGraph orchestration
- Intent classification and conditional routing
- Iterative feedback and self-correction
- Human-in-the-loop and checkpointing
- Adaptive hint generation
- Interactive game environments
- Experimental evaluation and benchmarking

## Candidate Datasets

- EscapeBench
- AgentEscapeBench
- MuSiQue
- VisEscape (Optional)

Dataset integration is subject to license verification
and compatibility assessment.

## Team Members

| Member | Responsibility |
|--------|----------------|
| Mohamed | Data Engineering & Retrieval |
| Farida | Agentic RAG & LangGraph |
| Menna | AI Reasoning & Self-Correction |
| Ramy | Game Engine & Human-in-the-Loop |
| Marwan | Application Engineering & Benchmarking |

## Project Structure

    EXIT404/
    ├── backend/
    │   ├── ingestion/
    │   ├── retrieval/
    │   ├── graph/
    │   ├── reasoning/
    │   ├── game_engine/
    │   ├── prompts/
    │   └── api/
    ├── data/
    ├── notebooks/
    ├── frontend/
    ├── evaluation/
    ├── tests/
    ├── docs/
    └── assets/

## Development Workflow

Each team member works on a dedicated feature branch.
Changes are integrated into the main branch through pull requests.

## Run the app with notebook data

1. Put the three datasets under `data/raw/` and run notebooks 04–06 to prepare
   the documents and the MuSiQue lookup.
2. With the project's Python environment active, start
   `python -m uvicorn app.main:app --port 8000`.
3. Open a room and select **Agent → Notebook data** to search the real evidence
   from a selected question or scenario. Game hints use the room's opened clues.

Notebook 06b verifies the local app integration. Notebooks 07 and 08 are
standalone RAG demos with their own sample documents. Their local retrieval and
graph checks run without credentials. Live calls use the app's chat provider
settings from `.env`; configure a provider key to enable them. Open either
notebook in Jupyter using the project's Python environment and select **Run
All**. Notebook 07 also loads the MiniLM embedding model used in notebook 06.

Notebook dependencies and the single project kernel setup are documented in
[`docs/notebook-setup.md`](docs/notebook-setup.md).

Notebook 13 measures the app's BM25 ranker. On 2,417 labeled MuSiQue development
questions with the correct candidate scope supplied, it measured 22.81%
precision@5 and 44.16% recall@5. That supports evidence browsing, with
substantial evidence still missed for automatic multi-hop answers.

Notebook 15 and `evaluation/musique_peft.py` implement official Hugging Face
PEFT LoRA for FLAN-T5-Small answer generation. Notebook 15 defaults to loading
the saved practical adapter without retraining. The practical run selected 96
train and 96 separate dev questions; it is a sampled experiment, not a full
development evaluation. Set `RUN_EXPERIMENT = True` for a notebook run, or use
`python -m evaluation.musique_peft --mode smoke` to check adapter
save/reload/inference on a small subset. Full mode uses 800 train questions and
all 2,417 dev questions, with CUDA recommended. Adapters and metrics are saved
under the ignored `outputs/musique-peft/` directory; attach the practical
result archive described in [`docs/submission-artifacts.md`](docs/submission-artifacts.md)
to make the measured adapter available with the submission. The old custom
cross-encoder LoRA reranker results are retained as historical results in
Notebook 15; the app's live ranker remains BM25.

## Held-out retrieval evaluation

`python evaluation/retrieval_enhancement.py` runs a reproducible ablation with
hybrid weights tuned only on an 800-question stratified sample of MuSiQue train
and a single evaluation pass on all 2,417 labeled development questions
(paired 95% bootstrap CIs, per-hop breakdown). The generated report is
`results/retrieval_enhancement/REPORT.md`.

| Method (dev, n=2,417) | P@5 | R@5 | All-evidence@5 | All-evidence@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| BM25 (legacy default) | 0.228 | 0.442 | 0.122 | 0.298 | 0.491 |
| Semantic (MiniLM, notebook 06) | 0.315 | 0.614 | 0.275 | 0.535 | 0.678 |
| Semantic (BGE-small) | 0.332 | 0.648 | 0.326 | 0.594 | 0.710 |
| Hybrid RRF 1:1 | 0.294 | 0.573 | 0.236 | 0.503 | 0.637 |
| Hybrid RRF tuned 4:0.25 | 0.332 | 0.648 | 0.326 | 0.594 | 0.710 |
| Semantic + MiniLM rerank | 0.313 | 0.612 | 0.263 | 0.446 | 0.676 |

BGE-small improves P@5 by +0.104 [+0.098, +0.111] and R@5 by +0.207
[+0.195, +0.221] over legacy BM25, and beats MiniLM semantic retrieval by
+0.016 P@5 / +0.035 R@5 (CIs exclude zero). Equal-weight hybrid RRF hurts
because BM25 is much weaker; the tune-selected weights give BM25 almost no
weight, so weighted hybrid reduces to BGE semantic alone. The pointwise MiniLM
cross-encoder improves MRR@10 (0.837 vs 0.819) but loses all-evidence@10
(0.446 vs 0.594) by demoting second-hop evidence; it is not recommended for
multi-hop coverage. The API search endpoint accepts an optional `ranker`
(`bm25`, `semantic`, `hybrid`, `semantic_rerank`, `hybrid_rerank`,
`multiquery`, `multiquery_rerank`, `iterative_multiquery`), with `bm25` kept
as the default for the UI and existing callers.

### Multi-hop improvement study

`python evaluation/multihop_improvement.py` tunes only on a deterministic
hop-balanced sample of 900 MuSiQue train questions (300 each of 2-, 3- and
4-hop, seed 404, dev duplicate texts/ids excluded), freezes the configuration,
and evaluates once on all 2,417 labeled dev questions. The selection objective
is All-Evidence@5 + All-Evidence@10. Full tables, confidence intervals and
CSVs are in `results/multihop_improvement/REPORT.md`.

| Method (dev, n=2,417) | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 (legacy default) | 0.228 | 0.442 | 0.122 | 0.298 | 0.591 | 0.491 |
| Semantic (MiniLM, notebook 06) | 0.315 | 0.614 | 0.275 | 0.535 | 0.802 | 0.678 |
| Semantic (BGE-small, paragraph baseline) | 0.332 | 0.648 | 0.326 | 0.594 | 0.819 | 0.710 |
| Hybrid RRF (train-tuned 4:0.25) | 0.332 | 0.648 | 0.326 | 0.594 | 0.819 | 0.710 |
| **Multi-query (train-selected)** | **0.367** | **0.720** | **0.475** | **0.704** | 0.815 | **0.755** |
| Semantic + pointwise rerank (rejected) | 0.313 | 0.612 | 0.263 | 0.446 | 0.837 | 0.676 |
| Multi-query + pointwise rerank (rejected) | 0.313 | 0.612 | 0.263 | 0.446 | 0.837 | 0.676 |

- **Selected configuration:** parent-paragraph encoding (no chunking gain);
  original question + entity-only variant + natural-question bridge query that
  appends capitalised entity phrases extracted from the top retrieved paragraph
  (pseudo-relevance feedback, no gold evidence), max fusion, bridge weight 1.25.
- **Gain over BGE-small semantic:** P@5 +0.035 [+0.030, +0.041], R@5 +0.071
  [+0.062, +0.081], All@5 +0.149 [+0.132, +0.167], All@10 +0.110
  [+0.093, +0.127], nDCG@10 +0.045 [+0.040, +0.051]; MRR@10 moves slightly
  down by -0.004 [-0.008, -0.001].
- **Per-hop All@5 / All@10 (BGE → multi-query):** 2-hop 0.484/0.735 →
  0.665/0.827; 3-hop 0.209/0.513 → 0.329/0.636; 4-hop 0.054/0.311 →
  0.158/0.452. Full per-hop P@5/R@5/MRR/nDCG tables are in the report.
- **Chunking ablation (train):** `paragraph` beat `chunk_max` and
  `paragraph+chunk_max` on the selection objective; `paragraph` was retained.
- **Reranking rejected:** pointwise MiniLM cross-encoding raised MRR@10 over
  BGE (0.837 vs 0.819) but cut All@5 to 0.263 and All@10 to 0.446. On train,
  complementary diversity-aware reranking, pointwise reranking and RRF fusion
  all reduced All@5 and/or All@10 versus multi-query (best rerank: All@5 0.308,
  All@10 0.560 vs 0.346/0.574), so all were rejected. `multiquery_rerank`
  remains an optional experimental API ranker and is not recommended.
- **Latency (dev sample, warmed caches):** BGE 15.1 ms mean / 29.3 ms p95;
  multi-query 39.8 ms / 80.6 ms (2.64x); rejected rerank 92.9 ms / 157.4 ms
  (6.15x). RSS after loading models and dev vectors was 3.24 GiB; dev
  paragraph vectors were 70.8 MiB and chunk vectors 76.2 MiB (ablation cache).
  Cold model load was 12.5 s for the embedder and 0.08 s for the reranker.

The API exposes the selected configuration through `ranker="multiquery"`;
all existing rankers and the `bm25` default remain unchanged.

### Iterative multi-query study (train-only tuning and validation)

`python evaluation/iterative_multiquery.py` tests an optional
`ranker="iterative_multiquery"` that starts from the frozen `multiquery`
ranking, extracts question-aware novel bridge entities from top retrieved
paragraphs, encodes targeted dense follow-up queries for up to two iterations,
and max-fuses their scores into the unique parent paragraphs. It uses no gold
evidence, no LLM query generation and no new model weights.

All tuning and validation use MuSiQue **train** only. Tuning split: 900
questions (300 each of 2/3/4-hop, seed 404). Validation split: 900 disjoint
questions (same hop balance, seed 405). Exact and Jaccard>=0.90 near-duplicate
question audit found zero overlap across dev, tune and validation (internal
tune/validation near-duplicate pairs also zero). Dev was not evaluated or used
for selection here; it had already been inspected in earlier studies and is not
a fresh untouched test set. Of 122 deterministic tuning configurations, the
train-selected config was frozen as: 2 iterations, seed depth 2, separate seed
queries, max 4 entities per seed, follow-up weight 1.25, max fusion,
question-sentence focus, no strict question-match requirement. Validation used
a mean of 3.23 follow-up queries per question.

| Method (train validation, n=900) | P@1 | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Multi-query (frozen baseline) | 0.678 | 0.375 | 0.655 | 0.356 | 0.588 | 0.789 | 0.713 |
| Iterative multi-query (selected) | 0.642 | 0.387 | 0.675 | 0.388 | 0.612 | 0.771 | 0.717 |
| Delta (paired 95% CI) | -0.036 [-0.053, -0.019] | +0.012 [+0.006, +0.018] | +0.020 [+0.010, +0.030] | +0.032 [+0.013, +0.051] | +0.024 [+0.004, +0.044] | -0.017 [-0.026, -0.009] | +0.004 [-0.003, +0.009] |

- **Per-hop All@5 / All@10 (multi-query -> iterative):** 2-hop 0.667/0.853 ->
  0.703/0.860; 3-hop 0.290/0.563 -> 0.340/0.583; 4-hop 0.110/0.347 ->
  0.120/0.393. Combined 3+4-hop All@10 +0.033 [+0.008, +0.063] and 4-hop
  All@10 +0.047 [+0.010, +0.080]; 3-hop-only All@10 CI crosses zero.
- **Trade-off:** evidence completeness improves reliably, but P@1 and MRR@10
  decline reliably because fused follow-up scores can promote complementary
  paragraphs above the original top-1. nDCG@10 is flat. Use `multiquery` when
  top-1 precision is the priority.
- **Latency and memory (validation sample, n=200, warmed caches):** multiquery
  87.9 ms mean / 127.1 ms p95; iterative multi-query 152.1 ms / 206.0 ms
  (1.73x mean, 1.62x p95). No reranker or extra model is loaded; validation
  paragraph vectors were 26.4 MiB, process RSS 1.59 GiB (peak 1.61 GiB), cold
  embedder load 38.0 s.
- **Recommendation:** **ACCEPT as an optional experimental ranker** for
  evidence-completeness use; `bm25` remains the default and `multiquery` is
  unchanged. End-to-end answer quality was not measured because the repo has
  no frozen QA checkpoint, so no answer-quality improvement is claimed. Full
  results, CIs, tune grid and CSV exports are in
  `results/iterative_multiquery/REPORT.md`.

## Project Status

Under development.

## Project Motto

Discover. Reason. Adapt. Escape.

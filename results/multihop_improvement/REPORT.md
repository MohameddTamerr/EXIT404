# Multi-hop retrieval improvement study

Test split: **MuSiQue dev** (`2417` labeled answerable questions). Tuning split: **900 train questions**, hop-balanced (`300` per hop count, seed `404`, dev duplicate texts/ids excluded). All strategy choices and hyperparameters were frozen on the train sample; dev metrics were computed once afterwards.

- Selected semantic unit (chunking): `paragraph` (selected on train among `paragraph`, `chunk_max`, `paragraph+chunk_max`).
- Selected multi-query config: bridge type `natural`, seed depth `1`, fusion `max`, bridge weight `1.25`, extra variants: entities.
- Reranking was **rejected**: no tested rerank configuration matched the selected multi-query ranking on both All-Evidence@5 and All-Evidence@10 on the train split. The pointwise cross-encoder is reported as a negative result.
- Selection objective: maximize `All-Evidence@5 + All-Evidence@10`; ties by `nDCG@10`, `R@5`, `P@5`.
- Values are means with 95% percentile paired-bootstrap CIs (`2000` resamples over questions).

## Main result (dev, n = 2417)

| Method | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| BM25 (legacy) | 0.228 [0.222, 0.234] | 0.442 [0.430, 0.453] | 0.122 [0.109, 0.134] | 0.298 [0.281, 0.317] | 0.591 [0.576, 0.606] | 0.491 [0.480, 0.501] |
| Semantic (MiniLM) | 0.315 [0.309, 0.322] | 0.614 [0.603, 0.625] | 0.275 [0.257, 0.293] | 0.535 [0.514, 0.554] | 0.802 [0.790, 0.814] | 0.678 [0.669, 0.687] |
| Semantic (BGE, paragraph) | 0.332 [0.326, 0.338] | 0.648 [0.638, 0.660] | 0.326 [0.308, 0.344] | 0.594 [0.575, 0.613] | 0.819 [0.807, 0.831] | 0.710 [0.701, 0.719] |
| Hybrid RRF (4:0.25) | 0.332 [0.326, 0.338] | 0.648 [0.637, 0.659] | 0.326 [0.309, 0.345] | 0.594 [0.574, 0.613] | 0.819 [0.807, 0.831] | 0.710 [0.701, 0.719] |
| Multi-query (selected) | 0.367 [0.361, 0.374] | 0.720 [0.708, 0.731] | 0.475 [0.455, 0.494] | 0.704 [0.686, 0.722] | 0.815 [0.803, 0.827] | 0.755 [0.745, 0.765] |
| Semantic + pointwise rerank | 0.313 [0.307, 0.319] | 0.612 [0.601, 0.623] | 0.263 [0.245, 0.281] | 0.446 [0.426, 0.465] | 0.837 [0.826, 0.849] | 0.676 [0.666, 0.685] |
| Multi-query + pointwise rerank (rejected) | 0.313 [0.307, 0.319] | 0.612 [0.601, 0.623] | 0.263 [0.245, 0.281] | 0.446 [0.426, 0.465] | 0.837 [0.826, 0.849] | 0.676 [0.666, 0.685] |

The rejected pointwise rerank is evaluated at full scope depth (`rerank_depth=20`), so the `Multi-query + pointwise rerank (rejected)` and `Semantic + pointwise rerank` rows are the same negative result: the cross-encoder reorders almost every candidate in each ~20-paragraph scope.

## Paired differences vs BGE semantic

Delta [95% CI]; a CI excluding zero is resolved at 95% confidence.

| Method | Δ P@5 | Δ R@5 | Δ All@5 | Δ All@10 | Δ MRR@10 | Δ nDCG@10 |
|---|---|---|---|---|---|---|
| BM25 (legacy) | -0.104 [-0.111, -0.098] | -0.207 [-0.221, -0.195] | -0.204 [-0.223, -0.185] | -0.296 [-0.319, -0.274] | -0.228 [-0.245, -0.211] | -0.219 [-0.230, -0.208] |
| Semantic (MiniLM) | -0.016 [-0.022, -0.011] | -0.035 [-0.044, -0.025] | -0.051 [-0.068, -0.034] | -0.060 [-0.079, -0.040] | -0.017 [-0.028, -0.006] | -0.032 [-0.039, -0.024] |
| Hybrid RRF (4:0.25) | -0.000 [-0.001, +0.000] | -0.000 [-0.001, +0.001] | +0.000 [-0.001, +0.002] | -0.000 [-0.002, +0.001] | -0.000 [-0.000, +0.000] | -0.000 [-0.000, +0.000] |
| Multi-query (selected) | +0.035 [+0.030, +0.041] | +0.071 [+0.062, +0.081] | +0.149 [+0.132, +0.167] | +0.110 [+0.093, +0.127] | -0.004 [-0.008, -0.001] | +0.045 [+0.040, +0.051] |
| Semantic + pointwise rerank | -0.019 [-0.024, -0.014] | -0.036 [-0.046, -0.027] | -0.062 [-0.079, -0.046] | -0.148 [-0.167, -0.130] | +0.018 [+0.008, +0.028] | -0.034 [-0.041, -0.027] |
| Multi-query + pointwise rerank (rejected) | -0.019 [-0.024, -0.014] | -0.036 [-0.046, -0.027] | -0.062 [-0.079, -0.046] | -0.148 [-0.167, -0.130] | +0.018 [+0.008, +0.028] | -0.034 [-0.041, -0.027] |

## Per-hop performance (dev)

### 2-hop (n = 1252)

| Method | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| BM25 (legacy) | 0.189 | 0.473 | 0.198 | 0.402 | 0.559 | 0.491 |
| Semantic (MiniLM) | 0.265 | 0.663 | 0.398 | 0.653 | 0.797 | 0.692 |
| Semantic (BGE, paragraph) | 0.286 | 0.714 | 0.484 | 0.735 | 0.826 | 0.738 |
| Hybrid RRF (4:0.25) | 0.286 | 0.714 | 0.485 | 0.736 | 0.826 | 0.738 |
| Multi-query (selected) | 0.321 | 0.804 | 0.665 | 0.827 | 0.825 | 0.791 |
| Semantic + pointwise rerank | 0.267 | 0.669 | 0.399 | 0.589 | 0.834 | 0.702 |
| Multi-query + pointwise rerank (rejected) | 0.267 | 0.669 | 0.399 | 0.589 | 0.834 | 0.702 |

### 3-hop (n = 760)

| Method | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| BM25 (legacy) | 0.260 | 0.433 | 0.055 | 0.229 | 0.626 | 0.504 |
| Semantic (MiniLM) | 0.367 | 0.611 | 0.187 | 0.495 | 0.802 | 0.686 |
| Semantic (BGE, paragraph) | 0.372 | 0.619 | 0.209 | 0.513 | 0.809 | 0.693 |
| Hybrid RRF (4:0.25) | 0.371 | 0.619 | 0.209 | 0.512 | 0.809 | 0.693 |
| Multi-query (selected) | 0.400 | 0.666 | 0.329 | 0.636 | 0.810 | 0.729 |
| Semantic + pointwise rerank | 0.367 | 0.612 | 0.163 | 0.361 | 0.838 | 0.681 |
| Multi-query + pointwise rerank (rejected) | 0.367 | 0.612 | 0.163 | 0.361 | 0.838 | 0.681 |

### 4-hop (n = 405)

| Method | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| BM25 (legacy) | 0.288 | 0.360 | 0.010 | 0.106 | 0.626 | 0.465 |
| Semantic (MiniLM) | 0.375 | 0.469 | 0.059 | 0.242 | 0.814 | 0.618 |
| Semantic (BGE, paragraph) | 0.400 | 0.501 | 0.054 | 0.311 | 0.814 | 0.655 |
| Hybrid RRF (4:0.25) | 0.399 | 0.499 | 0.054 | 0.309 | 0.814 | 0.654 |
| Multi-query (selected) | 0.449 | 0.561 | 0.158 | 0.452 | 0.795 | 0.690 |
| Semantic + pointwise rerank | 0.351 | 0.439 | 0.030 | 0.165 | 0.846 | 0.586 |
| Multi-query + pointwise rerank (rejected) | 0.351 | 0.439 | 0.030 | 0.165 | 0.846 | 0.586 |

## Chunking / parent-paragraph strategy ablation (train)

| Unit | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| paragraph | 0.352 | 0.613 | 0.253 | 0.530 | 0.786 | 0.684 |
| paragraph+chunk_max | 0.351 | 0.610 | 0.246 | 0.530 | 0.787 | 0.685 |
| chunk_max | 0.349 | 0.608 | 0.239 | 0.524 | 0.785 | 0.682 |

## Multi-query tuning (train, top 10 of 192)

| Rank | Config | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|---|
| 1 | paragraph | original+bridge(nat,d=1)+ent | max w=1.25 | 0.365 | 0.640 | 0.346 | 0.574 | 0.778 | 0.702 |
| 2 | paragraph | original+bridge(nat,d=1)+kw+ent | max w=1.25 | 0.365 | 0.640 | 0.346 | 0.574 | 0.778 | 0.702 |
| 3 | paragraph | original+bridge(nat,d=2) | max w=1 | 0.367 | 0.643 | 0.340 | 0.579 | 0.758 | 0.689 |
| 4 | paragraph | original+bridge(nat,d=3) | max w=1 | 0.367 | 0.643 | 0.340 | 0.579 | 0.758 | 0.688 |
| 5 | paragraph | original+bridge(nat,d=1) | max w=1 | 0.368 | 0.645 | 0.343 | 0.574 | 0.781 | 0.704 |
| 6 | paragraph | original+bridge(nat,d=1) | max w=1.25 | 0.364 | 0.639 | 0.346 | 0.572 | 0.778 | 0.701 |
| 7 | paragraph | original+bridge(nat,d=1)+kw | max w=1.25 | 0.364 | 0.639 | 0.346 | 0.572 | 0.778 | 0.701 |
| 8 | paragraph | original+bridge(nat,d=1)+kw | max w=1 | 0.372 | 0.651 | 0.342 | 0.573 | 0.783 | 0.706 |
| 9 | paragraph | original+bridge(nat,d=2)+kw | max w=1 | 0.369 | 0.645 | 0.337 | 0.578 | 0.762 | 0.692 |
| 10 | paragraph | original+bridge(nat,d=3)+kw | max w=1 | 0.369 | 0.645 | 0.337 | 0.577 | 0.762 | 0.692 |

## Reranking ablation (train, 14 configurations)

| Rank | Config | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|---|
| 1 | RRF multiquery + CE weight=0.5 | 0.360 | 0.632 | 0.308 | 0.560 | 0.787 | 0.695 |
| 2 | RRF multiquery + CE weight=1 | 0.353 | 0.617 | 0.263 | 0.531 | 0.796 | 0.690 |
| 3 | pointwise CE depth=10 | 0.330 | 0.579 | 0.209 | 0.574 | 0.811 | 0.689 |
| 4 | complementary rerank depth=10 diversity=0.1 | 0.330 | 0.579 | 0.208 | 0.574 | 0.811 | 0.689 |
| 5 | complementary rerank depth=10 diversity=0.2 | 0.329 | 0.577 | 0.202 | 0.574 | 0.811 | 0.689 |
| 6 | complementary rerank depth=10 diversity=0.3 | 0.328 | 0.575 | 0.199 | 0.574 | 0.811 | 0.688 |
| 7 | complementary rerank depth=10 diversity=0.5 | 0.325 | 0.568 | 0.182 | 0.574 | 0.813 | 0.689 |
| 8 | RRF multiquery + CE weight=2 | 0.346 | 0.606 | 0.239 | 0.467 | 0.806 | 0.679 |
| 9 | pointwise CE depth=15 | 0.334 | 0.584 | 0.207 | 0.406 | 0.817 | 0.662 |
| 10 | complementary rerank depth=20 diversity=0.1 | 0.340 | 0.592 | 0.211 | 0.397 | 0.825 | 0.668 |
| 11 | pointwise CE depth=20 | 0.339 | 0.590 | 0.209 | 0.396 | 0.824 | 0.667 |
| 12 | complementary rerank depth=20 diversity=0.2 | 0.339 | 0.590 | 0.203 | 0.393 | 0.825 | 0.668 |

## Latency and memory

Per-query retrieval latency on a dev sample (models loaded, scope vectors cached; one query at a time, as in the API).

| Method | Queries | Mean ms | P50 ms | P95 ms | Slowdown vs BGE |
|---|---:|---:|---:|---:|---:|
| bm25_legacy | 200 | 1.7 | 1.3 | 3.4 | 0.11x |
| semantic_bge | 200 | 15.1 | 9.8 | 29.3 | 1.00x |
| multiquery | 200 | 39.8 | 25.4 | 80.6 | 2.64x |
| multiquery_rerank | 200 | 92.9 | 74.8 | 157.4 | 6.15x |

`multiquery_rerank` latency measures the diversity-aware complementary reranker at depth 20 (rejected experimental configuration; shown for overhead only).

- Process RSS after loading models and dev vectors: `3244.1 MiB` (peak `3302.5 MiB`).
- Cached paragraph vectors: `70.8 MiB`; cached chunk vectors: `76.2 MiB` (combined `147.0 MiB` for this dev split).
- Embedding model parameters: `127.3 MiB`; reranker parameters: `86.6 MiB`.
- Model load time (cold, measured once): `{"embedder": 12.513, "reranker": 0.084}`.

## Methods

- **BM25 (legacy)** — notebook 06 whitespace chunk BM25, deduplicated to parent paragraphs; production default and API-compatibility baseline.
- **Semantic (MiniLM)** — `sentence-transformers/all-MiniLM-L6-v2` on the prebuilt chunk FAISS index, max-pooled per parent paragraph.
- **Semantic (BGE, paragraph)** — `BAAI/bge-small-en-v1.5` over merged parent paragraphs; this is the stated BGE-small baseline.
- **Chunk strategies** — `paragraph`: merged parent paragraph encoding; `chunk_max`: notebook 05 overlapping chunks encoded and max-pooled per parent; `paragraph+chunk_max`: mean of the two scores.
- **Multi-query** — original question plus keyword/entity and bridge pseudo-relevance feedback variants. The bridge query extracts capitalised entity phrases from the top retrieved paragraph(s) and appends them to the question; no gold evidence is used. Scores are fused with max or weighted mean.
- **Complementary rerank** — pointwise cross-encoder relevance followed by MMR-style greedy selection that penalises candidates near-duplicate to already selected evidence; also tested RRF fusion of the base and cross-encoder rankings. Every tested rerank configuration was rejected on train because it lowered All-Evidence@5 and/or All-Evidence@10; the optional `multiquery_rerank` API ranker is experimental and not recommended for evidence-complete multi-hop retrieval.
- **Production defaults** — `bm25` remains the default API ranker. The train-selected multi-query configuration (`DEFAULT_SEMANTIC_UNIT`, `DEFAULT_MULTIQUERY_*`) is used when requesting `ranker="multiquery"`.

## Reproducibility

```powershell
.venv/Scripts/python.exe evaluation/multihop_improvement.py
```

- Generated (UTC): `2026-12-19T20:21:35+00:00`
- Seed: `404`; bootstrap resamples: `2000`
- Cache directory: `C:\Users\user\Downloads\EXIT404\outputs\retrieval-enhancement-cache`

## Limitations and threats to validity

- Retrieval is evaluated within each question's own paragraph scope (~20 candidate paragraphs), matching notebook 06; these numbers are not open-corpus full-wiki retrieval.
- Relevance is binary at parent-paragraph level from MuSiQue supporting-paragraph labels; answer correctness is not measured.
- Tuning uses only labeled train questions; dev is not used for selection. The train sample is hop-balanced rather than proportional to the raw train split so that 3- and 4-hop performance influences selection.
- Dev has been inspected in earlier project work, so treat dev as the held-out split for this frozen configuration rather than as a never-before-seen publication benchmark. A fresh untouched test split is still preferable for publication-level claims.
- Latency is measured per query with scope vectors already cached; first-query encoding of scope paragraphs/chunks is excluded and reported separately as vector-cache footprint.

# Held-out retrieval evaluation

Test split: **MuSiQue dev** (`2417` labeled answerable questions). Tuning split: **800 train questions** sampled deterministically and stratified by hop count (seed `404`). Hybrid RRF weights were selected on the tuning split only; the test split was not used for model or weight selection.

- Selected hybrid weights (BGE semantic : paragraph BM25): `4 : 0.25` (selected by tune-split `nDCG@10`).
- Embedding model: `BAAI/bge-small-en-v1.5`; legacy baseline: `sentence-transformers/all-MiniLM-L6-v2`.
- Cross-encoder reranker: `cross-encoder/ms-marco-MiniLM-L6-v2` over top `20` candidates (`max_length=256`).
- Values are means with 95% percentile bootstrap CIs (`2000` paired resamples over questions).

## Test results

All labeled answerable dev questions (n = 2417).

| Method | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| BM25 (legacy) | 0.228 [0.222, 0.234] | 0.442 [0.430, 0.453] | 0.122 [0.109, 0.134] | 0.298 [0.281, 0.317] | 0.591 [0.576, 0.606] | 0.491 [0.480, 0.501] |
| Semantic (MiniLM) | 0.315 [0.309, 0.322] | 0.614 [0.603, 0.625] | 0.275 [0.257, 0.293] | 0.535 [0.514, 0.554] | 0.802 [0.790, 0.814] | 0.678 [0.669, 0.687] |
| Semantic (BGE) | 0.332 [0.326, 0.338] | 0.648 [0.638, 0.660] | 0.326 [0.308, 0.344] | 0.594 [0.575, 0.613] | 0.819 [0.807, 0.831] | 0.710 [0.701, 0.719] |
| Hybrid RRF 1:1 | 0.294 [0.288, 0.301] | 0.573 [0.561, 0.585] | 0.236 [0.219, 0.252] | 0.503 [0.483, 0.523] | 0.745 [0.731, 0.758] | 0.637 [0.627, 0.647] |
| Hybrid RRF 4:0.25 | 0.332 [0.326, 0.338] | 0.648 [0.637, 0.659] | 0.326 [0.309, 0.345] | 0.594 [0.574, 0.613] | 0.819 [0.807, 0.831] | 0.710 [0.701, 0.719] |
| Semantic + rerank | 0.313 [0.307, 0.319] | 0.612 [0.601, 0.623] | 0.263 [0.245, 0.281] | 0.446 [0.426, 0.465] | 0.837 [0.826, 0.849] | 0.676 [0.666, 0.685] |
| Hybrid + rerank | 0.313 [0.307, 0.319] | 0.612 [0.601, 0.623] | 0.263 [0.245, 0.281] | 0.446 [0.426, 0.465] | 0.837 [0.826, 0.849] | 0.676 [0.666, 0.685] |

## Interpretation

Paired differences (delta [95% CI]) between the key ablations. A CI containing 0 is not resolved by this bootstrap.

- **Semantic (BGE) vs BM25 (legacy):** ΔP@5 +0.1038 [+0.0976, +0.1108]; ΔR@5 +0.2069 [+0.1945, +0.2211]; ΔAll@5 +0.2040 [+0.1854, +0.2230]; ΔAll@10 +0.2962 [+0.2739, +0.3194]; ΔMRR@10 +0.2276 [+0.2108, +0.2451]; ΔnDCG@10 +0.2188 [+0.2081, +0.2302].
- **Semantic (BGE) vs Semantic (MiniLM):** ΔP@5 +0.0165 [+0.0111, +0.0218]; ΔR@5 +0.0345 [+0.0247, +0.0443]; ΔAll@5 +0.0509 [+0.0343, +0.0683]; ΔAll@10 +0.0596 [+0.0401, +0.0790]; ΔMRR@10 +0.0174 [+0.0063, +0.0284]; ΔnDCG@10 +0.0317 [+0.0243, +0.0390].
- **Hybrid RRF 1:1 vs Semantic (BGE):** ΔP@5 -0.0375 [-0.0429, -0.0322]; ΔR@5 -0.0754 [-0.0862, -0.0655]; ΔAll@5 -0.0898 [-0.1067, -0.0736]; ΔAll@10 -0.0914 [-0.1088, -0.0741]; ΔMRR@10 -0.0741 [-0.0870, -0.0618]; ΔnDCG@10 -0.0727 [-0.0805, -0.0656].
- **Hybrid RRF 4:0.25 vs Semantic (BGE):** ΔP@5 -0.0002 [-0.0007, +0.0002]; ΔR@5 -0.0002 [-0.0010, +0.0006]; ΔAll@5 +0.0004 [-0.0008, +0.0021]; ΔAll@10 -0.0004 [-0.0025, +0.0012]; ΔMRR@10 -0.0001 [-0.0002, +0.0000]; ΔnDCG@10 -0.0001 [-0.0004, +0.0003].
- **Semantic + rerank vs Semantic (BGE):** ΔP@5 -0.0191 [-0.0242, -0.0142]; ΔR@5 -0.0363 [-0.0460, -0.0269]; ΔAll@5 -0.0625 [-0.0794, -0.0459]; ΔAll@10 -0.1481 [-0.1671, -0.1303]; ΔMRR@10 +0.0183 [+0.0081, +0.0285]; ΔnDCG@10 -0.0340 [-0.0413, -0.0268].

## Paired differences

Paired bootstrap 95% CIs for the difference from each baseline. A CI that excludes zero indicates a difference the bootstrap resolves at 95% confidence.

### vs BM25 (legacy chunk)

| Method | Δ P@5 | Δ R@5 | Δ All@5 | Δ All@10 | Δ nDCG@10 |
|---|---|---|---|---|---|
| Semantic (MiniLM) | +0.087 [+0.081, +0.094] | +0.172 [+0.159, +0.186] | +0.153 [+0.135, +0.172] | +0.237 [+0.213, +0.259] | +0.187 [+0.176, +0.198] |
| Semantic (BGE) | +0.104 [+0.098, +0.111] | +0.207 [+0.195, +0.221] | +0.204 [+0.185, +0.223] | +0.296 [+0.274, +0.319] | +0.219 [+0.208, +0.230] |
| Hybrid RRF 1:1 | +0.066 [+0.062, +0.071] | +0.131 [+0.122, +0.141] | +0.114 [+0.100, +0.128] | +0.205 [+0.187, +0.223] | +0.146 [+0.139, +0.153] |
| Hybrid RRF 4:0.25 | +0.104 [+0.097, +0.111] | +0.207 [+0.194, +0.221] | +0.204 [+0.186, +0.223] | +0.296 [+0.274, +0.319] | +0.219 [+0.208, +0.230] |
| Semantic + rerank | +0.085 [+0.079, +0.091] | +0.171 [+0.158, +0.183] | +0.141 [+0.124, +0.158] | +0.148 [+0.127, +0.170] | +0.185 [+0.174, +0.195] |
| Hybrid + rerank | +0.085 [+0.079, +0.091] | +0.171 [+0.158, +0.183] | +0.141 [+0.124, +0.158] | +0.148 [+0.127, +0.170] | +0.185 [+0.174, +0.195] |

### vs Semantic (MiniLM)

| Method | Δ P@5 | Δ R@5 | Δ All@5 | Δ All@10 | Δ nDCG@10 |
|---|---|---|---|---|---|
| BM25 (legacy) | -0.087 [-0.094, -0.081] | -0.172 [-0.186, -0.159] | -0.153 [-0.172, -0.135] | -0.237 [-0.259, -0.213] | -0.187 [-0.198, -0.176] |
| Semantic (BGE) | +0.016 [+0.011, +0.022] | +0.035 [+0.025, +0.044] | +0.051 [+0.034, +0.068] | +0.060 [+0.040, +0.079] | +0.032 [+0.024, +0.039] |
| Hybrid RRF 1:1 | -0.021 [-0.027, -0.015] | -0.041 [-0.053, -0.029] | -0.039 [-0.058, -0.020] | -0.032 [-0.053, -0.011] | -0.041 [-0.050, -0.032] |
| Hybrid RRF 4:0.25 | +0.016 [+0.011, +0.022] | +0.034 [+0.025, +0.044] | +0.051 [+0.034, +0.069] | +0.059 [+0.040, +0.079] | +0.032 [+0.024, +0.039] |
| Semantic + rerank | -0.003 [-0.008, +0.003] | -0.002 [-0.012, +0.009] | -0.012 [-0.029, +0.006] | -0.089 [-0.108, -0.070] | -0.002 [-0.010, +0.005] |
| Hybrid + rerank | -0.003 [-0.008, +0.003] | -0.002 [-0.012, +0.009] | -0.012 [-0.029, +0.006] | -0.089 [-0.108, -0.070] | -0.002 [-0.010, +0.005] |

### vs Semantic (BGE)

| Method | Δ P@5 | Δ R@5 | Δ All@5 | Δ All@10 | Δ nDCG@10 |
|---|---|---|---|---|---|
| BM25 (legacy) | -0.104 [-0.111, -0.098] | -0.207 [-0.221, -0.195] | -0.204 [-0.223, -0.185] | -0.296 [-0.319, -0.274] | -0.219 [-0.230, -0.208] |
| Semantic (MiniLM) | -0.016 [-0.022, -0.011] | -0.035 [-0.044, -0.025] | -0.051 [-0.068, -0.034] | -0.060 [-0.079, -0.040] | -0.032 [-0.039, -0.024] |
| Hybrid RRF 1:1 | -0.037 [-0.043, -0.032] | -0.075 [-0.086, -0.066] | -0.090 [-0.107, -0.074] | -0.091 [-0.109, -0.074] | -0.073 [-0.081, -0.066] |
| Hybrid RRF 4:0.25 | -0.000 [-0.001, +0.000] | -0.000 [-0.001, +0.001] | +0.000 [-0.001, +0.002] | -0.000 [-0.002, +0.001] | -0.000 [-0.000, +0.000] |
| Semantic + rerank | -0.019 [-0.024, -0.014] | -0.036 [-0.046, -0.027] | -0.062 [-0.079, -0.046] | -0.148 [-0.167, -0.130] | -0.034 [-0.041, -0.027] |
| Hybrid + rerank | -0.019 [-0.024, -0.014] | -0.036 [-0.046, -0.027] | -0.062 [-0.079, -0.046] | -0.148 [-0.167, -0.130] | -0.034 [-0.041, -0.027] |

## Per-hop breakdown (test split)

Means by question hop count. Per-hop CIs are in `per_hop.csv` and `metrics.json`.

### 2-hop (n = 1252)

| Method | P@5 | R@5 | All@5 | All@10 | nDCG@10 |
|---|---|---|---|---|---|
| BM25 (legacy) | 0.189 | 0.473 | 0.198 | 0.402 | 0.491 |
| Semantic (MiniLM) | 0.265 | 0.663 | 0.398 | 0.653 | 0.692 |
| Semantic (BGE) | 0.286 | 0.714 | 0.484 | 0.735 | 0.738 |
| Hybrid RRF 1:1 | 0.248 | 0.620 | 0.358 | 0.624 | 0.648 |
| Hybrid RRF 4:0.25 | 0.286 | 0.714 | 0.485 | 0.736 | 0.738 |
| Semantic + rerank | 0.267 | 0.669 | 0.399 | 0.589 | 0.702 |
| Hybrid + rerank | 0.267 | 0.669 | 0.399 | 0.589 | 0.702 |

### 3-hop (n = 760)

| Method | P@5 | R@5 | All@5 | All@10 | nDCG@10 |
|---|---|---|---|---|---|
| BM25 (legacy) | 0.260 | 0.433 | 0.055 | 0.229 | 0.504 |
| Semantic (MiniLM) | 0.367 | 0.611 | 0.187 | 0.495 | 0.686 |
| Semantic (BGE) | 0.372 | 0.619 | 0.209 | 0.513 | 0.693 |
| Hybrid RRF 1:1 | 0.339 | 0.565 | 0.145 | 0.445 | 0.647 |
| Hybrid RRF 4:0.25 | 0.371 | 0.619 | 0.209 | 0.512 | 0.693 |
| Semantic + rerank | 0.367 | 0.612 | 0.163 | 0.361 | 0.681 |
| Hybrid + rerank | 0.367 | 0.612 | 0.163 | 0.361 | 0.681 |

### 4-hop (n = 405)

| Method | P@5 | R@5 | All@5 | All@10 | nDCG@10 |
|---|---|---|---|---|---|
| BM25 (legacy) | 0.288 | 0.360 | 0.010 | 0.106 | 0.465 |
| Semantic (MiniLM) | 0.375 | 0.469 | 0.059 | 0.242 | 0.618 |
| Semantic (BGE) | 0.400 | 0.501 | 0.054 | 0.311 | 0.655 |
| Hybrid RRF 1:1 | 0.354 | 0.443 | 0.030 | 0.237 | 0.584 |
| Hybrid RRF 4:0.25 | 0.399 | 0.499 | 0.054 | 0.309 | 0.654 |
| Semantic + rerank | 0.351 | 0.439 | 0.030 | 0.165 | 0.586 |
| Hybrid + rerank | 0.351 | 0.439 | 0.030 | 0.165 | 0.586 |

## Tuning on the train sample

Grid search over RRF weights on the 800 tuning questions. Objective: `nDCG@10`; ties broken by `R@5`, then `All@5`, then simpler weights.

| Rank | Semantic weight | BM25 weight | P@5 | R@5 | All@5 | All@10 | nDCG@10 |
|---|---|---|---|---|---|---|---|
| 1 | 4 | 0.25 | 0.316 | 0.697 | 0.435 | 0.703 | 0.733 |
| 2 | 5 | 0.25 | 0.316 | 0.697 | 0.435 | 0.703 | 0.733 |
| 3 | 3 | 0.25 | 0.317 | 0.700 | 0.436 | 0.703 | 0.732 |
| 4 | 2.5 | 0.25 | 0.318 | 0.701 | 0.438 | 0.704 | 0.731 |
| 5 | 5 | 0.5 | 0.318 | 0.701 | 0.438 | 0.704 | 0.731 |
| 6 | 2 | 0.25 | 0.318 | 0.701 | 0.440 | 0.704 | 0.729 |
| 7 | 4 | 0.5 | 0.318 | 0.701 | 0.440 | 0.704 | 0.729 |
| 8 | 5 | 0.75 | 0.317 | 0.699 | 0.439 | 0.696 | 0.725 |
| 9 | 1.5 | 0.25 | 0.317 | 0.698 | 0.435 | 0.695 | 0.723 |
| 10 | 3 | 0.5 | 0.317 | 0.698 | 0.435 | 0.695 | 0.723 |

### Tuning-split results (n = 800)

| Method | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| BM25 (legacy) | 0.218 [0.208, 0.229] | 0.481 [0.460, 0.502] | 0.176 [0.151, 0.203] | 0.379 [0.346, 0.412] | 0.603 [0.577, 0.631] | 0.515 [0.497, 0.534] |
| Semantic (MiniLM) | 0.295 [0.285, 0.304] | 0.649 [0.628, 0.669] | 0.360 [0.325, 0.393] | 0.599 [0.565, 0.631] | 0.789 [0.766, 0.810] | 0.682 [0.664, 0.698] |
| Semantic (BGE) | 0.316 [0.307, 0.326] | 0.697 [0.677, 0.717] | 0.435 [0.400, 0.469] | 0.703 [0.670, 0.735] | 0.817 [0.795, 0.839] | 0.733 [0.716, 0.750] |
| Hybrid RRF 1:1 | 0.281 [0.272, 0.290] | 0.622 [0.601, 0.643] | 0.334 [0.301, 0.365] | 0.598 [0.564, 0.631] | 0.761 [0.737, 0.784] | 0.668 [0.651, 0.686] |
| Hybrid RRF 4:0.25 | 0.316 [0.307, 0.326] | 0.697 [0.677, 0.717] | 0.435 [0.400, 0.469] | 0.703 [0.671, 0.736] | 0.817 [0.795, 0.839] | 0.733 [0.716, 0.750] |

## Methods

- **BM25 (legacy)** — notebook 06 whitespace-tokenised chunk BM25, deduplicated to parent paragraphs (current production default).
- **Semantic (MiniLM)** — `sentence-transformers/all-MiniLM-L6-v2` on the prebuilt chunk FAISS index, max-pooled over each parent paragraph's chunks.
- **Semantic (BGE)** — `BAAI/bge-small-en-v1.5` over merged parent paragraphs.
- **Hybrid RRF** — weighted reciprocal-rank fusion `w_sem/(60+rank_sem) + w_bm25/(60+rank_bm25)` over BGE semantic ranking and paragraph BM25.
- **+ rerank** — `cross-encoder/ms-marco-MiniLM-L6-v2` cross-encoder rescoring the top candidates of the base ranking.

## Reproducibility

```powershell
.venv/Scripts/python.exe evaluation/retrieval_enhancement.py
```

- Generated (UTC): `2026-12-19T19:37:20+00:00`
- Seed: `404`; bootstrap resamples: `2000`
- Data directory: `C:\Users\user\Downloads\EXIT404\data\processed`
- Sentence embeddings cached under `C:\Users\user\Downloads\EXIT404\outputs\retrieval-enhancement-cache` (rebuildable from the raw artifacts).

## Limitations and threats to validity

- Retrieval is evaluated within each question's own paragraph scope (about 20 candidate paragraphs), matching the notebook 06 task; these numbers do not measure open-corpus retrieval over the full MuSiQue paragraph pool.
- Relevance is binary at parent-paragraph level, using MuSiQue's supporting paragraph labels; answer correctness is not measured.
- Models are off-the-shelf checkpoints; only hybrid RRF weights are tuned, and only on the train sample. The test split is never used by the tuning code.
- If hyperparameters or prompts are edited after inspecting dev metrics, the dev split is no longer a clean untouched test set; lock the script and verify on a fresh held-out split before making publication-level claims.

# Iterative multi-query retrieval: train-only tuning and validation

This study evaluates an optional `iterative_multiquery` ranker that starts from the train-selected `multiquery` ranking, extracts question-aware bridge entities from the top retrieved paragraphs, adds targeted follow-up dense queries for a small number of iterations, fuses their scores into the unique parent paragraphs, and stops early when no novel bridge entity/query remains or scores cannot change. No gold evidence, dev metrics, or LLM query generation is used during retrieval.

## Protocol

- Tuning split: **900 labeled MuSiQue train questions**, hop-balanced (`300` per hop, seed `404`).
- Validation split: **900 disjoint labeled MuSiQue train questions**, hop-balanced (`300` per hop, seed `405`).
- Tuning grid: `122` deterministic configurations; selected on tuning split by `All-Evidence@5 + All-Evidence@10` (ties by nDCG@10, R@5, P@5, then lower iteration/depth/entity cost); one configuration was frozen before validation.
- MuSiQue dev was **not evaluated or used for tuning/selection** in this study. It was used only for the duplicate/near-duplicate audit below; dev was inspected repeatedly in earlier project work and is not a fresh untouched test set.
- Paired 95% percentile bootstrap CIs use `2000` resamples over questions (paired by question for deltas).

### Duplicate and near-duplicate audit

Near-duplicate definition: content-token Jaccard similarity >= `0.90` after case/punctuation normalization and stopword removal. Exact duplicate means identical normalized question tokens.

| Pair | n A | n B | ID overlap | Exact text overlap | Near-duplicate pairs |
|---|---:|---:|---:|---:|---:|
| dev vs all labeled train | 19938 | 2417 | 0 | 0 | 0 |
| tune vs dev | 900 | 2417 | 0 | 0 | 0 |
| validation vs dev | 900 | 2417 | 0 | 0 | 0 |
| tune vs validation | 900 | 900 | 0 | 0 | 0 |

- Internal tune duplicates: exact groups `0`, near-signature groups `0`; validation: exact groups `0`, near-signature groups `0`.
- Train questions excluded before sampling for dev match: `0` near-duplicate IDs; for tune match: `11` near-duplicate IDs.

## Frozen selected configuration

```json
{
  "focus_question_sentences": true,
  "followup_weight": 1.25,
  "fusion": "max",
  "max_entities": 4,
  "max_iterations": 2,
  "require_question_match": false,
  "seed_depth": 2,
  "separate_seeds": true
}
```

Selection label: `iter=2 depth=2 sep=1 ent=4 w=1.25 fusion=max focus=1 reqmatch=0`

### Top tuning configurations (tune only)

| Rank | Config | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|---|
| 1 | `iter=2 depth=2 sep=1 ent=4 w=1.25 fusion=max focus=1 reqmatch=0` | 0.381 | 0.667 | 0.373 | 0.612 | 0.769 | 0.712 |
| 2 | `iter=2 depth=2 sep=1 ent=4 w=1.5 fusion=max focus=1 reqmatch=0` | 0.384 | 0.670 | 0.374 | 0.609 | 0.759 | 0.709 |
| 3 | `iter=2 depth=2 sep=1 ent=4 w=1.5 fusion=max focus=0 reqmatch=0` | 0.383 | 0.668 | 0.369 | 0.612 | 0.759 | 0.710 |
| 4 | `iter=2 depth=3 sep=1 ent=4 w=1.5 fusion=max focus=0 reqmatch=0` | 0.380 | 0.664 | 0.367 | 0.613 | 0.729 | 0.689 |
| 5 | `iter=2 depth=2 sep=1 ent=4 w=1.25 fusion=max focus=0 reqmatch=0` | 0.381 | 0.666 | 0.366 | 0.612 | 0.768 | 0.713 |
| 6 | `iter=2 depth=2 sep=1 ent=8 w=1.25 fusion=max focus=1 reqmatch=0` | 0.377 | 0.661 | 0.367 | 0.609 | 0.762 | 0.708 |
| 7 | `iter=3 depth=2 sep=1 ent=8 w=1.25 fusion=max focus=1 reqmatch=0` | 0.377 | 0.660 | 0.366 | 0.610 | 0.762 | 0.707 |
| 8 | `iter=2 depth=3 sep=1 ent=4 w=1.25 fusion=max focus=0 reqmatch=0` | 0.380 | 0.663 | 0.368 | 0.607 | 0.744 | 0.692 |
| 9 | `iter=2 depth=3 sep=1 ent=4 w=1.5 fusion=max focus=1 reqmatch=0` | 0.380 | 0.662 | 0.364 | 0.608 | 0.727 | 0.686 |
| 10 | `iter=2 depth=2 sep=1 ent=8 w=1.5 fusion=max focus=1 reqmatch=0` | 0.378 | 0.661 | 0.363 | 0.608 | 0.759 | 0.707 |
| 11 | `iter=2 depth=3 sep=1 ent=4 w=1.25 fusion=max focus=1 reqmatch=0` | 0.379 | 0.661 | 0.366 | 0.603 | 0.747 | 0.691 |
| 12 | `iter=1 depth=2 sep=1 ent=8 w=1.25 fusion=max focus=1 reqmatch=0` | 0.375 | 0.657 | 0.366 | 0.602 | 0.761 | 0.705 |

Frozen multi-query tuning baseline: All@5 `0.346`, All@10 `0.574`, MRR@10 `0.778`, nDCG@10 `0.702`.

## Tuning-split comparison (n = 900)

| Method | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| Multi-query (frozen baseline) | 0.365 [0.353, 0.377] | 0.640 [0.620, 0.660] | 0.346 [0.316, 0.378] | 0.574 [0.543, 0.607] | 0.778 [0.756, 0.799] | 0.702 [0.684, 0.720] |
| Iterative multi-query (selected) | 0.381 [0.370, 0.393] | 0.667 [0.648, 0.688] | 0.373 [0.341, 0.404] | 0.612 [0.582, 0.643] | 0.769 [0.748, 0.790] | 0.712 [0.694, 0.729] |

| Method | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| Iterative - multi-query | +0.016 [+0.010, +0.022] | +0.027 [+0.017, +0.038] | +0.028 [+0.011, +0.046] | +0.038 [+0.019, +0.057] | -0.009 [-0.018, +0.001] | +0.009 [+0.004, +0.015] |

## Validation comparison (n = 900)

All metrics are means with 95% paired-bootstrap CIs.

### Precision and recall

| Method | P@1 | P@3 | P@5 | P@10 | R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|---|---|---|---|
| Multi-query (frozen baseline) | 0.678 [0.647, 0.707] | 0.501 [0.483, 0.518] | 0.375 [0.363, 0.386] | 0.240 [0.234, 0.246] | 0.248 [0.236, 0.260] | 0.537 [0.516, 0.558] | 0.655 [0.634, 0.675] | 0.821 [0.804, 0.836] |
| Iterative multi-query (selected) | 0.642 [0.612, 0.673] | 0.514 [0.496, 0.531] | 0.387 [0.375, 0.399] | 0.244 [0.238, 0.250] | 0.236 [0.223, 0.249] | 0.552 [0.530, 0.573] | 0.675 [0.655, 0.695] | 0.832 [0.816, 0.847] |

### Evidence completeness and ranking quality

| Method | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| Multi-query (frozen baseline) | 0.356 [0.324, 0.386] | 0.588 [0.556, 0.621] | 0.789 [0.768, 0.809] | 0.713 [0.696, 0.730] |
| Iterative multi-query (selected) | 0.388 [0.356, 0.419] | 0.612 [0.579, 0.643] | 0.771 [0.750, 0.791] | 0.717 [0.700, 0.734] |

### Paired differences vs frozen multi-query (validation)

Delta [95% CI]; a CI excluding zero is resolved at 95% confidence.

| Method | P@1 | P@3 | P@5 | P@10 | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | All@5 | All@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Iterative - multi-query | -0.036 [-0.053, -0.019] | +0.013 [+0.004, +0.021] | +0.012 [+0.006, +0.018] | +0.004 [+0.001, +0.007] | -0.013 [-0.019, -0.006] | +0.015 [+0.006, +0.024] | +0.020 [+0.010, +0.030] | +0.011 [+0.002, +0.020] | -0.017 [-0.026, -0.009] | +0.004 [-0.003, +0.009] | +0.032 [+0.013, +0.051] | +0.024 [+0.004, +0.044] |

### Per-hop validation results

#### 2-hop (n = 300)

| Method | P@1 | P@3 | P@5 | P@10 | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | All@5 | All@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Multi-query (frozen baseline) | 0.730 [0.680, 0.780] | 0.482 [0.458, 0.509] | 0.323 [0.309, 0.336] | 0.184 [0.179, 0.188] | 0.365 [0.340, 0.390] | 0.723 [0.687, 0.763] | 0.807 [0.773, 0.840] | 0.918 [0.895, 0.940] | 0.817 [0.782, 0.850] | 0.796 [0.767, 0.825] | 0.667 [0.613, 0.720] | 0.853 [0.813, 0.893] |
| Iterative multi-query (selected) | 0.697 [0.647, 0.747] | 0.493 [0.469, 0.519] | 0.327 [0.314, 0.341] | 0.184 [0.179, 0.189] | 0.348 [0.323, 0.373] | 0.740 [0.703, 0.778] | 0.818 [0.785, 0.852] | 0.920 [0.897, 0.943] | 0.800 [0.765, 0.833] | 0.793 [0.765, 0.822] | 0.703 [0.650, 0.753] | 0.860 [0.823, 0.900] |

| Method | P@1 | P@3 | P@5 | P@10 | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | All@5 | All@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Iterative - multi-query | -0.033 [-0.063, -0.003] | +0.011 [-0.000, +0.023] | +0.005 [-0.002, +0.011] | +0.000 [-0.003, +0.003] | -0.017 [-0.032, -0.002] | +0.017 [+0.000, +0.035] | +0.012 [-0.005, +0.028] | +0.002 [-0.013, +0.017] | -0.017 [-0.033, -0.000] | -0.003 [-0.014, +0.007] | +0.037 [+0.010, +0.067] | +0.007 [-0.023, +0.033] |

#### 3-hop (n = 300)

| Method | P@1 | P@3 | P@5 | P@10 | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | All@5 | All@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Multi-query (frozen baseline) | 0.653 [0.600, 0.707] | 0.492 [0.459, 0.524] | 0.374 [0.353, 0.395] | 0.242 [0.233, 0.250] | 0.218 [0.200, 0.236] | 0.492 [0.459, 0.524] | 0.623 [0.588, 0.658] | 0.807 [0.778, 0.833] | 0.770 [0.733, 0.807] | 0.690 [0.658, 0.719] | 0.290 [0.240, 0.343] | 0.563 [0.507, 0.620] |
| Iterative multi-query (selected) | 0.623 [0.567, 0.677] | 0.518 [0.483, 0.552] | 0.395 [0.374, 0.416] | 0.247 [0.238, 0.254] | 0.208 [0.189, 0.226] | 0.518 [0.483, 0.552] | 0.659 [0.623, 0.693] | 0.822 [0.793, 0.848] | 0.757 [0.718, 0.793] | 0.699 [0.668, 0.728] | 0.340 [0.287, 0.393] | 0.583 [0.527, 0.637] |

| Method | P@1 | P@3 | P@5 | P@10 | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | All@5 | All@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Iterative - multi-query | -0.030 [-0.057, +0.000] | +0.026 [+0.008, +0.043] | +0.021 [+0.011, +0.033] | +0.005 [-0.001, +0.010] | -0.010 [-0.019, +0.000] | +0.026 [+0.008, +0.043] | +0.036 [+0.018, +0.056] | +0.016 [-0.002, +0.032] | -0.014 [-0.028, +0.001] | +0.009 [-0.001, +0.020] | +0.050 [+0.010, +0.090] | +0.020 [-0.017, +0.060] |

#### 4-hop (n = 300)

| Method | P@1 | P@3 | P@5 | P@10 | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | All@5 | All@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Multi-query (frozen baseline) | 0.650 [0.597, 0.703] | 0.528 [0.494, 0.562] | 0.428 [0.403, 0.453] | 0.295 [0.284, 0.306] | 0.163 [0.149, 0.176] | 0.396 [0.371, 0.422] | 0.535 [0.503, 0.566] | 0.737 [0.709, 0.764] | 0.779 [0.742, 0.814] | 0.654 [0.625, 0.681] | 0.110 [0.077, 0.147] | 0.347 [0.293, 0.403] |
| Iterative multi-query (selected) | 0.607 [0.553, 0.663] | 0.530 [0.497, 0.564] | 0.439 [0.414, 0.463] | 0.301 [0.290, 0.312] | 0.152 [0.138, 0.166] | 0.398 [0.372, 0.423] | 0.548 [0.517, 0.579] | 0.753 [0.724, 0.780] | 0.757 [0.722, 0.793] | 0.658 [0.630, 0.687] | 0.120 [0.083, 0.157] | 0.393 [0.337, 0.450] |

| Method | P@1 | P@3 | P@5 | P@10 | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | All@5 | All@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Iterative - multi-query | -0.043 [-0.073, -0.013] | +0.002 [-0.013, +0.018] | +0.011 [-0.001, +0.022] | +0.007 [+0.001, +0.012] | -0.011 [-0.018, -0.003] | +0.002 [-0.010, +0.013] | +0.013 [-0.001, +0.028] | +0.017 [+0.003, +0.031] | -0.022 [-0.037, -0.007] | +0.005 [-0.004, +0.014] | +0.010 [-0.017, +0.037] | +0.047 [+0.010, +0.080] |

### Combined 3-hop + 4-hop validation (n = 600)

| Method | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| Multi-query (frozen baseline) | 0.401 [0.385, 0.417] | 0.579 [0.555, 0.602] | 0.200 [0.168, 0.233] | 0.455 [0.415, 0.495] | 0.774 [0.748, 0.799] | 0.672 [0.651, 0.691] |
| Iterative multi-query (selected) | 0.417 [0.401, 0.433] | 0.604 [0.580, 0.628] | 0.230 [0.197, 0.265] | 0.488 [0.447, 0.530] | 0.757 [0.730, 0.782] | 0.679 [0.658, 0.699] |

| Method | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| Iterative - multi-query | +0.016 [+0.009, +0.024] | +0.024 [+0.013, +0.036] | +0.030 [+0.007, +0.055] | +0.033 [+0.008, +0.063] | -0.018 [-0.029, -0.007] | +0.007 [+0.001, +0.014] |

## Latency and memory

Per-query retrieval latency on a validation sample (models loaded, scope vectors cached; one query at a time, matching API usage).

| Method | Queries | Mean ms | P50 ms | P95 ms | Slowdown vs multi-query |
|---|---:|---:|---:|---:|---:|
| bm25 | 200 | 3.0 | 2.9 | 4.6 | 0.03x |
| semantic_bge | 200 | 32.0 | 29.3 | 47.3 | 0.36x |
| multiquery | 200 | 87.9 | 82.3 | 127.1 | 1.00x |
| iterative_multiquery | 200 | 152.1 | 145.6 | 206.0 | 1.73x |

- Process RSS after loading the embedder and validation vectors: `1628.1 MiB` (peak `1653.6 MiB`).
- Cached paragraph vectors for validation split: `26.4 MiB`.
- Embedding model parameters: `127.3 MiB`.
- Cross-encoder reranker loaded: `False`; iterative retrieval adds no model weights and no persistent vector cache.
- Cold embedder model load time: `{"embedder": 37.983}`.

## Decision

**Recommendation: ACCEPT**

Acceptance gates evaluated on the disjoint validation split (overall and combined 3/4-hop All-Evidence CIs must exclude zero where noted; ranking-proxy guard limits MRR@10/P@1/nDCG@10 degradation):

- `overall_all5_no_meaningful_regression`: **PASS**
- `overall_all10_no_meaningful_regression`: **PASS**
- `hop2_all10_no_unacceptable_regression`: **PASS**
- `hop3_all10_positive`: **PASS**
- `hop4_all10_positive`: **PASS**
- `combined_34_all10_meaningful_gain`: **PASS**
- `ranking_proxy_no_severe_degradation`: **PASS**
- `latency_reasonable`: **PASS**
- `no_new_model_or_vector_memory`: **PASS**
- `end_to_end_answer_quality_measured`: **NOT MEASURED**

Observed validation deltas: `{"combined_34_all10_delta": {"ci95": [0.008333, 0.063333], "delta": 0.033333}, "hop2_all10_delta": {"ci95": [-0.023333, 0.033333], "delta": 0.006667}, "hop3_all10_delta": {"ci95": [-0.016667, 0.06], "delta": 0.02}, "hop4_all10_delta": {"ci95": [0.01, 0.080083], "delta": 0.046667}, "latency_ratio_mean_vs_multiquery": 1.729839229464877, "latency_ratio_p95_vs_multiquery": 1.621121170466092, "mrr_at_10_delta": {"ci95": [-0.026402, -0.009013], "delta": -0.017403}, "ndcg_at_10_delta": {"ci95": [-0.002583, 0.00927], "delta": 0.003564}, "overall_all10_delta": {"ci95": [0.004444, 0.044444], "delta": 0.024444}, "overall_all5_delta": {"ci95": [0.013333, 0.051111], "delta": 0.032222}, "precision_at_1_delta": {"ci95": [-0.053333, -0.018889], "delta": -0.035556}, "selected_config": {"focus_question_sentences": true, "followup_weight": 1.25, "fusion": "max", "max_entities": 4, "max_iterations": 2, "require_question_match": false, "seed_depth": 2, "separate_seeds": true}}`

Trade-off summary: the optional ranker is retained for evidence-completeness use, not as a replacement for `multiquery` or the `bm25` default. Validation shows reliable All-Evidence@5/@10 gains overall (+0.032/+0.024) and on combined 3/4-hop (+0.030/+0.033), including a reliable 4-hop All@10 gain (+0.047), but also a reliable MRR@10 decline (-0.017) and P@1 decline (-0.036). The 3-hop-only All@10 CI crosses zero, nDCG@10 is essentially flat, and end-to-end answer quality was not measured. When top-1 precision/ranking position is the priority, keep using `multiquery`.

End-to-end answer quality was not measured because this repository has no frozen QA/answer-generation evaluation checkpoint. The decision is based on retrieval evidence completeness and a ranking-quality proxy guard (MRR/P@1/nDCG); the iterative ranker is optional and does not change the bm25 default.

## Reproducibility

```powershell
.venv/Scripts/python.exe evaluation/iterative_multiquery.py
```

- Generated (UTC): `2026-12-19T21:15:46+00:00`
- Embedding model: `BAAI/bge-small-en-v1.5`
- Seed: `404`; validation seed: `405`; bootstrap resamples: `2000`
- Cache directory: `C:\Users\user\Downloads\EXIT404\outputs\retrieval-enhancement-cache`

## Limitations and threats to validity

- Retrieval is evaluated within each question's own ~20-paragraph scope, matching the earlier study; these numbers are not open-corpus full-wiki retrieval.
- Relevance is binary at parent-paragraph level from MuSiQue supporting paragraphs. End-to-end answer quality was not measured because the repository has no frozen QA evaluation checkpoint; no answer-quality claim is made.
- Dev was already inspected in previous project work; no dev metrics were computed in this study, and the train-only validation split is the acceptance evidence.
- Latency excludes first-query paragraph encoding (scope vectors are cached), as in the earlier latency measurement; cold model load is reported separately.
- Validation evidence shows a reliable trade-off in early ranking precision: P@1 and MRR@10 decline while set-level evidence completeness improves. The selected objective optimizes evidence completeness, not top-1 precision or answer quality.
- The tune and validation splits were built from train only after filtering exact and Jaccard>=0.90 near-duplicates against dev and across splits; the audit found zero overlaps, but near-duplicate detection is lexical and cannot catch semantic paraphrases.

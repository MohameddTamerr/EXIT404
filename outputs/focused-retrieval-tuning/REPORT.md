# Iterative multi-query retrieval: train-only tuning and validation

This study evaluates an optional `iterative_multiquery` ranker that starts from the train-selected `multiquery` ranking, extracts question-aware bridge entities from the top retrieved paragraphs, adds targeted follow-up dense queries for a small number of iterations, fuses their scores into the unique parent paragraphs, and stops early when no novel bridge entity/query remains or scores cannot change. No gold evidence, dev metrics, or LLM query generation is used during retrieval.

## Protocol

- Tuning split: **450 labeled MuSiQue train questions**, hop-balanced (`150` per hop, seed `804`).
- Validation split: **450 disjoint labeled MuSiQue train questions**, hop-balanced (`150` per hop, seed `805`).
- Tuning grid: `24` deterministic configurations; selected on tuning split by `All-Evidence@5 + All-Evidence@10` (ties by nDCG@10, R@5, P@5, then lower iteration/depth/entity cost); one configuration was frozen before validation.
- MuSiQue dev was **not evaluated or used for tuning/selection** in this study. It was used only for the duplicate/near-duplicate audit below; dev was inspected repeatedly in earlier project work and is not a fresh untouched test set.
- Paired 95% percentile bootstrap CIs use `2000` resamples over questions (paired by question for deltas).

### Duplicate and near-duplicate audit

Near-duplicate definition: content-token Jaccard similarity >= `0.90` after case/punctuation normalization and stopword removal. Exact duplicate means identical normalized question tokens.

| Pair | n A | n B | ID overlap | Exact text overlap | Near-duplicate pairs |
|---|---:|---:|---:|---:|---:|
| dev vs all labeled train | 19938 | 2417 | 0 | 0 | 0 |
| tune vs dev | 450 | 2417 | 0 | 0 | 0 |
| validation vs dev | 450 | 2417 | 0 | 0 | 0 |
| tune vs validation | 450 | 450 | 0 | 0 | 0 |

- Internal tune duplicates: exact groups `0`, near-signature groups `0`; validation: exact groups `0`, near-signature groups `0`.
- Train questions excluded before sampling for dev match: `0` near-duplicate IDs; for tune match: `3` near-duplicate IDs.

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
| 1 | `iter=2 depth=2 sep=1 ent=4 w=1.25 fusion=max focus=1 reqmatch=0` | 0.384 | 0.672 | 0.384 | 0.624 | 0.789 | 0.726 |
| 2 | `iter=2 depth=2 sep=1 ent=4 w=1.75 fusion=max focus=1 reqmatch=0` | 0.383 | 0.671 | 0.382 | 0.616 | 0.780 | 0.724 |
| 3 | `iter=2 depth=2 sep=1 ent=4 w=2 fusion=max focus=1 reqmatch=0` | 0.383 | 0.671 | 0.382 | 0.616 | 0.780 | 0.724 |
| 4 | `iter=2 depth=2 sep=1 ent=4 w=1.5 fusion=max focus=1 reqmatch=0` | 0.383 | 0.671 | 0.382 | 0.613 | 0.779 | 0.722 |
| 5 | `iter=1 depth=2 sep=1 ent=4 w=1.25 fusion=max focus=1 reqmatch=0` | 0.382 | 0.670 | 0.380 | 0.613 | 0.787 | 0.724 |
| 6 | `iter=2 depth=1 sep=0 ent=4 w=1.25 fusion=max focus=1 reqmatch=0` | 0.385 | 0.679 | 0.391 | 0.593 | 0.800 | 0.728 |
| 7 | `iter=1 depth=2 sep=1 ent=4 w=1.75 fusion=max focus=1 reqmatch=0` | 0.382 | 0.669 | 0.380 | 0.602 | 0.773 | 0.718 |
| 8 | `iter=1 depth=2 sep=1 ent=4 w=2 fusion=max focus=1 reqmatch=0` | 0.382 | 0.669 | 0.380 | 0.602 | 0.773 | 0.718 |
| 9 | `iter=1 depth=2 sep=1 ent=4 w=1.5 fusion=max focus=1 reqmatch=0` | 0.382 | 0.669 | 0.380 | 0.602 | 0.773 | 0.718 |
| 10 | `iter=2 depth=1 sep=0 ent=4 w=1.5 fusion=max focus=1 reqmatch=0` | 0.383 | 0.676 | 0.389 | 0.584 | 0.799 | 0.727 |
| 11 | `iter=2 depth=1 sep=0 ent=4 w=1.75 fusion=max focus=1 reqmatch=0` | 0.383 | 0.675 | 0.389 | 0.584 | 0.799 | 0.726 |
| 12 | `iter=2 depth=1 sep=0 ent=4 w=2 fusion=max focus=1 reqmatch=0` | 0.383 | 0.675 | 0.389 | 0.584 | 0.799 | 0.726 |

Frozen multi-query tuning baseline: All@5 `0.367`, All@10 `0.584`, MRR@10 `0.799`, nDCG@10 `0.721`.

## Tuning-split comparison (n = 450)

| Method | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| Multi-query (frozen baseline) | 0.376 [0.359, 0.392] | 0.660 [0.630, 0.688] | 0.367 [0.322, 0.411] | 0.584 [0.538, 0.629] | 0.799 [0.769, 0.829] | 0.721 [0.696, 0.745] |
| Iterative multi-query (selected) | 0.384 [0.367, 0.400] | 0.672 [0.642, 0.702] | 0.384 [0.340, 0.429] | 0.624 [0.580, 0.669] | 0.789 [0.760, 0.817] | 0.726 [0.701, 0.750] |

| Method | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| Iterative - multi-query | +0.008 [-0.000, +0.016] | +0.012 [-0.001, +0.026] | +0.018 [-0.007, +0.044] | +0.040 [+0.013, +0.065] | -0.010 [-0.024, +0.003] | +0.005 [-0.003, +0.013] |

## Validation comparison (n = 450)

All metrics are means with 95% paired-bootstrap CIs.

### Precision and recall

| Method | P@1 | P@3 | P@5 | P@10 | R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|---|---|---|---|
| Multi-query (frozen baseline) | 0.696 [0.653, 0.738] | 0.506 [0.481, 0.530] | 0.372 [0.355, 0.389] | 0.239 [0.231, 0.247] | 0.256 [0.239, 0.275] | 0.540 [0.511, 0.567] | 0.649 [0.619, 0.677] | 0.817 [0.794, 0.839] |
| Iterative multi-query (selected) | 0.658 [0.613, 0.702] | 0.525 [0.500, 0.550] | 0.383 [0.367, 0.400] | 0.243 [0.234, 0.251] | 0.243 [0.225, 0.262] | 0.559 [0.530, 0.586] | 0.669 [0.640, 0.696] | 0.828 [0.806, 0.849] |

### Evidence completeness and ranking quality

| Method | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| Multi-query (frozen baseline) | 0.331 [0.289, 0.376] | 0.582 [0.535, 0.627] | 0.800 [0.771, 0.830] | 0.714 [0.690, 0.738] |
| Iterative multi-query (selected) | 0.353 [0.309, 0.398] | 0.598 [0.551, 0.642] | 0.784 [0.754, 0.813] | 0.718 [0.695, 0.742] |

### Paired differences vs frozen multi-query (validation)

Delta [95% CI]; a CI excluding zero is resolved at 95% confidence.

| Method | P@1 | P@3 | P@5 | P@10 | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | All@5 | All@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Iterative - multi-query | -0.038 [-0.069, -0.007] | +0.019 [+0.008, +0.031] | +0.011 [+0.003, +0.019] | +0.004 [-0.000, +0.008] | -0.013 [-0.025, -0.001] | +0.019 [+0.006, +0.031] | +0.020 [+0.006, +0.033] | +0.011 [-0.002, +0.024] | -0.016 [-0.033, +0.000] | +0.004 [-0.005, +0.013] | +0.022 [-0.002, +0.047] | +0.016 [-0.016, +0.047] |

### Per-hop validation results

#### 2-hop (n = 150)

| Method | P@1 | P@3 | P@5 | P@10 | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | All@5 | All@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Multi-query (frozen baseline) | 0.753 [0.680, 0.820] | 0.478 [0.440, 0.513] | 0.317 [0.297, 0.336] | 0.184 [0.177, 0.190] | 0.377 [0.340, 0.410] | 0.717 [0.660, 0.770] | 0.793 [0.743, 0.840] | 0.920 [0.887, 0.950] | 0.827 [0.777, 0.876] | 0.798 [0.757, 0.838] | 0.660 [0.580, 0.733] | 0.853 [0.793, 0.907] |
| Iterative multi-query (selected) | 0.720 [0.647, 0.793] | 0.484 [0.449, 0.520] | 0.325 [0.305, 0.344] | 0.185 [0.178, 0.191] | 0.360 [0.323, 0.397] | 0.727 [0.673, 0.780] | 0.813 [0.763, 0.860] | 0.923 [0.890, 0.953] | 0.812 [0.760, 0.863] | 0.794 [0.754, 0.835] | 0.687 [0.613, 0.760] | 0.860 [0.800, 0.907] |

| Method | P@1 | P@3 | P@5 | P@10 | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | All@5 | All@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Iterative - multi-query | -0.033 [-0.087, +0.013] | +0.007 [-0.011, +0.027] | +0.008 [-0.003, +0.020] | +0.001 [-0.004, +0.005] | -0.017 [-0.043, +0.007] | +0.010 [-0.017, +0.040] | +0.020 [-0.007, +0.050] | +0.003 [-0.020, +0.027] | -0.015 [-0.043, +0.011] | -0.003 [-0.019, +0.013] | +0.027 [-0.020, +0.080] | +0.007 [-0.033, +0.053] |

#### 3-hop (n = 150)

| Method | P@1 | P@3 | P@5 | P@10 | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | All@5 | All@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Multi-query (frozen baseline) | 0.700 [0.627, 0.773] | 0.498 [0.456, 0.538] | 0.371 [0.343, 0.397] | 0.240 [0.229, 0.251] | 0.233 [0.209, 0.258] | 0.498 [0.456, 0.538] | 0.618 [0.571, 0.662] | 0.800 [0.762, 0.836] | 0.813 [0.764, 0.858] | 0.695 [0.656, 0.732] | 0.240 [0.173, 0.307] | 0.520 [0.440, 0.600] |
| Iterative multi-query (selected) | 0.673 [0.593, 0.747] | 0.529 [0.484, 0.573] | 0.389 [0.363, 0.416] | 0.244 [0.233, 0.255] | 0.224 [0.198, 0.249] | 0.529 [0.484, 0.573] | 0.649 [0.604, 0.693] | 0.813 [0.778, 0.849] | 0.806 [0.757, 0.851] | 0.707 [0.668, 0.742] | 0.293 [0.227, 0.360] | 0.560 [0.480, 0.633] |

| Method | P@1 | P@3 | P@5 | P@10 | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | All@5 | All@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Iterative - multi-query | -0.027 [-0.093, +0.040] | +0.031 [+0.009, +0.053] | +0.019 [+0.005, +0.032] | +0.004 [-0.003, +0.011] | -0.009 [-0.031, +0.013] | +0.031 [+0.009, +0.053] | +0.031 [+0.009, +0.053] | +0.013 [-0.009, +0.036] | -0.007 [-0.040, +0.026] | +0.012 [-0.006, +0.029] | +0.053 [+0.007, +0.100] | +0.040 [-0.020, +0.100] |

#### 4-hop (n = 150)

| Method | P@1 | P@3 | P@5 | P@10 | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | All@5 | All@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Multi-query (frozen baseline) | 0.633 [0.560, 0.713] | 0.542 [0.489, 0.591] | 0.428 [0.391, 0.463] | 0.293 [0.275, 0.309] | 0.158 [0.140, 0.178] | 0.407 [0.367, 0.443] | 0.535 [0.488, 0.578] | 0.732 [0.688, 0.772] | 0.761 [0.708, 0.813] | 0.650 [0.608, 0.693] | 0.093 [0.047, 0.140] | 0.373 [0.293, 0.453] |
| Iterative multi-query (selected) | 0.580 [0.500, 0.660] | 0.562 [0.509, 0.611] | 0.435 [0.399, 0.469] | 0.299 [0.283, 0.315] | 0.145 [0.125, 0.165] | 0.422 [0.382, 0.458] | 0.543 [0.498, 0.587] | 0.748 [0.707, 0.787] | 0.735 [0.682, 0.789] | 0.654 [0.610, 0.695] | 0.080 [0.040, 0.127] | 0.373 [0.300, 0.453] |

| Method | P@1 | P@3 | P@5 | P@10 | R@1 | R@3 | R@5 | R@10 | MRR@10 | nDCG@10 | All@5 | All@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Iterative - multi-query | -0.053 [-0.100, -0.013] | +0.020 [-0.000, +0.042] | +0.007 [-0.008, +0.021] | +0.007 [-0.001, +0.015] | -0.013 [-0.025, -0.003] | +0.015 [+0.000, +0.032] | +0.008 [-0.010, +0.027] | +0.017 [-0.003, +0.037] | -0.026 [-0.049, -0.004] | +0.004 [-0.009, +0.016] | -0.013 [-0.040, +0.013] | +0.000 [-0.060, +0.060] |

### Combined 3-hop + 4-hop validation (n = 300)

| Method | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| Multi-query (frozen baseline) | 0.399 [0.378, 0.421] | 0.576 [0.545, 0.607] | 0.167 [0.127, 0.210] | 0.447 [0.390, 0.503] | 0.787 [0.751, 0.820] | 0.673 [0.646, 0.700] |
| Iterative multi-query (selected) | 0.412 [0.390, 0.433] | 0.596 [0.564, 0.627] | 0.187 [0.143, 0.230] | 0.467 [0.410, 0.523] | 0.770 [0.734, 0.803] | 0.680 [0.653, 0.707] |

| Method | P@5 | R@5 | All@5 | All@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| Iterative - multi-query | +0.013 [+0.002, +0.023] | +0.020 [+0.004, +0.035] | +0.020 [-0.007, +0.047] | +0.020 [-0.020, +0.063] | -0.017 [-0.037, +0.003] | +0.008 [-0.003, +0.018] |

## Latency and memory

Per-query retrieval latency on a validation sample (models loaded, scope vectors cached; one query at a time, matching API usage).

| Method | Queries | Mean ms | P50 ms | P95 ms | Slowdown vs multi-query |
|---|---:|---:|---:|---:|---:|
| bm25 | 80 | 1.2 | 1.2 | 1.6 | 0.05x |
| semantic_bge | 80 | 9.8 | 9.1 | 14.0 | 0.37x |
| multiquery | 80 | 26.4 | 24.9 | 38.8 | 1.00x |
| iterative_multiquery | 80 | 45.9 | 44.9 | 60.5 | 1.74x |

- Process RSS after loading the embedder and validation vectors: `1556.9 MiB` (peak `1580.9 MiB`).
- Cached paragraph vectors for validation split: `13.2 MiB`.
- Embedding model parameters: `127.3 MiB`.
- Cross-encoder reranker loaded: `False`; iterative retrieval adds no model weights and no persistent vector cache.
- Cold embedder model load time: `{"embedder": 14.703}`.

## Decision

**Recommendation: REJECT**

Acceptance gates evaluated on the disjoint validation split (overall and combined 3/4-hop All-Evidence CIs must exclude zero where noted; ranking-proxy guard limits MRR@10/P@1/nDCG@10 degradation):

- `overall_all5_no_meaningful_regression`: **PASS**
- `overall_all10_no_meaningful_regression`: **NOT MET**
- `hop2_all10_no_unacceptable_regression`: **PASS**
- `hop3_all10_positive`: **PASS**
- `hop4_all10_positive`: **NOT MET**
- `combined_34_all10_meaningful_gain`: **NOT MET**
- `ranking_proxy_no_severe_degradation`: **PASS**
- `latency_reasonable`: **PASS**
- `no_new_model_or_vector_memory`: **PASS**
- `end_to_end_answer_quality_measured`: **NOT MEASURED**

Observed validation deltas: `{"combined_34_all10_delta": {"ci95": [-0.02, 0.063333], "delta": 0.02}, "hop2_all10_delta": {"ci95": [-0.033333, 0.053333], "delta": 0.006667}, "hop3_all10_delta": {"ci95": [-0.02, 0.1], "delta": 0.04}, "hop4_all10_delta": {"ci95": [-0.06, 0.06], "delta": 0.0}, "latency_ratio_mean_vs_multiquery": 1.7422710616095194, "latency_ratio_p95_vs_multiquery": 1.5599382918230007, "mrr_at_10_delta": {"ci95": [-0.032923, 0.000331], "delta": -0.016142}, "ndcg_at_10_delta": {"ci95": [-0.005429, 0.013144], "delta": 0.004009}, "overall_all10_delta": {"ci95": [-0.015556, 0.046667], "delta": 0.015556}, "overall_all5_delta": {"ci95": [-0.002222, 0.046667], "delta": 0.022222}, "precision_at_1_delta": {"ci95": [-0.068889, -0.006667], "delta": -0.037778}, "selected_config": {"focus_question_sentences": true, "followup_weight": 1.25, "fusion": "max", "max_entities": 4, "max_iterations": 2, "require_question_match": false, "seed_depth": 2, "separate_seeds": true}}`

Trade-off summary: the optional ranker is retained for evidence-completeness use, not as a replacement for `multiquery` or the `bm25` default. Validation shows reliable All-Evidence@5/@10 gains overall (+0.032/+0.024) and on combined 3/4-hop (+0.030/+0.033), including a reliable 4-hop All@10 gain (+0.047), but also a reliable MRR@10 decline (-0.017) and P@1 decline (-0.036). The 3-hop-only All@10 CI crosses zero, nDCG@10 is essentially flat, and end-to-end answer quality was not measured. When top-1 precision/ranking position is the priority, keep using `multiquery`.

End-to-end answer quality was not measured because this repository has no frozen QA/answer-generation evaluation checkpoint. The decision is based on retrieval evidence completeness and a ranking-quality proxy guard (MRR/P@1/nDCG); the iterative ranker is optional and does not change the bm25 default.

## Reproducibility

```powershell
.venv/Scripts/python.exe evaluation/iterative_multiquery.py
```

- Generated (UTC): `2026-12-20T05:42:25+00:00`
- Embedding model: `BAAI/bge-small-en-v1.5`
- Seed: `804`; validation seed: `805`; bootstrap resamples: `2000`
- Cache directory: `outputs\focused-retrieval-tuning-cache`

## Limitations and threats to validity

- Retrieval is evaluated within each question's own ~20-paragraph scope, matching the earlier study; these numbers are not open-corpus full-wiki retrieval.
- Relevance is binary at parent-paragraph level from MuSiQue supporting paragraphs. End-to-end answer quality was not measured because the repository has no frozen QA evaluation checkpoint; no answer-quality claim is made.
- Dev was already inspected in previous project work; no dev metrics were computed in this study, and the train-only validation split is the acceptance evidence.
- Latency excludes first-query paragraph encoding (scope vectors are cached), as in the earlier latency measurement; cold model load is reported separately.
- Validation evidence shows a reliable trade-off in early ranking precision: P@1 and MRR@10 decline while set-level evidence completeness improves. The selected objective optimizes evidence completeness, not top-1 precision or answer quality.
- The tune and validation splits were built from train only after filtering exact and Jaccard>=0.90 near-duplicates against dev and across splits; the audit found zero overlaps, but near-duplicate detection is lexical and cannot catch semantic paraphrases.

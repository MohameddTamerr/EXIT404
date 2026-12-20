# Method comparison

The chain and evidence columns use the sample listed beside the time. The tilde marks dev latency as an estimate that adds back recorded shared generation work. The holdout compares the frozen candidate and controls.

| Method | Dev final EM | Final holdout EM | Both hops | Complete evidence | Median seconds | Status |
|---|---:|---:|---:|---:|---:|---|
| [Baseline](dev/baseline.json) | 18/40 (45.0%) | [18/80 (22.5%)](holdout/baseline.json) | 13/80 (16.2%) | 57/80 (71.2%) | 1.009 (holdout) | Default |
| [Cross-encoder L6](dev/cross5.json) | 17/40 (42.5%) | [22/80 (27.5%)](holdout/cross5.json) | 15/80 (18.8%) | 63/80 (78.8%) | 2.095 (holdout) | Experimental |
| [Multi-query fusion + cross-encoder](dev/multiquery.json) | 18/40 (45.0%) | [23/80 (28.7%)](holdout/multiquery.json) | 15/80 (18.8%) | 59/80 (73.8%) | 3.542 (holdout) | Frozen candidate |
| [Base with two passages](dev/base_context.json) | 13/40 (32.5%) | Not tested | 7/40 (17.5%) | 28/40 (70.0%) | 4.866 (dev) | Experimental |
| [Three-path search](dev/beam.json) | 16/40 (40.0%) | Not tested | 8/40 (20.0%) | 27/40 (67.5%) | ~4.344 (dev) | Experimental |
| [Small with two passages](dev/context2.json) | 4/40 (10.0%) | Not tested | 2/40 (5.0%) | 19/40 (47.5%) | 2.471 (dev) | Experimental |
| [Cross-encoder L12](dev/cross12.json) | 17/40 (42.5%) | Not tested | 9/40 (22.5%) | 27/40 (67.5%) | 3.592 (dev) | Experimental |
| [Candidate scores with cross-encoder](dev/cross_rank.json) | 16/40 (40.0%) | Not tested | 8/40 (20.0%) | 27/40 (67.5%) | ~2.596 (dev) | Experimental |
| [Dense first hop + cross-encoder second hop](dev/cross_second.json) | 18/40 (45.0%) | Not tested | 9/40 (22.5%) | 28/40 (70.0%) | 1.789 (dev) | Experimental |
| [Dense k=10](dev/dense10.json) | 18/40 (45.0%) | Not tested | 9/40 (22.5%) | 32/40 (80.0%) | 1.093 (dev) | Experimental |
| [Dense k=15](dev/dense15.json) | 18/40 (45.0%) | Not tested | 9/40 (22.5%) | 35/40 (87.5%) | 1.073 (dev) | Experimental |
| [Dense k=20](dev/dense20.json) | 18/40 (45.0%) | Not tested | 9/40 (22.5%) | 40/40 (100.0%) | 0.373 (dev) | Experimental |
| [Dense k=3](dev/dense3.json) | 18/40 (45.0%) | Not tested | 9/40 (22.5%) | 28/40 (70.0%) | 1.072 (dev) | Experimental |
| [Candidate scores with dense retrieval](dev/dense_rank.json) | 16/40 (40.0%) | Not tested | 7/40 (17.5%) | 25/40 (62.5%) | 1.785 (dev) | Experimental |
| [DistilBERT extractive QA](dev/distil.json) | 9/40 (22.5%) | Not tested | 5/40 (12.5%) | 23/40 (57.5%) | 5.316 (dev) | Experimental |
| [E5-Small-v2](dev/e5.json) | 17/40 (42.5%) | Not tested | 9/40 (22.5%) | 30/40 (75.0%) | 0.915 (dev) | Experimental |
| [Extractive + FLAN agreement](dev/ensemble.json) | 14/40 (35.0%) | Not tested | 8/40 (20.0%) | 27/40 (67.5%) | 6.782 (dev) | Experimental |
| [Three-retriever fusion + cross-encoder](dev/fusion.json) | 18/40 (45.0%) | Not tested | 10/40 (25.0%) | 31/40 (77.5%) | 3.891 (dev) | Experimental |
| [BM25 + MiniLM](dev/hybrid.json) | 16/40 (40.0%) | Not tested | 9/40 (22.5%) | 31/40 (77.5%) | 0.369 (dev) | Experimental |
| [Joint final question](dev/joint.json) | 11/40 (27.5%) | Not tested | 8/40 (20.0%) | 27/40 (67.5%) | ~2.956 (dev) | Experimental |
| [Trained answer ranker](dev/learned.json) | 17/40 (42.5%) | Not tested | 9/40 (22.5%) | 27/40 (67.5%) | 5.814 (dev) | Experimental |
| [Dense first hop + multi-query second hop](dev/multiquery_second.json) | 18/40 (45.0%) | Not tested | 9/40 (22.5%) | 29/40 (72.5%) | 2.570 (dev) | Experimental |
| [Candidate scores + NLI](dev/nli.json) | 15/40 (37.5%) | Not tested | 8/40 (20.0%) | 25/40 (62.5%) | ~2.851 (dev) | Experimental |
| [Trained passage ranker](dev/passage_ranker.json) | 18/40 (45.0%) | Not tested | 9/40 (22.5%) | 28/40 (70.0%) | 1.125 (dev) | Experimental |
| [Per-hop retry](dev/retry.json) | 17/40 (42.5%) | Not tested | 8/40 (20.0%) | 27/40 (67.5%) | ~5.888 (dev) | Experimental |
| [Reader-only query rewrite](dev/rewrite_rank.json) | 14/40 (35.0%) | Not tested | 7/40 (17.5%) | 26/40 (65.0%) | 5.923 (dev) | Experimental |
| [Title-aware cross-encoder](dev/titles.json) | 16/40 (40.0%) | Not tested | 9/40 (22.5%) | 28/40 (70.0%) | 0.768 (dev) | Experimental |
| [Decoder pilot + candidate ranking](dev/tuned.json) | 16/40 (40.0%) | Not tested | 8/40 (20.0%) | 27/40 (67.5%) | 5.985 (dev) | Experimental |
| [Candidate scores + type check](dev/typed.json) | 16/40 (40.0%) | Not tested | 8/40 (20.0%) | 27/40 (67.5%) | ~2.476 (dev) | Experimental |
| [Compressed sentence windows](dev/windows.json) | 16/40 (40.0%) | Not tested | 8/40 (20.0%) | 26/40 (65.0%) | 4.103 (dev) | Experimental |

### Development detail

| Development method | Hop 1 EM | Hop 2 EM | Hop 1 recall | Hop 2 recall | Completion | Answered-only EM | Token F1 | NDCG | MRR | Raw mean s | Raw median s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [Baseline](dev/baseline.json) | 19/40 (47.5%) | 15/40 (37.5%) | 34/40 (85.0%) | 30/40 (75.0%) | 40/40 (100.0%) | 18/40 (45.0%) | 59.9% | 0.751 | 0.735 | 0.444 | 0.433 | 1637 |
| [Cross-encoder L6](dev/cross5.json) | 18/40 (45.0%) | 14/40 (35.0%) | 34/40 (85.0%) | 30/40 (75.0%) | 40/40 (100.0%) | 17/40 (42.5%) | 55.3% | 0.747 | 0.730 | 0.918 | 0.924 | 1770 |
| [Multi-query fusion + cross-encoder](dev/multiquery.json) | 19/40 (47.5%) | 15/40 (37.5%) | 36/40 (90.0%) | 32/40 (80.0%) | 40/40 (100.0%) | 18/40 (45.0%) | 58.5% | 0.801 | 0.785 | 1.311 | 1.295 | 1820 |
| [Base with two passages](dev/base_context.json) | 13/40 (32.5%) | 11/40 (27.5%) | 34/40 (85.0%) | 28/40 (70.0%) | 24/40 (60.0%) | 13/24 (54.2%) | 36.2% | 0.711 | 0.690 | 4.803 | 4.866 | 3185 |
| [Three-path search](dev/beam.json) | 16/40 (40.0%) | 13/40 (32.5%) | 34/40 (85.0%) | 29/40 (72.5%) | 40/40 (100.0%) | 16/40 (40.0%) | 50.5% | 0.720 | 0.698 | 946.882 | 1.822 | 2268 |
| [Small with two passages](dev/context2.json) | 8/40 (20.0%) | 3/40 (7.5%) | 34/40 (85.0%) | 17/40 (42.5%) | 17/40 (42.5%) | 4/17 (23.5%) | 11.4% | 0.579 | 0.559 | 2.192 | 2.471 | 2202 |
| [Cross-encoder L12](dev/cross12.json) | 19/40 (47.5%) | 14/40 (35.0%) | 34/40 (85.0%) | 30/40 (75.0%) | 40/40 (100.0%) | 17/40 (42.5%) | 57.0% | 0.749 | 0.732 | 3.600 | 3.592 | 1801 |
| [Candidate scores with cross-encoder](dev/cross_rank.json) | 17/40 (42.5%) | 13/40 (32.5%) | 34/40 (85.0%) | 29/40 (72.5%) | 40/40 (100.0%) | 16/40 (40.0%) | 50.5% | 0.727 | 0.707 | 2.265 | 2.176 | 1872 |
| [Dense first hop + cross-encoder second hop](dev/cross_second.json) | 19/40 (47.5%) | 15/40 (37.5%) | 34/40 (85.0%) | 30/40 (75.0%) | 40/40 (100.0%) | 18/40 (45.0%) | 60.7% | 0.751 | 0.735 | 1.821 | 1.789 | 1747 |
| [Dense k=10](dev/dense10.json) | 19/40 (47.5%) | 15/40 (37.5%) | 37/40 (92.5%) | 34/40 (85.0%) | 40/40 (100.0%) | 18/40 (45.0%) | 59.9% | 0.780 | 0.748 | 1.154 | 1.093 | 1640 |
| [Dense k=15](dev/dense15.json) | 19/40 (47.5%) | 15/40 (37.5%) | 39/40 (97.5%) | 36/40 (90.0%) | 40/40 (100.0%) | 18/40 (45.0%) | 59.9% | 0.793 | 0.751 | 1.128 | 1.073 | 1642 |
| [Dense k=20](dev/dense20.json) | 19/40 (47.5%) | 15/40 (37.5%) | 40/40 (100.0%) | 40/40 (100.0%) | 40/40 (100.0%) | 18/40 (45.0%) | 59.9% | 0.808 | 0.755 | 0.385 | 0.373 | 1748 |
| [Dense k=3](dev/dense3.json) | 19/40 (47.5%) | 15/40 (37.5%) | 32/40 (80.0%) | 29/40 (72.5%) | 40/40 (100.0%) | 18/40 (45.0%) | 59.9% | 0.736 | 0.727 | 1.146 | 1.072 | 1635 |
| [Candidate scores with dense retrieval](dev/dense_rank.json) | 16/40 (40.0%) | 13/40 (32.5%) | 34/40 (85.0%) | 27/40 (67.5%) | 40/40 (100.0%) | 16/40 (40.0%) | 48.8% | 0.701 | 0.681 | 1.800 | 1.785 | 1862 |
| [DistilBERT extractive QA](dev/distil.json) | 14/40 (35.0%) | 6/40 (15.0%) | 34/40 (85.0%) | 26/40 (65.0%) | 40/40 (100.0%) | 9/40 (22.5%) | 31.4% | 0.682 | 0.660 | 5.080 | 5.316 | 2206 |
| [E5-Small-v2](dev/e5.json) | 17/40 (42.5%) | 14/40 (35.0%) | 37/40 (92.5%) | 32/40 (80.0%) | 40/40 (100.0%) | 17/40 (42.5%) | 57.3% | 0.793 | 0.771 | 1.046 | 0.915 | 1905 |
| [Extractive + FLAN agreement](dev/ensemble.json) | 17/40 (42.5%) | 12/40 (30.0%) | 34/40 (85.0%) | 29/40 (72.5%) | 40/40 (100.0%) | 14/40 (35.0%) | 43.8% | 0.726 | 0.706 | 7.241 | 6.782 | 2427 |
| [Three-retriever fusion + cross-encoder](dev/fusion.json) | 19/40 (47.5%) | 15/40 (37.5%) | 37/40 (92.5%) | 32/40 (80.0%) | 40/40 (100.0%) | 18/40 (45.0%) | 58.5% | 0.814 | 0.798 | 3.822 | 3.891 | 1949 |
| [BM25 + MiniLM](dev/hybrid.json) | 20/40 (50.0%) | 13/40 (32.5%) | 35/40 (87.5%) | 34/40 (85.0%) | 40/40 (100.0%) | 16/40 (40.0%) | 55.5% | 0.771 | 0.741 | 0.402 | 0.369 | 1753 |
| [Joint final question](dev/joint.json) | 17/40 (42.5%) | 13/40 (32.5%) | 34/40 (85.0%) | 29/40 (72.5%) | 40/40 (100.0%) | 11/40 (27.5%) | 37.7% | 0.727 | 0.707 | 6.075 | 0.809 | 2238 |
| [Trained answer ranker](dev/learned.json) | 18/40 (45.0%) | 14/40 (35.0%) | 34/40 (85.0%) | 30/40 (75.0%) | 40/40 (100.0%) | 17/40 (42.5%) | 55.3% | 0.747 | 0.730 | 5.732 | 5.814 | 1865 |
| [Dense first hop + multi-query second hop](dev/multiquery_second.json) | 19/40 (47.5%) | 15/40 (37.5%) | 34/40 (85.0%) | 32/40 (80.0%) | 40/40 (100.0%) | 18/40 (45.0%) | 61.4% | 0.765 | 0.746 | 2.582 | 2.570 | 1774 |
| [Candidate scores + NLI](dev/nli.json) | 16/40 (40.0%) | 12/40 (30.0%) | 34/40 (85.0%) | 27/40 (67.5%) | 40/40 (100.0%) | 15/40 (37.5%) | 50.2% | 0.702 | 0.682 | 1.012 | 0.996 | 2284 |
| [Trained passage ranker](dev/passage_ranker.json) | 19/40 (47.5%) | 15/40 (37.5%) | 34/40 (85.0%) | 30/40 (75.0%) | 40/40 (100.0%) | 18/40 (45.0%) | 61.6% | 0.753 | 0.737 | 1.178 | 1.125 | 1635 |
| [Per-hop retry](dev/retry.json) | 17/40 (42.5%) | 14/40 (35.0%) | 34/40 (85.0%) | 30/40 (75.0%) | 40/40 (100.0%) | 17/40 (42.5%) | 53.0% | 0.732 | 0.710 | 3.006 | 2.338 | 2002 |
| [Reader-only query rewrite](dev/rewrite_rank.json) | 16/40 (40.0%) | 11/40 (27.5%) | 34/40 (85.0%) | 28/40 (70.0%) | 40/40 (100.0%) | 14/40 (35.0%) | 43.8% | 0.714 | 0.694 | 5.982 | 5.923 | 1999 |
| [Title-aware cross-encoder](dev/titles.json) | 18/40 (45.0%) | 13/40 (32.5%) | 34/40 (85.0%) | 30/40 (75.0%) | 40/40 (100.0%) | 16/40 (40.0%) | 52.8% | 0.755 | 0.740 | 0.776 | 0.768 | 1764 |
| [Decoder pilot + candidate ranking](dev/tuned.json) | 19/40 (47.5%) | 13/40 (32.5%) | 34/40 (85.0%) | 29/40 (72.5%) | 40/40 (100.0%) | 16/40 (40.0%) | 52.5% | 0.727 | 0.707 | 5.863 | 5.985 | 2169 |
| [Candidate scores + type check](dev/typed.json) | 17/40 (42.5%) | 13/40 (32.5%) | 34/40 (85.0%) | 29/40 (72.5%) | 40/40 (100.0%) | 16/40 (40.0%) | 50.5% | 0.727 | 0.707 | 0.473 | 0.403 | 1867 |
| [Compressed sentence windows](dev/windows.json) | 16/40 (40.0%) | 13/40 (32.5%) | 34/40 (85.0%) | 29/40 (72.5%) | 40/40 (100.0%) | 16/40 (40.0%) | 44.9% | 0.723 | 0.703 | 4.424 | 4.103 | 1993 |

### Two-question smoke test

[SmolLM2-135M](smoke/smol.json) completed 0/2 questions, with 0/2 final matches and 9.092 mean seconds per question. It did not enter selection.

# EXIT404 Multi-Hop Accuracy Study

Keep the production default. The five-passage cross-encoder was the strongest eligible development option and improved the frozen holdout from **15/40 to 17/40** final exact matches. It also improved fully correct chains from **11/40 to 13/40**, with the same 39/40 completion. Three questions improved and one regressed. The mean CPU time went from 0.512 to 0.991 seconds, so the method stays experimental pending a larger paired test.

## Objective and protocol

EXIT404 uses MiniLM embeddings and FAISS to find clues in the active scope. FLAN-T5-Small answers each supplied subquestion from retrieved text. The next hop substitutes the generated answer into its query. A short string appearing in a passage is the baseline grounding check.

The [previous benchmark](../multi_hop_results/README.md) measured 7/20 final exact matches (EM) for the baseline and 9/20 with sentence-pair ranking and ten passages. Both scored 4/20 on the earlier development sample. This study reproduced 7/20 with the earlier rule. MuSiQue's published normalization and final-answer aliases credit one more answer, giving 8/20. The old score is saved alongside the official-style score. Hop EM uses each hop's single annotated answer. [MuSiQue answer metric](https://github.com/StonyBrookNLP/musique/blob/main/metrics/answer.py) and [official evaluator](https://github.com/StonyBrookNLP/musique/blob/main/evaluate_v1.0.py).

The [seed-404 split manifest](split.json) fixes three disjoint groups. Diagnosis uses the original 20 training questions. Method selection uses the previous 20 development questions and four additional ones. The final local holdout uses 40 other labeled MuSiQue-Ans development questions. The local official test split has 2,459 rows without answers or decompositions. The holdout therefore measures this pipeline on reserved labeled questions with supplied subquestions. Only development results were used to select the method. Predictions receive no answer or support annotations in autonomous runs.

## Error analysis

The [per-question audit](error_audit.csv) records baseline queries, answers, selected passage IDs, support ranks, and hop-level failures for the original 20 and the earlier development 20. On the original 20, 9 of 12 final misses under the official-style scorer still had complete evidence somewhere in the retrieved passages. Across 40 hops, five misses lacked the annotated passage, ten chose a different passage despite retrieving the annotation, and eleven chose a wrong answer from the annotated source. Four final answers matched even though a hop failed exact match. Ten questions had misses at both hops, a signal of possible propagation. Every emitted baseline span appeared literally in its selected source.

- **Wrong entity.** The Collegian passage gives 1963 for the newsletter. The question asks about the university, whose passage gives 1960.
- **Wrong span or relation.** Even with the annotated passage, the model returned 1999 for the creation of the East of England. The passage gives 1994 for creation and 1999 for adoption in statistics.
- **Propagation.** For Hertfordshire, hop 1 returned England for East of England. The second search then used the broader entity.
- **Formatting and ambiguity.** Article and alias rules change some exact matches. A shortened entity may still point to the right place, and passages sometimes describe several plausible dates or entities. A wrong hop EM alone cannot establish why the model got the final answer.
- **Decomposition.** There were 52 symbolic subquestions across the 44 diagnostic and development questions. All supplied placeholder references pointed to earlier hops.

The [oracle diagnostic](diagnostic/oracle.json) supplied the annotated paragraph at each hop and still generated its own intermediate answer. It scored 15/20 final EM and 8/20 fully correct chains, versus 8/20 and 4/20 for the autonomous baseline. Completion was 19/20. The five remaining misses show the limits of passage selection alone. Oracle predictions are diagnostic and were excluded from selection.

## What was tested

The first CPU runs covered the oracle, extractive QA, candidate ranking and branching, BM25/RRF, and per-hop retries. Cached retrieval and generation took tens of seconds per 24-question run. More expensive comparisons were bounded to three paths or one retry. TinyRoBERTa uses a roughly 326 MB checkpoint. The installed Transformers version led us to use its passage logits and null score directly. [TinyRoBERTa files](https://huggingface.co/deepset/tinyroberta-squad2/tree/main).

| Method | Implementation |
|---|---|
| Depth and hybrid retrieval | Compare 3, 5, 10, and 15 passages. BM25 ranks lexical matches. RRF sums the two reciprocal ranks with a constant of 60. |
| Sentence ranking | Score adjacent sentence pairs with MiniLM and rank each passage by its strongest pair. The answer model sees the full passage. |
| Cross-encoder | Score the question and passage together, then keep five. Candidate pools of five and ten test placement and cost. |
| Alternative embeddings | E5-Small-v2 embeds scoped passages once before timing and ranks by cosine similarity. It uses the documented query and passage prefixes. [E5 model card](https://huggingface.co/intfloat/e5-small-v2) |
| Extractive QA | TinyRoBERTa searches spans up to 20 tokens and abstains when the best span fails to beat the null score. Each hop starts from the same retrieval method. A different generated hop 1 answer can change the hop 2 query. |
| Entity and agreement | Boost a span when its sentence names a multiword entity in the question. The agreement variant sums confidence across distinct passages that return the same answer. |
| Three-path search | Try up to three distinct first-hop spans. Choose the path with the highest product of the two span scores. |
| Self-correction | Retry once with up to ten passages and a symbolic-query rewrite when the span model abstains or its score is below 0.25. |
| Prompts and models | Compare symbolic rewrites, a question-first FLAN prompt, and FLAN-T5-Base with the original FLAN setup. Prompt text and decoding settings are saved in each run. |

## Development results

Both tables cover the same 24 questions. Evidence recall checks the annotated paragraph for each hop. Complete evidence checks the union across hops. Support MRR averages reciprocal annotated passage rank over both hops and counts missing passages as zero. Timing excludes setup. Peak MiB is the largest process RSS sample observed at question boundaries, so it can miss brief allocations and includes earlier models retained by the same worker.

| Method | Hop 1 EM | Hop 2 EM | Final EM | Both hops | Completed | Answered EM | Token F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Baseline, Small, k=5](dev/baseline.json) | 8/24 (33.3%) | 5/24 (20.8%) | 6/24 (25.0%) | 2/24 (8.3%) | 24/24 (100.0%) | 6/24 (25.0%) | 28.3% |
| [Extractive spans](dev/extractive.json) | 7/24 (29.2%) | 1/24 (4.2%) | 2/24 (8.3%) | 1/24 (4.2%) | 8/24 (33.3%) | 2/8 (25.0%) | 10.0% |
| [Entity-aware spans](dev/entity.json) | 7/24 (29.2%) | 1/24 (4.2%) | 2/24 (8.3%) | 1/24 (4.2%) | 8/24 (33.3%) | 2/8 (25.0%) | 10.0% |
| [Three candidate paths](dev/beam.json) | 7/24 (29.2%) | 1/24 (4.2%) | 2/24 (8.3%) | 1/24 (4.2%) | 8/24 (33.3%) | 2/8 (25.0%) | 10.0% |
| [BM25](dev/bm25.json) | 4/24 (16.7%) | 4/24 (16.7%) | 4/24 (16.7%) | 2/24 (8.3%) | 24/24 (100.0%) | 4/24 (16.7%) | 16.7% |
| [Dense + BM25 RRF](dev/hybrid.json) | 8/24 (33.3%) | 6/24 (25.0%) | 6/24 (25.0%) | 3/24 (12.5%) | 24/24 (100.0%) | 6/24 (25.0%) | 28.7% |
| [Rewrite + extractive](dev/extract_rewrite.json) | 10/24 (41.7%) | 3/24 (12.5%) | 4/24 (16.7%) | 3/24 (12.5%) | 10/24 (41.7%) | 4/10 (40.0%) | 18.3% |
| [Per-hop span retry](dev/retry.json) | 8/24 (33.3%) | 1/24 (4.2%) | 2/24 (8.3%) | 1/24 (4.2%) | 12/24 (50.0%) | 2/12 (16.7%) | 10.0% |
| [Dense k=3](dev/k3.json) | 8/24 (33.3%) | 5/24 (20.8%) | 6/24 (25.0%) | 2/24 (8.3%) | 24/24 (100.0%) | 6/24 (25.0%) | 28.3% |
| [Dense k=10](dev/k10.json) | 8/24 (33.3%) | 5/24 (20.8%) | 6/24 (25.0%) | 2/24 (8.3%) | 24/24 (100.0%) | 6/24 (25.0%) | 28.3% |
| [Dense k=15](dev/k15.json) | 8/24 (33.3%) | 5/24 (20.8%) | 6/24 (25.0%) | 2/24 (8.3%) | 24/24 (100.0%) | 6/24 (25.0%) | 28.3% |
| [Sentence ranking, k=10](dev/sentence.json) | 8/24 (33.3%) | 4/24 (16.7%) | 5/24 (20.8%) | 1/24 (4.2%) | 24/24 (100.0%) | 5/24 (20.8%) | 23.8% |
| [Cross-encoder pool 5](dev/cross5.json) | 10/24 (41.7%) | 7/24 (29.2%) | 8/24 (33.3%) | 4/24 (16.7%) | 24/24 (100.0%) | 8/24 (33.3%) | 37.4% |
| [Cross-encoder pool 10](dev/cross10.json) | 10/24 (41.7%) | 7/24 (29.2%) | 8/24 (33.3%) | 4/24 (16.7%) | 24/24 (100.0%) | 8/24 (33.3%) | 40.4% |
| [Rewrite + Small](dev/rewrite.json) | 11/24 (45.8%) | 4/24 (16.7%) | 5/24 (20.8%) | 2/24 (8.3%) | 24/24 (100.0%) | 5/24 (20.8%) | 24.8% |
| [Question-first FLAN prompt](dev/focused.json) | 6/24 (25.0%) | 2/24 (8.3%) | 2/24 (8.3%) | 1/24 (4.2%) | 24/24 (100.0%) | 2/24 (8.3%) | 10.0% |
| [E5-Small-v2](dev/e5.json) | 9/24 (37.5%) | 7/24 (29.2%) | 8/24 (33.3%) | 3/24 (12.5%) | 24/24 (100.0%) | 8/24 (33.3%) | 37.4% |
| [FLAN-T5-Base](dev/base.json) | 10/24 (41.7%) | 2/24 (8.3%) | 2/24 (8.3%) | 2/24 (8.3%) | 19/24 (79.2%) | 2/19 (10.5%) | 11.2% |
| [Span agreement](dev/agreement.json) | 7/24 (29.2%) | 1/24 (4.2%) | 2/24 (8.3%) | 1/24 (4.2%) | 8/24 (33.3%) | 2/8 (25.0%) | 10.0% |
| [Cross-encoder pool 10 + spans](dev/cross_extract.json) | 7/24 (29.2%) | 1/24 (4.2%) | 2/24 (8.3%) | 0/24 (0.0%) | 11/24 (45.8%) | 2/11 (18.2%) | 10.0% |

| Method | Hop 1 recall | Hop 2 recall | Complete evidence | Support MRR | Calls | Mean s | Median s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Baseline, Small, k=5](dev/baseline.json) | 21/24 (87.5%) | 19/24 (79.2%) | 18/24 (75.0%) | 0.6656 | 2 | 0.518 | 0.465 | 1634 |
| [Extractive spans](dev/extractive.json) | 21/24 (87.5%) | 11/24 (45.8%) | 14/24 (58.3%) | 0.5476 | 1.62 | 1.278 | 1.265 | 1692 |
| [Entity-aware spans](dev/entity.json) | 21/24 (87.5%) | 11/24 (45.8%) | 14/24 (58.3%) | 0.5476 | 1.62 | 1.256 | 1.249 | 1684 |
| [Three candidate paths](dev/beam.json) | 21/24 (87.5%) | 11/24 (45.8%) | 14/24 (58.3%) | 0.5486 | 1.88 | 1.501 | 1.226 | 1701 |
| [BM25](dev/bm25.json) | 19/24 (79.2%) | 8/24 (33.3%) | 9/24 (37.5%) | 0.4017 | 2 | 0.497 | 0.497 | 1633 |
| [Dense + BM25 RRF](dev/hybrid.json) | 21/24 (87.5%) | 15/24 (62.5%) | 16/24 (66.7%) | 0.6285 | 2 | 0.523 | 0.469 | 1641 |
| [Rewrite + extractive](dev/extract_rewrite.json) | 22/24 (91.7%) | 15/24 (62.5%) | 17/24 (70.8%) | 0.5962 | 1.79 | 1.376 | 1.488 | 2010 |
| [Per-hop span retry](dev/retry.json) | 23/24 (95.8%) | 14/24 (58.3%) | 17/24 (70.8%) | 0.5829 | 2.5 | 4.566 | 4.123 | 2083 |
| [Dense k=3](dev/k3.json) | 20/24 (83.3%) | 18/24 (75.0%) | 17/24 (70.8%) | 0.6562 | 2 | 0.539 | 0.485 | 1631 |
| [Dense k=10](dev/k10.json) | 23/24 (95.8%) | 22/24 (91.7%) | 22/24 (91.7%) | 0.6791 | 2 | 0.522 | 0.461 | 1633 |
| [Dense k=15](dev/k15.json) | 23/24 (95.8%) | 23/24 (95.8%) | 23/24 (95.8%) | 0.6808 | 2 | 0.538 | 0.495 | 1638 |
| [Sentence ranking, k=10](dev/sentence.json) | 23/24 (95.8%) | 23/24 (95.8%) | 22/24 (91.7%) | 0.6591 | 2 | 2.04 | 2.036 | 1709 |
| [Cross-encoder pool 5](dev/cross5.json) | 21/24 (87.5%) | 19/24 (79.2%) | 18/24 (75.0%) | 0.7483 | 2 | 0.923 | 0.979 | 1765 |
| [Cross-encoder pool 10](dev/cross10.json) | 22/24 (91.7%) | 20/24 (83.3%) | 20/24 (83.3%) | 0.7705 | 2 | 1.528 | 1.607 | 1790 |
| [Rewrite + Small](dev/rewrite.json) | 22/24 (91.7%) | 20/24 (83.3%) | 20/24 (83.3%) | 0.6892 | 2 | 0.531 | 0.47 | 1755 |
| [Question-first FLAN prompt](dev/focused.json) | 21/24 (87.5%) | 17/24 (70.8%) | 17/24 (70.8%) | 0.6125 | 2 | 0.541 | 0.442 | 1755 |
| [E5-Small-v2](dev/e5.json) | 23/24 (95.8%) | 20/24 (83.3%) | 19/24 (79.2%) | 0.7368 | 2 | 0.538 | 0.542 | 1828 |
| [FLAN-T5-Base](dev/base.json) | 21/24 (87.5%) | 18/24 (75.0%) | 18/24 (75.0%) | 0.6281 | 1.96 | 1.637 | 1.356 | 2459 |
| [Span agreement](dev/agreement.json) | 21/24 (87.5%) | 11/24 (45.8%) | 14/24 (58.3%) | 0.5476 | 1.62 | 1.271 | 1.29 | 2823 |
| [Cross-encoder pool 10 + spans](dev/cross_extract.json) | 22/24 (91.7%) | 14/24 (58.3%) | 16/24 (66.7%) | 0.6611 | 1.67 | 2.246 | 2.65 | 2924 |

- Depth changed no final prediction, even though complete evidence rose from 17/24 at three passages to 23/24 at fifteen. RRF matched baseline final accuracy and added one correct chain. BM25 alone lost two final matches.
- Both cross-encoder pools scored 8/24 final EM and 4/24 full chains. Pool 10 improved support placement and coverage but took 1.607 seconds per question at the median versus 0.979 for pool 5. E5 reached the same final EM with three chains and needed 58 seconds of indexing and warmup for these scopes.
- Span extraction completed 8/24. The entity bonus and candidate search left its final EM unchanged. Only four questions produced multiple candidate paths, and those paths did not yield multiple distinct nonempty final answers. Query rewriting raised extractive EM to 4/24 and completion to 10/24. The retry recovered four completions and no additional correct final answers, using 2.5 retrieval calls per question on average. Agreement and a cross-encoder pool did not improve extractive final EM.
- Span scores were weak confidence signals in this small sample. Of eight answered questions, one of four below the median final-span score of 0.843 was correct, and one of four at or above it was correct. These scores are not calibrated probabilities.
- The normal-language rewrite for FLAN improved hop 1 EM from 8/24 to 11/24 and reduced final EM from 6/24 to 5/24. Sentence reranking improved evidence coverage and reduced final EM to 5/24. Base and the question-first prompt scored 2/24 final EM.
- The frozen rule required at least 90% completion and baseline-level full chains. It ranked candidates by final EM, chain EM, then median time. Pool 5 won on latency after tying pool 10 on both accuracy metrics. E5 had one fewer correct chain. [Frozen selection](selection.json).

![Development accuracy versus CPU latency](dev_accuracy_latency.png)

## Final holdout

The single final comparison used the frozen baseline and cross-encoder pool 5 on the same 40 reserved questions. All answer and evidence annotations were used after prediction.

| Method | Hop 1 EM | Hop 2 EM | Final EM | Legacy final EM | Both hops | Answered EM | Token F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Baseline](holdout/baseline.json) | 25/40 (62.5%) | 12/40 (30.0%) | 15/40 (37.5%) | 12/40 (30.0%) | 11/40 (27.5%) | 15/39 (38.5%) | 45.0% |
| [Cross-encoder pool 5](holdout/cross5.json) | 26/40 (65.0%) | 15/40 (37.5%) | 17/40 (42.5%) | 15/40 (37.5%) | 13/40 (32.5%) | 17/39 (43.6%) | 46.4% |

| Method | Hop 1 recall | Hop 2 recall | Complete evidence | Completed | Support MRR | Mean s | Median s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 38/40 (95.0%) | 33/40 (82.5%) | 31/40 (77.5%) | 39/40 (97.5%) | 0.7206 | 0.512 | 0.446 | 1645 |
| Cross-encoder pool 5 | 38/40 (95.0%) | 33/40 (82.5%) | 32/40 (80.0%) | 39/40 (97.5%) | 0.7519 | 0.991 | 0.930 | 1762 |

| Question ID | Baseline answer | Reranked answer | Accepted answer | Change |
|---|---|---|---|---|
| 2hop__126188_396277 | Sketches | Doctor De Soto | Doctor De Soto | Gain |
| 2hop__75207_7363 | 02:00 | 24:00 | 24:00 | Gain |
| 2hop__161872_21567 | the composer | John Kukuzelis | John Kukuzelis | Gain |
| 2hop__15650_77173 | Oklahoma | Kansas | northeastern Oklahoma, with Oklahoma as an alias | Loss |

The net gain was five percentage points. Only four questions changed correctness, and the two-sided exact paired test on the gains and losses gave p = 0.625. This is weak evidence for a repeatable final-accuracy gain. The same cross-encoder improved annotated evidence placement and got two more chains right, while mean latency increased by 0.479 seconds. The [full paired comparison](per_question_comparison.csv) includes every development method and all 40 holdout rows for both configurations.

**Discussion example.** Both methods identified William Steig on the first hop of the Doctor De Soto question. The reranker moved a more useful passage up before FLAN answered the second hop. Conversely, the Ozarks example shows how improving the first-hop entity can still lead to a wrong final answer. Both-hop EM and final EM measure different parts of the system.

## Limits and experiments left open

- **Not tested.** Multi-query retrieval, MMR, independent sentence-window extraction, and a second alternative embedding family such as BGE. The sentence experiment used windows to rank passages.
- **Not tested.** FLAN-T5-Large, larger or alternative extractors, answer-type filters, and combined top-two paragraph prompts. The earlier [benchmark](../multi_hop_results/README.md) records a FLAN yes/no verifier that tied the baseline on the diagnostic sample.
- **Not tested.** Dedicated NLI, contradiction-triggered backtracking, an explicit entity linker, a separately trained chain validator, and more adaptive policies. The bounded beam, entity rule, agreement, and retry runs covered simpler versions.
- **Not tested.** Fine-tuning, learned reranking, distillation, or LoRA. The local training export has 19,938 questions and about 46,600 annotated hops. At an assumed 0.05–0.20 CPU seconds per example, two passes would take about 1.3–5.2 hours before setup or evaluation. FP32 weights, gradients, and Adam state for a 326 MB model alone require about 1.3 GB before activations. These are planning estimates.

The samples are small, restricted to two hops, and use the supplied decomposition and question scope. The holdout checks how the development choice transfers to other questions. MuSiQue includes questions composed from datasets such as SQuAD, and the span model was fine-tuned on SQuAD 2. Related single-hop questions may have appeared during pretraining. [MuSiQue data usage caution](https://github.com/StonyBrookNLP/musique#data).

## Reproduce the study

Use the project's virtual environment and Notebook 05/06 artifacts. The official-style scores also need the raw MuSiQue aliases. The runs used two CPU threads on an Intel Core i5-10300H with Python 3.13.15, CPU PyTorch 2.15.0, Transformers 5.27.1, Sentence Transformers 6.3.0, FAISS CPU 1.16.1, and rank-bm25 0.2.2. The figure uses Matplotlib. To run offline, cache the models named in the run configurations first. The holdout command reuses the saved frozen results on later calls.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m evaluation.research_benchmark prepare
.\.venv\Scripts\python.exe -X utf8 -m evaluation.research_benchmark diagnostic baseline oracle
.\.venv\Scripts\python.exe -X utf8 -m evaluation.research_benchmark dev baseline extractive entity beam
.\.venv\Scripts\python.exe -X utf8 -m evaluation.research_benchmark dev bm25 hybrid extract_rewrite retry
.\.venv\Scripts\python.exe -X utf8 -m evaluation.research_benchmark dev k3 k10 k15 sentence cross5 cross10 rewrite focused
.\.venv\Scripts\python.exe -X utf8 -m evaluation.research_benchmark dev e5 base agreement cross_extract
.\.venv\Scripts\python.exe -X utf8 -m evaluation.research_audit
.\.venv\Scripts\python.exe -X utf8 -m evaluation.research_benchmark freeze
.\.venv\Scripts\python.exe -X utf8 -m evaluation.research_benchmark holdout
.\.venv\Scripts\python.exe -X utf8 -m evaluation.research_analysis
.\.venv\Scripts\python.exe -m pytest tests -v
```

The [runner](../research_benchmark.py) fixes samples, runs the selected method, and attaches scores after prediction. The [experimental methods](../research_methods.py) implement retrieval and answer selection functions. The [metrics](../research_metrics.py) count answer matches and evidence coverage. The [audit](../research_audit.py) links baseline errors to the passages, and the [analysis](../research_analysis.py) generates the comparison CSV and figure.

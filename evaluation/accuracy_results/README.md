# EXIT404 Maximum Accuracy Study

Multi-query retrieval scored **23/80 (28.75%)** on the reserved questions. It led the three final methods by one answer over the five-passage cross-encoder and five over the baseline. This result falls short of the 50%, 60%, and 70% targets. The paired study leaves the improvement uncertain, and the candidate takes about 3.5 times the baseline median time. The game uses the baseline.

## Protocol and resources

The [previous study](../research_results/README.md) found 15/40 final matches for the baseline and 17/40 for the five-passage cross-encoder. That 40-question set is historical evidence in this study. It was never reused to select a method.

The [split manifest](split.json) reserves 40 fresh development questions and 80 fresh holdout questions before experimentation. It excludes earlier question IDs, component question IDs, and exact normalized indexed passage chunks. The holdout is also disjoint from the 40 development questions under those checks. The rule removes 516 of the 1,188 remaining two-hop development questions before the final development/holdout split. These are local MuSiQue-Ans questions with supplied decompositions and question-scoped distractors. The published test export in the workspace has neither answer labels nor decompositions. The same checks passed for all three training samples. [Separation check](separation_check.json).

This study keeps the [MuSiQue answer metric](https://github.com/StonyBrookNLP/musique/blob/main/metrics/answer.py) and the previous benchmark's scoring definitions. Final EM and token F1 include official aliases. Hop EM uses the supplied annotation for that hop. All autonomous predictions receive only the question, supplied subquestions, and scoped passages. The original 20-question diagnosis is the only group where oracle callbacks can supply annotations.

The machine has an Intel i5-10300H, 32 GB RAM, and a GTX 1650 with 4 GB VRAM. The installed PyTorch is CPU-only. Runs use two Torch threads and deterministic decoding. The new local weights were 283 MB for the NLI verifier, about 261 MB for DistilBERT, 269 MB for the compact instruction reader, and 133 MB for the 12-layer cross-encoder. Only the selected Safetensors file and model metadata were fetched for each model. [NLI checkpoint](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall/tree/main) · [DistilBERT checkpoint](https://huggingface.co/distilbert/distilbert-base-cased-distilled-squad/tree/main) · [Compact instruction checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/main) · [MiniLM-L12 checkpoint](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L12-v2/tree/main).

## Root-cause audit

The [historical error audit](prior_errors.csv) lists 148 prediction rows. Each miss gets a primary observable failure at the first incorrect hop. The audit records prior query text, source IDs, support rank, whether the emitted answer appears literally, and whether the selected prompt exceeded 512 tokens. [Audit totals](audit_summary.json).

| Historical condition | Final misses | Misses with complete retrieved evidence |
|---|---:|---:|
| Original 20, baseline | 12 | 9 |
| Earlier development, baseline | 18 | 12 |
| Earlier development, cross-encoder | 16 | 10 |
| Earlier holdout, baseline | 25 | 16 |
| Earlier holdout, cross-encoder | 23 | 15 |

For the earlier 40-question baseline, 10 primary misses had the annotated passage below the chosen source, 10 extracted a wrong answer from the annotated source, four lacked that passage, and one chose another source despite an earlier annotated passage. None of the audited selected-source prompts exceeded 512 tokens or contained an unresolved numeric placeholder. On this evidence, candidate selection and extraction take priority over a larger context window. A wrong intermediate and wrong final answer indicate possible propagation. They do not establish a causal link for every question.

The audit distinguishes literal support from factual support. In The Collegian example, the passage contains 1963, but that date describes the publication rather than the university. The correct university date is 1960. An answer can also miss under old scoring and match an accepted alias. The CSV records these cases separately. Ambiguity, conflicting facts, and prompt sensitivity need case-level evidence before they can be assigned as causes.

## Experiment priorities

| Priority | Experiment | Failure addressed | Resource limit |
|---|---|---|---|
| 1 | Candidate scoring, answer type checks, and entailment | A literal answer from the wrong source can pass the baseline check | One batch over five scoped passages per hop |
| 1 | Joint evidence and bounded branching | A weak first-hop answer can steer the next search | At most three first-hop candidates |
| 1 | Extractive QA and recovery | The generator may skip a plausible exact span or abstain | A compact local reader and one bounded retry |
| 2 | Depth, multi-query fusion, titles, and cross-encoder comparison | The right passage may be absent or ranked below a distractor | Scoped candidates only, no global reindex |
| 2 | Sentence windows, alternative prompts, and reader comparison | A full passage may distract the reader or expose ambiguous spans | Two prompt passages or a small local model |
| 3 | Trained answer and passage selectors | A hand-chosen score may rank the wrong answer or passage first | Fit five answer weights on 48 training questions and seven passage weights on 120 |
| 3 | Small decoder pilot | The candidate pool can omit the correct answer entirely | At most 24 updates on the last decoder block, with a process CPU-time cap |
| 3 | Large model training and large retrieval stacks | Longer-term model and retrieval limits | No multi-hour training or large downloads |

## Diagnostics

| Original 20 questions | Final EM | Both hops | Complete evidence |
|---|---:|---:|---:|
| [Autonomous baseline](diagnostic/baseline.json) | 8/20 (40%) | 4/20 | 17/20 |
| [Oracle rank among retrieved passages](diagnostic/oracle_rank.json) | 14/20 (70%) | 7/20 | 19/20 |
| [Oracle first-hop answer](diagnostic/oracle_hop1.json) | 10/20 (50%) | 10/20 | 20/20 |
| [Oracle passages at both hops](diagnostic/oracle_passage.json) | 15/20 (75%) | 8/20 | 19/20 |

The autonomous replay reproduced both the official 8/20 result and the legacy 7/20. Oracle ranking changes only the order among retrieved passages. Oracle first hop supplies the labeled intermediate answer, and oracle passage supplies each annotated passage. These scores diagnose separate bottlenecks. They are excluded from the autonomous target and method selection.

The [index check](index_check.json) found 527,732 FAISS vectors and matching lookup rows. All 64 sampled vector norms were within about 1.2e-7 of one. Inner product and cosine gave the same top-five rankings for the eight test queries constructed from sampled vectors. With normalized queries and documents, replacing inner product with cosine is therefore equivalent up to numerical precision.

For the development cut, the correct first-hop annotation appeared among the five FLAN candidates on 19/40 questions. The correct second-hop annotation appeared on 16/40 with cross-encoder retrieval and token-score selection. Those candidate-set checks were made after prediction. Better scoring alone can only choose among the candidates already generated.

## Development and final comparison

Thirty methods completed the 40-question development benchmark. Eligible candidates had at least 90% answer completion and at least the baseline's nine correct chains. Selection used final EM first, then chain EM, then median time per question. Multi-query and three-retriever fusion had 18/40 final matches and 10/40 correct chains. Multi-query had the lower dev median, 1.295 s versus 3.891 s. It fixed one baseline final answer and lost one. Only this method, the baseline, and the previous cross-encoder entered the reserved run. [Frozen selection](selection.json) · [All measured methods](method_comparison.md).

### Reserved 80 questions

| Method | Final EM | Token F1 | Hop 1 EM | Hop 2 EM | Both hops correct | Both passages retrieved | Both passages cited | Completion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Baseline](holdout/baseline.json) | 18/80 (22.50%) | 29.96% | 44/80 | 16/80 | 13/80 | 57/80 | 32/80 | 78/80 |
| [Cross-encoder L6](holdout/cross5.json) | 22/80 (27.50%) | 35.16% | 50/80 | 19/80 | 15/80 | 63/80 | 41/80 | 78/80 |
| [Multi-query + L6](holdout/multiquery.json) | 23/80 (28.75%) | 36.96% | 50/80 | 20/80 | 15/80 | 59/80 | 42/80 | 79/80 |

| Method | Hop 1 recall | Hop 2 recall | Support MRR | Support nDCG | Answered-only EM |
|---|---:|---:|---:|---:|---:|
| Baseline | 74/80 | 56/80 | 0.669 | 0.705 | 18/78 |
| Cross-encoder L6 | 74/80 | 62/80 | 0.724 | 0.755 | 22/78 |
| Multi-query + L6 | 74/80 | 61/80 | 0.728 | 0.757 | 23/79 |

Evidence coverage counts both annotated passages anywhere in the retrieved set. Citations count both annotated passages among the sources selected for their hops. The baseline, cross-encoder, and multi-query method missed 39, 41, and 36 final answers, respectively, on questions where they had already found both passages. [Evidence checks](evidence_checks.json).

| Method | Mean wall s | Median wall s | Mean retrieval and ranking s | Mean generation s | Mean CPU s | Setup s | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 1.210 | 1.009 | 0.066 | 1.143 | 2.332 | 5.995 | 1,646 |
| Cross-encoder L6 | 2.235 | 2.095 | 1.188 | 1.047 | 4.323 | 2.978 | 1,765 |
| Multi-query + L6 | 3.599 | 3.542 | 2.617 | 0.982 | 7.079 | 3.793 | 1,818 |

The three conditions ran sequentially in one process. Setup includes warm-up and any newly loaded models. Peak RSS is the largest sample taken after a question, including models already loaded by the process. The final runs used no shared generation cache. On eight development questions, multi-query spent 0.169 s per question retrieving candidates, 2.420 s reranking, and 1.014 s generating and checking the answer. The five-passage L6 reranker spent 1.103 s on ranking. [Component profile](component_profile.json).

### Paired results

| Final EM comparison | Fixed answers | Lost answers | Difference | 95% paired bootstrap | Exact McNemar p |
|---|---:|---:|---:|---:|---:|
| Multi-query vs baseline | 6 | 1 | +6.25 pp | 0 to +12.50 pp | 0.125 |
| Multi-query vs L6 | 1 | 0 | +1.25 pp | 0 to +3.75 pp | 1.000 |
| L6 vs baseline | 5 | 1 | +5.00 pp | 0 to +11.25 pp | 0.219 |

The bootstrap resampled the same 80 matched question pairs 10,000 times. All final EM intervals include zero. The candidate gained four full chains and lost two against the baseline, for +2.50 points with a 95% interval from −3.75 to +8.75 points and exact McNemar p = 0.688. Its full-chain correctness matched L6 on every question. [Paired statistics](uncertainty.json).

| Example question | Baseline | L6 | Multi-query | Accepted answer |
|---|---|---|---|---|
| `2hop__31326_31270`, distance from Nashville | 601,222 | 45 | 45 | 45 |
| `2hop__384238_74735`, Paul McCartney song | The Beatles | Because | Hey Jude | Hey Jude |
| `2hop__401710_456439`, producer's spouse | Helen Mirren | Kathy Bates | Kathy Bates | Helen Mirren |

The [paired audit](paired_predictions.csv) gives each final change, hop answers, support rank, and primary observation. The [failure counts](failure_counts.json) summarize all development and holdout misses. Among holdout misses, selecting the wrong answer from an annotated source was the primary observation on 25 baseline questions and 30 multi-query questions. Finding the annotated passage below the selected source was primary on 26 baseline questions and 17 multi-query questions. The remaining misses came from absent support, abstention, or selecting a different source despite available support.

## Experiment findings

Multi-query retrieval improved both-hop accuracy over the baseline by two questions. It cited both annotated paragraphs on 10 more questions than the baseline and one more than the L6 control, while retrieving both on four fewer than L6. The candidate's one-answer lead over L6 is smaller than the uncertainty in the paired estimate. The study supports further reader work before game integration.

- **Retrieval depth.** Every MiniLM depth produced the exact same final answer strings on all 40 development questions. Complete retrieved evidence rose from 28/40 at k=5 to 40/40 at k=20. The baseline reader takes the first answer with literal evidence, so additional passages below that source can raise recall while leaving its answer unchanged.
- **Multi-query retrieval.** Run the supplied subquestion, a natural-language rewrite when it differs, and the original two-hop question through MiniLM. Combine the rankings by reciprocal rank, remove duplicates by document ID, rerank the top ten with the L6 cross-encoder, and pass five to the same FLAN reader. On development, this tied the 18/40 baseline final score, raised both-hop correctness from 9/40 to 10/40, and raised complete evidence from 28/40 to 30/40. Three-retriever fusion kept the 18/40 and 10/40 accuracy counts and found one more complete evidence set. Using either multi-query or cross-encoder retrieval only at the second hop gave 18/40 final and 9/40 chains.
- **Passage ranking.** The deeper L12 cross-encoder tied L6 at 17/40 final and 9/40 chains. Adding source titles to the L6 ranker gave 16/40 final. BM25 fusion found complete evidence on 31/40 but answered 16/40 correctly. E5-Small-v2 found complete evidence on 30/40 and answered 17/40 correctly. E5 precomputed embeddings for each small question scope and added 157 seconds of setup for the development run.
- **Candidate answers and verification.** Token-score reranking with the L6 retrieval order gave 16/40 final answers. The type check tied that score and produced the same answer strings. NLI scored 15/40. The extractive reader gave 9/40, with three gains and 11 losses against the L6 control. Choosing by extractive and generative agreement only on uncertain hops scored 14/40. Literal support can screen out an unsupported span without verifying that a span answers the requested relation. At the median score for the cross-encoder candidate reader, the lower half had 7/20 correct finals and the upper half had 9/20. That score made a weak confidence gate on this sample.
- **Reasoning and recovery.** Three-path search considered separate second-hop queries for up to three first-hop answers. It finished at 16/40. Reading both selected passages to answer the original question finished at 11/40. The bounded self-correction run tried a rewritten multi-query search at k=10 when the first candidate score was too weak. It reached 17/40 and 8/40 chains. Sentence windows gave 16/40 final, and changing the reader's relation prompt to a natural-language question gave 14/40. These controls show the cost of additional generation and retrieval when the resulting evidence or span remains weak.
- **Reader and context.** Small and Base given two passages had 4/40 and 13/40 final matches, respectively. They completed 17/40 and 24/40 because their answers often failed the literal check. The compact instruction model was stopped after a two-question smoke test with zero grounded completions and 9.092 seconds per question. [Smoke test](smoke/smol.json).
- **Small training pilots.** The passage scorer fit seven weights from 4,800 labeled passage pairs, including 257 positives, across 120 separate training questions. It tied the baseline at 18/40 final and 9/40 chains, with a higher token F1 of 61.6% versus 59.9%. The answer selector fit five weights on 427 candidates, including 55 positives, from 48 separate training questions. On development it raised the same ranked reader from 16/40 final and 8/40 chains to 17/40 and 9/40. The decoder pilot saw 72 labeled hops in 24 updates and took about 57 seconds wall time. It raised that reader's first-hop EM from 17/40 to 19/40 and tied at 16/40 final and 8/40 chains. [Passage training](passage_ranker.json) · [Answer training](ranker.json) · [Decoder training](decoder_pilot.json).

The [development trade-off plot](dev_tradeoffs.png) uses median latency. Raw wall times are saved. Three beam rows took two hours or more during interrupted runs, and one joint row took about 209 seconds. Several development methods also ran concurrently. The median and the supplementary process CPU time are more useful for these comparisons. Reused generation time is added back as an estimate where marked. Development JSON files record the runner version at each stage as methods and profiling were added. The three final files share the frozen source fingerprint. [Timing flags](timing_flags.json).
## Limitations

- All fresh questions are two-hop, with the annotated decomposition supplied as input and a small question-scoped corpus. Accuracy does not cover an autonomous decomposer or the full interactive game.
- Exact indexed-text and source-ID checks reduce known overlap. Paraphrases and pretraining overlap remain possible. The stricter filter may also shift which questions enter the sample.
- The earlier study and this one use the same scoring, but their samples differ. Compare methods on paired questions within this study.
- The selected method changes both the search queries and the depth of the cross-encoder pool. The reported comparison measures the combined method. Separate controls for each query form and a ten-passage cross-encoder with a single query would isolate their contributions.
- **Not tested.** Full encoder or generator fine-tuning, LoRA, GraphRAG, ColBERT, SPLADE, a trained passage cross-encoder, or autonomous decomposition. The training pilots fit two linear selectors and one decoder block. A full pass over the 19,938 labeled training questions with hard negatives and validation needs a separate runtime estimate and approval before a multi-hour run.
- **Not tested in this study.** MPNet, BGE, GTE, RoBERTa QA, FLAN-T5-Large, and standalone TF-IDF. The stronger retrieval and reader checks here used small local models. The implemented but unmeasured combinations were Base with answer ranking, the trained passage ranker with DistilBERT, and three-retriever fusion with answer ranking, context reading, type checks, or beam search.
- **Not tested in this study.** Quantization, a Small-to-Base cascade, and adaptive beam width. The bounded retrieval retry and selective extractive ensemble tested two ways of spending more compute on uncertain hops.

## Future research

The candidate recall and oracle results give two ways to check a bigger reader pilot. Measure how often the correct span enters the candidate set when the annotated passage is available. Then train on separate examples with the same entity and different relations as hard negatives and measure whether the reader prefers the correct span. Reserve a fresh set for any subsequent system comparison.

## Verification

Seven tests passed before the study and all 11 passed afterward. I ran all 16 code cells in Notebook 09 and all 17 in Notebook 10. Notebook 10's saved results matched the benchmark files, and its sentence-ranking example still returned 1960 for The Collegian. The test suite also exercised the level-three hint preview.

The artifact check matched the 30 development runs and three holdout runs to their manifest IDs, verified 1,440 paired rows and 12 overlap checks, and confirmed the final run fingerprints and the decoder weights hash.

## Reproduce

From the project root in PowerShell, use the existing virtual environment, Notebook 05/06 exports, and cached checkpoints. Keep the local raw MuSiQue files for answer aliases. The runner preserves existing results, and the final command checks the frozen method, source fingerprint, and any selected trained weights.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m evaluation.accuracy_protocol
.\.venv\Scripts\python.exe -X utf8 -m evaluation.accuracy_benchmark diagnostic baseline oracle_rank oracle_hop1 oracle_passage
.\.venv\Scripts\python.exe -X utf8 -m evaluation.accuracy_benchmark dev baseline cross5 dense_rank cross_rank typed nli beam joint
.\.venv\Scripts\python.exe -X utf8 -m evaluation.accuracy_benchmark dev titles dense20 hybrid multiquery e5 fusion distil context2 base_context
.\.venv\Scripts\python.exe -X utf8 -m evaluation.accuracy_benchmark dev dense3 dense10 dense15 cross12 windows rewrite_rank retry
.\.venv\Scripts\python.exe -X utf8 -m evaluation.accuracy_benchmark smoke smol
.\.venv\Scripts\python.exe -X utf8 -m evaluation.train_answer_ranker
.\.venv\Scripts\python.exe -X utf8 -m evaluation.train_passage_ranker
.\.venv\Scripts\python.exe -X utf8 -m evaluation.train_small_reader
.\.venv\Scripts\python.exe -X utf8 -m evaluation.accuracy_benchmark dev passage_ranker tuned ensemble
.\.venv\Scripts\python.exe -X utf8 -m evaluation.accuracy_benchmark dev cross_second multiquery_second learned
.\.venv\Scripts\python.exe -X utf8 -m evaluation.accuracy_benchmark freeze
.\.venv\Scripts\python.exe -X utf8 -m evaluation.accuracy_benchmark holdout
.\.venv\Scripts\python.exe -X utf8 -m evaluation.accuracy_analysis
.\.venv\Scripts\python.exe -X utf8 -m evaluation.profile_accuracy
.\.venv\Scripts\python.exe -m pytest tests -v
```

The [protocol and audit](../accuracy_protocol.py) freeze the samples and summarize old errors. The [experimental methods](../accuracy_methods.py) generate or extract candidates and score their support. The [benchmark runner](../accuracy_benchmark.py) executes each condition and scores afterward. The training scripts fit an [answer selector](../train_answer_ranker.py), a [passage selector](../train_passage_ranker.py), and a [decoder block](../train_small_reader.py). The [analysis script](../accuracy_analysis.py) exports paired rows, bootstrap intervals, and the trade-off figure.

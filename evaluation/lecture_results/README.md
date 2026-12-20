# EXIT404 lecture-based NLP and evaluation

The [lecture plan](PLAN.md) lists the slide numbers, existing work, additions, and team boundaries. Member 1's changes are teaching examples within data preprocessing and embeddings. Member 3's work uses the existing retriever, generator, and reasoning loop to test new readers from evaluation code. The game uses its existing baseline.

## Questions and scoring

The previous 80 questions are historical diagnostics. Before changing the reader, the [new split](split.json) reserved 32 development and 64 final questions from the labeled MuSiQue-Ans development export. The official local test export supplies passages and questions but lacks answer labels and decompositions. The two new groups exclude questions, component IDs, and exact normalized passage text that appear in the prior experiments or pilot training. This is a local held-out comparison with supplied subquestions and question-scoped passages.

- **Ranked retrieval.** Read rank 1 of hop one, rank 1 of hop two, rank 2 of each hop, and so on. Keep the first occurrence of each original paragraph. Precision@k divides hits by the number of unique paragraphs returned up to k. Recall@k divides hits by the annotated supporting paragraph count. The MRR uses the first relevant rank in the merged list. An empty list scores zero. The k=10 column uses the available merged pool from both hops, so it can contain fewer than ten paragraphs. This follows the request's actual-returned denominator. Slide 30 of *NLP Evaluation Methods* shows the fixed-k form when k results are returned.
- **Hop evidence.** Check the annotated passage at each hop and record its first rank in that hop's original retrieval order. Complete evidence checks whether the merged set contains all annotated supports. Both can be present while the reader selects a different passage or span.
- **Answer overlap.** Keep the existing MuSiQue normalization and aliases for final exact match. Token precision, recall, and F1 count repeated tokens with a multiset. Choose the alias with highest F1 per question, use that alias for all three scores, and then average questions. An empty prediction against a nonempty reference scores zero. Hop exact matches use the supplied hop answers.
- **Grounding and propagation.** The CSV tracks full-token literal presence in retrieved passages and citations alongside final exact match. A manual audit reads the relevant sentence and checks whether it supports the requested relation. The propagation counts show co-occurrence. A wrong or unreached hop has no exact match. A wrong first hop followed by a wrong second hop does not establish causality.

## Historical diagnosis

| Metric | Baseline | Cross-encoder | Multi-query + cross-encoder |
|---|---:|---:|---:|
| Final exact match | 18/80 | 22/80 | 23/80 |
| Hop 1 exact match | 44/80 | 50/80 | 50/80 |
| Hop 2 exact match | 16/80 | 19/80 | 20/80 |
| Both hops correct | 13/80 | 15/80 | 15/80 |
| Retrieval precision@5 | 30.75% | 32.50% | 32.25% |
| Retrieval recall@5 | 76.88% | 81.25% | 80.63% |
| Retrieval MRR | 0.770 | 0.849 | 0.845 |
| Answer token precision | 32.32% | 37.47% | 39.22% |
| Answer token recall | 31.35% | 36.15% | 38.02% |
| Answer token F1 | 29.96% | 35.16% | 36.96% |
| Both passages found and final wrong | 39/80 | 41/80 | 36/80 |

The paired historical files include all four cutoffs, both hop ranks, the predicted intermediate answers, and an observable first failure. [Baseline](historical/baseline.csv) · [Cross-encoder](historical/cross5.csv) · [Multi-query](historical/multiquery.csv).

Before a new reader was written, the baseline retrieved both annotated passages on 26/32 development questions. It missed 20 of those answers. It got 18 first hops and six second hops right. Nine final misses had their first error at hop two despite citing the annotated passage there. This points to answer selection and second-hop interpretation as targets alongside retrieval. [Development baseline](dev/baseline.json).

## Sentence audit

This is a small manual check, not an estimate of overall faithfulness. Each row checks whether the cited text supports the exact relation asked in the hop.

| Question and method | Cited text | Literal match | Relation supported | Reference match |
|---|---|---|---|---|
| The Collegian, baseline demo | The Collegian was founded in 1963 as a newsletter. The preceding sentence identifies the newsletter as the publication. | Yes | No. The question asks when the university was founded. | No |
| The Collegian, sentence-ranking demo | The university offers degrees. The next sentence says it was founded in 1960. | Yes | Yes. The previous sentence identifies the university. | Yes |
| Taylor Hackford's spouse, historical baseline | The film entry says he directed it and Helen Mirren starred in it. | Yes | No. Being an actor in his film supplies no spouse relation. | Yes |
| Taylor Hackford's spouse, historical multi-query | The film entry says he directed it and Kathy Bates starred in it. | Yes | No. The citation supplies the actor role. | No |
| Distance from Clarksville to Nashville, historical multi-query | The source places Clarksville 45 miles northwest of Nashville. | Yes | Yes. It gives the requested endpoints and unit. | Yes |
| Scottish Parliament seats, final Base reader | The chamber has 131 seats, including two for law officers who are members of the Scottish Government. | Yes | Yes. Two answers the specific question. | Yes |
| George Peppard's spouse, final Base reader | The film entry lists Sherry Boucher as a cast member alongside George Peppard. | Yes | No. The citation establishes the cast role. | Yes |

## Experiments

| Development method | Final EM | Both hops | Macro answer F1 | Median seconds |
|---|---:|---:|---:|---:|
| [Baseline](dev/baseline.json) | 6/32 | 6/32 | 26.07% | 0.313 |
| [Subject passage order](dev/subject_order.json) | 6/32 | 6/32 | 26.07% | 0.320 |
| [Subject sentence window](dev/subject_window.json) | 6/32 | 6/32 | 26.07% | 0.334 |
| [Target prompt, Small](dev/target_prompt.json) | 6/32 | 6/32 | 25.28% | 0.846 |
| [Target prompt, Base](dev/target_prompt_base.json) | 9/32 | 7/32 | 29.69% | 2.375 |

- **Subject passage order.** Look for the predicted hop-one entity at the start of a sentence and for words related to the question. Allow a following sentence starting with a pronoun when the previous sentence starts with the entity. Give those passages to the original reader first. This is a short rule, inspired by the dependency-argument examples in Lecture 4. It ran on three second hops and changed one final answer string.
- **Subject sentence window.** Use the same rule to show the existing reader up to two short windows. Keep the full passage as a fallback when an answer is unavailable. This applies Lecture 8's context selection ideas. The focused reader supplied the final answer on two development questions and changed one final answer string. Both subject checks tied the baseline on exact match.
- **Target prompt.** Put the question and predicted entity above each passage and ask the model to copy a short answer about that entity. Keep the first grounded string and use the baseline when the new prompt returns none. This follows reusable templates in Lecture 10 and the context-only prompt in Lecture 8. The Small variant tied the baseline. The Base variant gave three more exact matches and one more full chain. This comparison changes both reader size and prompt relative to the baseline. It does not isolate the effect of the prompt on Base.

The [frozen selection](selection.json) ranks experimental readers by development final exact match, full-chain exact match, token F1, then median time. The 64 reserved questions are used only for this selection and the baseline after the development choice was made.

### Reserved 64-question result

| Metric | Baseline | Target prompt, Base |
|---|---:|---:|
| Retrieval precision@1 | 73.44% | 73.44% |
| Retrieval recall@1 | 36.72% | 36.72% |
| Retrieval precision@3 | 47.40% | 47.40% |
| Retrieval recall@3 | 71.09% | 71.09% |
| Retrieval precision@5 | 31.25% | 31.25% |
| Retrieval recall@5 | 78.13% | 78.13% |
| Retrieval precision@10 | 21.69% | 21.69% |
| Retrieval recall@10 | 84.38% | 84.38% |
| Retrieval MRR | 0.825 | 0.825 |
| Hop 1 supporting passage found | 58/64 | 58/64 |
| Hop 2 supporting passage found | 47/64 | 47/64 |
| Both passages found | 46/64 | 46/64 |
| Hop 1 exact match | 29/64 | 29/64 |
| Hop 2 exact match | 13/64 | 17/64 |
| Both hops correct | 9/64 | 11/64 |
| Final exact match | 14/64 (21.88%) | 17/64 (26.56%) |
| Answer token precision | 40.33% | 41.67% |
| Answer token recall | 35.66% | 41.64% |
| Answer token F1 | 36.32% | 39.49% |
| Hop 1 wrong and hop 2 wrong | 31/64 | 29/64 |
| Hop 1 correct and hop 2 wrong | 20/64 | 18/64 |
| Hop 1 wrong and final answer correct | 5/64 | 6/64 |
| Both passages found and final wrong | 33/64 | 30/64 |
| Answer literally present in final citation | 63/64 | 64/64 |
| Answer completion | 64/64 | 64/64 |
| Mean time per question | 0.380 s | 2.531 s |
| Median time per question | 0.321 s | 2.378 s |

The two methods returned the same ordered passage lists on every question. The Base reader fixed six final answers and lost three, a gain of 4.69 percentage points. The 95% paired bootstrap interval was −4.69 to +14.06 points and exact McNemar p was 0.508. The median time rose about 7.4×. Both methods ran on the same local CPU after warm-up. [Baseline diagnostics](final/baseline.csv) · [Base diagnostics](final/target_prompt_base.csv) · [Per-question changes](final/changes.csv) · [Paired analysis](final/comparison.json).

Two gains came from questions that share the same Griffin Dunne nomination subquestion. Both went from the shorter award category to the complete award name. Another gain went from the year 1952 to the reference date April 28, 1952. One loss replaced Stanford University with the United States in a question about Sandra Day O'Connor's education. The paired CSV gives the answer strings and first error on each question.

The earlier 40-question development benchmark already tested type checks (16/40 final), sentence windows (16/40), DistilBERT extractive QA (9/40), joint reading (11/40), one-hop retry logic applied at each hop (17/40), three-path backtracking (16/40), and answer reranking with the cross-encoder (16/40). Its best multi-query and three-retriever combinations each scored 18/40. These are measurements on a different cohort. The new subject window tests a stricter question about grammatical role using the predicted first-hop answer. [Earlier method table](../accuracy_results/method_comparison.md).

## Discussion

The course separates the passages a system finds from the claim it answers. For example, a citation can contain Sherry Boucher's name and still fail to establish that she was George Peppard's spouse. The simple subject rule makes that distinction easier to explain. It is a heuristic on the known entity and an adjacent pronoun, so it can miss aliases and complicated sentences. A dependency parser is a possible next test for subject and object roles. Name detection alone would leave the relation unresolved.

The best measured new reader was the target-first Base configuration. The paired uncertainty, longer CPU time, and remaining unsupported citations favor the existing baseline for the game. A tighter comparison could test the same Base model with and without a target line on a new reserved sample. The current evidence supports a reader change on this benchmark as a candidate for further study.

## Reproduce

Use the local virtual environment, cached FLAN and MiniLM checkpoints, and existing data exports. The benchmark only reads the vector store.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m evaluation.lecture_benchmark reserve
.\.venv\Scripts\python.exe -X utf8 -m evaluation.lecture_benchmark historical
.\.venv\Scripts\python.exe -X utf8 -m evaluation.lecture_benchmark dev
.\.venv\Scripts\python.exe -X utf8 -m evaluation.lecture_benchmark dev subject_order subject_window
.\.venv\Scripts\python.exe -X utf8 -m evaluation.lecture_benchmark dev target_prompt target_prompt_base
.\.venv\Scripts\python.exe -X utf8 -m evaluation.lecture_benchmark freeze
.\.venv\Scripts\python.exe -X utf8 -m evaluation.lecture_benchmark final
.\.venv\Scripts\python.exe -X utf8 -m evaluation.lecture_compare
.\.venv\Scripts\python.exe -m pytest tests -v
```

[Metrics code](../lecture_metrics.py) · [Benchmark](../lecture_benchmark.py) · [Experimental readers](../lecture_readers.py) · [Paired comparison](../lecture_compare.py)

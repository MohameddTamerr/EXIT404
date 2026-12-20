# Multi-Hop Reasoning Benchmark

Keep Small with FAISS at five passages as the default. Sentence ranking with Small and ten passages is available as an opt-in when evidence coverage matters. It improved the original sample by two final answers and found more supporting evidence on both samples. On the dev sample it tied the baseline for final and chain accuracy and took longer.

The highest training-sample final score was 10/20 with Base, sentence ranking, and ten passages. It completed 18/20 questions, got only 3/20 full chains right, and took about four times the baseline time. The Small option completed all 20 and retained the baseline chain score of 4/20.

## Method

The main runs use the same first 20 two-hop questions from the processed MuSiQue export, in file order. All 20 are from the training split. The extra comparison uses the first 20 two-hop questions from the dev split. The provided subquestion wording is an input. Expected answers and annotated paragraphs are used for scoring after prediction.

Exact match lowercases text, removes punctuation, and normalizes spaces as in the existing scripts. A fully correct chain requires two exact matches. Hop evidence means the annotated paragraph was present among that hop's retrieved passages. Complete evidence means all annotated supporting paragraphs appeared across the two hops. Each question represents five percentage points, so these small samples may not generalize.

The original independent pipeline reproduced 2/20 final exact match, 6/20 hop 1, 2/20 hop 2, and 20/20 completion. Its complete evidence coverage was 16/20. The sequential baseline reproduced 7/20 final exact match, 15/20 hop 2 evidence, and 4/20 fully correct chains.

## Main results

Each run links to predictions, supporting document IDs, per-question scores, and timing. Time includes retrieval, reranking, and generation after a warmup, which loads the models and index. MiB is the process working set at the end, including the models and index. The runs used two CPU threads on Windows with an Intel Core i5-10300H and CPU PyTorch.

| Run | Hop 1 EM | Hop 2 EM | Final EM | Both hops correct | Hop 1 evidence | Hop 2 evidence | Complete evidence | Completion | Seconds / question | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [Baseline, Small, k=5](baseline.json) | 6/20 (30%) | 7/20 (35%) | 7/20 (35%) | 4/20 (20%) | 20/20 (100%) | 15/20 (75%) | 17/20 (85%) | 20/20 (100%) | 0.849 | 1628 |
| [Small, k=10](k10.json) | 6/20 (30%) | 7/20 (35%) | 7/20 (35%) | 4/20 (20%) | 20/20 (100%) | 19/20 (95%) | 20/20 (100%) | 20/20 (100%) | 0.916 | 1628 |
| [Sentence ranking, Small, k=5](sentence.json) | 5/20 (25%) | 9/20 (45%) | 9/20 (45%) | 4/20 (20%) | 20/20 (100%) | 14/20 (70%) | 16/20 (80%) | 20/20 (100%) | 1.992 | 1641 |
| [Verification prompt, Small, k=5](verify.json) | 5/20 (25%) | 7/20 (35%) | 7/20 (35%) | 4/20 (20%) | 20/20 (100%) | 14/20 (70%) | 16/20 (80%) | 20/20 (100%) | 1.444 | 1631 |
| [FLAN-T5-Base, k=5](base.json) | 6/20 (30%) | 9/20 (45%) | 9/20 (45%) | 3/20 (15%) | 20/20 (100%) | 16/20 (80%) | 18/20 (90%) | 19/20 (95%) | 1.613 | 2281 |
| [Cross-encoder, Small, k=5](cross_encoder.json) | 5/20 (25%) | 8/20 (40%) | 8/20 (40%) | 3/20 (15%) | 20/20 (100%) | 16/20 (80%) | 18/20 (90%) | 20/20 (100%) | 0.925 | 1732 |
| [Sentence ranking, Base, k=10](combined.json) | 5/20 (25%) | 10/20 (50%) | 10/20 (50%) | 3/20 (15%) | 20/20 (100%) | 18/20 (90%) | 19/20 (95%) | 18/20 (90%) | 3.398 | 2291 |
| [Sentence ranking, Small, k=10](sentence_k10.json) | 5/20 (25%) | 9/20 (45%) | 9/20 (45%) | 4/20 (20%) | 20/20 (100%) | 18/20 (90%) | 19/20 (95%) | 20/20 (100%) | 1.906 | 1636 |

## What changed

- **Retrieval depth**. Ten passages found all annotated evidence across the two hops for all 20 questions. Every final prediction stayed the same.
- **Sentence ranking**. Each passage gets the highest MiniLM similarity of its neighboring sentence pairs. Ranking five passages fixed three final answers and regressed one. Ranking ten gave the same final result with better evidence coverage.
- **Answer verification**. FLAN-T5-Small answered a separate yes/no prompt about whether the passage supported its proposed answer for the question's entity. It traded one correct final answer for another and added inference time.
- **Model size**. FLAN-T5-Base used the same prompt and five passages. Its working set was 2,281 MiB versus 1,628 MiB for Small. It improved final accuracy and reduced completion and chain accuracy on this sample. FLAN-T5-Large was **not tested**. Its weight file is about 3.13 GB and the extra CPU cost was outside this comparison. [FLAN-T5-Base files](https://huggingface.co/google/flan-t5-base/tree/main) and [FLAN-T5-Large files](https://huggingface.co/google/flan-t5-large/tree/main).
- **Cross-encoder**. MS MARCO MiniLM-L6 scored each question and passage together. It used the installed Sentence Transformers library and a separate 90.9 MB checkpoint. Its average time was 0.925 s versus 0.849 s for the baseline, an observed difference of 0.076 s per question. [Cross-encoder model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) and [weights](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/blob/main/model.safetensors).
- **Retrieval at k=15** was **not tested**. At k=10 the baseline retriever already recovered all annotated evidence across the two hops, with no change in predictions.

## Development check

| Run | Hop 1 EM | Hop 2 EM | Final EM | Both hops correct | Hop 1 evidence | Hop 2 evidence | Complete evidence | Completion | Seconds / question | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [Dev baseline, Small, k=5](baseline_dev.json) | 6/20 (30%) | 4/20 (20%) | 4/20 (20%) | 1/20 (5%) | 18/20 (90%) | 15/20 (75%) | 15/20 (75%) | 20/20 (100%) | 0.537 | 1627 |
| [Dev sentence ranking, Small, k=10](sentence_k10_dev.json) | 6/20 (30%) | 4/20 (20%) | 4/20 (20%) | 1/20 (5%) | 19/20 (95%) | 19/20 (95%) | 18/20 (90%) | 20/20 (100%) | 1.853 | 1656 |

The reranked method changed four final predictions. Both methods got the same four questions right.



## Per-question comparison

Gain and Loss compare final exact match against the sequential baseline. Same means the correctness label stayed the same. The linked JSON files contain every intermediate answer and the ordered retrieved passages.

| # | Question ID | Expected answer | Baseline answer | Small combo answer | k=10 | Sentence | Verifier | Base | Cross-encoder | Base combo | Small combo |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 01 | 2hop__482757_12019 | 1960 | 1963 | 1960 | Same | Gain | Same | Same | Same | Gain | Gain |
| 02 | 2hop__129292_160863 | 1994 | 1921 | 1999 | Same | Same | Same | Same | Same | Gain | Same |
| 03 | 2hop__679261_120616 | 1999 | 1999 | September 26, 2005 | Same | Loss | Same | Same | Loss | Loss | Loss |
| 04 | 2hop__813857_127131 | 1998 | 1998 | 1998 | Same | Same | Loss | Same | Same | Same | Same |
| 05 | 2hop__144408_215084 | Czech Republic | Czech Republic | Czech Republic | Same | Same | Same | Same | Same | Same | Same |
| 06 | 2hop__63119_153058 | Copenhagen | Stanford | Wassenaar | Same | Same | Same | Same | Same | Same | Same |
| 07 | 2hop__63593_126904 | 1969 | 1969 | 1969 | Same | Same | Same | Same | Same | Same | Same |
| 08 | 2hop__125960_675104 | Copenhagen | Copenhagen | Copenhagen | Same | Same | Same | Same | Same | Same | Same |
| 09 | 2hop__86989_14904 | G. Stanley Hall | Donald Gotterbarn | Donald Gotterbarn | Same | Same | Same | Same | Gain | Same | Same |
| 10 | 2hop__28482_46077 | Saint Petersburg | Georgia | Pavlodar | Same | Same | Same | Gain | Gain | Same | Same |
| 11 | 2hop__465230_21416 | 1822 | 1822 | 1822 | Same | Same | Same | Same | Same | Same | Same |
| 12 | 2hop__30913_30900 | 2003 | 1970. | 2003 | Same | Gain | Same | Same | Same | Gain | Gain |
| 13 | 2hop__121758_211071 | college of the University of Cambridge | University of Cambridge | University of Cambridge | Same | Same | Same | Same | Same | Same | Same |
| 14 | 2hop__121445_444063 | private university | Sejong University | Sejong University | Same | Same | Same | Same | Same | Same | Same |
| 15 | 2hop__446183_21489 | 1878 | 1962 | 1962 | Same | Same | Same | Same | Same | Same | Same |
| 16 | 2hop__7483_160863 | 1994 | 1966 | 1770 | Same | Same | Same | Gain | Same | Gain | Same |
| 17 | 2hop__2946_2741 | The School of the Elders | Buddhism | The School of the Elders | Same | Gain | Gain | Same | Same | Gain | Gain |
| 18 | 2hop__607476_26791 | Northwestern's School of Communication | New Jersey | Northwestern | Same | Same | Same | Gain | Same | Same | Same |
| 19 | 2hop__46304_83854 | 1960 | 1960 | 1960 | Same | Same | Same | Loss | Same | Loss | Same |
| 20 | 2hop__94429_480639 | Saint Petersburg | Venice | Peter and Paul Fortress | Same | Same | Same | Same | Same | Same | Same |

### Examples to discuss

- **01 improved**. The baseline chose 1963 from the paragraph about The Collegian. Sentence ranking selected evidence for the university and returned the expected 1960.
- **03 regressed**. The baseline found PolyGram Filmed Entertainment. The reranked run answered Steam at hop 1, which changed the subject of the next search and led to a wrong date.
- **04 matched the final answer with a hop 1 mismatch**. The model returned CrossGen Entertainment, while the label is CrossGen. Both routes ended at 1998. Exact match penalizes aliases and shortened forms.
- **12 and 17 also improved without exact-matching hop 1**. The generated intermediate answers were Iraq War and Theravada. The labels were for the Iraq War and the Theravada. The Small combo got 9 final answers right and 4 complete chains right. The final score can hide intermediate differences, and a chain mismatch needs inspection before calling it a factual error.

## Run it again

From the project root in PowerShell, with the notebook dependencies and `psutil` installed and the Notebook 05 and 06 outputs present.

```powershell
$experiments = "baseline", "k10", "sentence", "verify", "base", "cross_encoder", "combined", "sentence_k10"
foreach ($experiment in $experiments) {
    .\.venv\Scripts\python.exe -X utf8 -m evaluation.benchmark_multi_hop $experiment
    if ($LASTEXITCODE -ne 0) { break }
}

.\.venv\Scripts\python.exe -X utf8 -m evaluation.benchmark_multi_hop baseline --split dev
.\.venv\Scripts\python.exe -X utf8 -m evaluation.benchmark_multi_hop sentence_k10 --split dev
```

Models load from the Hugging Face cache when available. Set `HF_HUB_OFFLINE=1` after caching all four models for an offline run. The local revisions were MiniLM `1110a243`, Small `0fc9ddf7`, Base `7bcac572`, and the cross-encoder `233902d2`. The local package versions were PyTorch 2.15.0+cpu, Transformers 5.27.1, Sentence Transformers 6.3.0, and FAISS CPU 1.16.1.

## How to explain the code

- `load_questions` selects the first 20 questions in file order for the requested sample. `normalize` applies the original exact-match cleanup.
- `predict` runs the existing sequential loop with the chosen retrieval and generation functions. Its inner `answer_with_source` records the document used by each answer.
- `score_prediction` reads the dataset labels after prediction and marks answer matches and evidence coverage.
- `run_experiment` warms up the selected method, runs and times all 20 questions, then saves the predictions and scores.
- `retrieve_by_sentence` uses the existing scoped search and reorders its returned documents. A short span can keep an entity close to the fact asked about. The next hop still uses the model's generated answer.
- `generate_verified_answer` adds a yes/no check about whether the original source supports the candidate. It tries the next retrieved document when the check rejects the current one.
- `use_answer_model` loads a comparison model inside the benchmark process while the prompt and extraction check stay the same.
- `retrieve_with_cross_encoder` runs the question and each retrieved passage through a relevance model, then sorts the passages by its scores.
- `test_sentence_ranking_only_reorders_retrieved_clues` uses two sample clues and fixed vectors to check that ranking keeps the allowed documents and puts the more relevant clue first.

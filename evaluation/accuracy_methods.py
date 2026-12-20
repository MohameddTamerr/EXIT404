# Experimental readers and evidence scores for the accuracy study.

from functools import lru_cache
import json
from math import log1p
from pathlib import Path
import re

import torch
from rank_bm25 import BM25Okapi
from safetensors.torch import load_file
from sentence_transformers import CrossEncoder
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from transformers import (
    AutoModelForCausalLM, AutoModelForQuestionAnswering, AutoModelForSequenceClassification,
    AutoModelForSeq2SeqLM, AutoTokenizer
)

from backend.reasoning import answer_generator
from backend.retrieval.real_retriever import real_retrieve
from evaluation import multi_hop_methods
from evaluation.research_methods import natural_question, retrieve_e5, retrieve_lexical


SMALL = answer_generator.MODEL_NAME
BASE = "google/flan-t5-base"
DISTIL = "distilbert/distilbert-base-cased-distilled-squad"
SMOL = "HuggingFaceTB/SmolLM2-135M-Instruct"
NLI = "cross-encoder/nli-deberta-v3-xsmall"
CROSS12 = "cross-encoder/ms-marco-MiniLM-L12-v2"
TUNED = "local/flan-small-last-decoder"
PROMPT = (
    "Answer the question using only the context. Give a short, direct answer. "
    "If unknown, say unknown.\nContext: {content}\nQuestion: {question}\nAnswer:"
)
CONTEXT_PROMPT = (
    "Question: {question}\nAnswer with a short phrase copied from the passages. "
    "Use both passages if needed. If they do not answer the question, say unknown.\n"
    "{content}\nAnswer:"
)
passage_titles = {}


@lru_cache(maxsize=5)
def load_reader(checkpoint):
    if checkpoint == SMALL:
        answer_generator.load_model()
        return answer_generator.tokenizer, answer_generator.model
    if checkpoint == TUNED:
        tokenizer = AutoTokenizer.from_pretrained(SMALL)
        model = AutoModelForSeq2SeqLM.from_pretrained(SMALL)
        path = Path(__file__).resolve().parent / "accuracy_results" / "decoder_pilot.safetensors"
        model.load_state_dict(load_file(path), strict=False)
        return tokenizer, model.eval()
    classes = {BASE: AutoModelForSeq2SeqLM, DISTIL: AutoModelForQuestionAnswering,
               SMOL: AutoModelForCausalLM, NLI: AutoModelForSequenceClassification}
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = classes[checkpoint].from_pretrained(checkpoint, use_safetensors=True)
    model.eval()
    return tokenizer, model


def grounded(answer, text):
    # Require full tokens so a short number cannot match part of a longer number.
    if not answer or answer.casefold() in {"unknown", "unanswerable", "no answer"}:
        return False
    return bool(re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", text, re.IGNORECASE))


def read_passages(question, docs, checkpoint=SMALL):
    # Generate one short answer per passage and keep the token score and evidence.
    if not docs:
        return []
    tokenizer, model = load_reader(checkpoint)
    prompts = [PROMPT.format(content=doc["content"], question=question) for doc in docs]
    inputs = tokenizer(prompts, padding=True, truncation=True, max_length=512, return_tensors="pt")
    with torch.inference_mode():
        result = model.generate(**inputs, max_new_tokens=40, do_sample=False,
                                return_dict_in_generate=True, output_scores=True)
        scores = model.compute_transition_scores(result.sequences, result.scores, normalize_logits=True)
    ids = result.sequences[:, -scores.shape[1]:]
    answers = tokenizer.batch_decode(result.sequences, skip_special_tokens=True)
    candidates = []
    for rank, (answer, doc) in enumerate(zip(answers, docs), 1):
        answer = answer.strip().strip('"“”').strip()
        if not grounded(answer, doc["content"]) and answer.endswith("."):
            answer = answer[:-1].rstrip()
        if grounded(answer, doc["content"]):
            keep = (ids[rank - 1] != tokenizer.pad_token_id) & (ids[rank - 1] != tokenizer.eos_token_id)
            confidence = float(scores[rank - 1][keep].mean()) if keep.any() else -8.0
            candidates.append({"answer": answer, "doc": doc, "rank": rank, "confidence": confidence})
    return candidates


def compatible_type(question, answer):
    question = question.casefold()
    if "what year" in question or "in which year" in question:
        return bool(re.search(r"\b\d{3,4}\b", answer))
    if question.startswith("when ") or "what date" in question:
        return bool(re.search(r"\d|\b(?:january|february|march|april|may|june|july|august|"
                              r"september|october|november|december)\b", answer.casefold()))
    if question.startswith("how many "):
        return bool(re.search(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|"
                              r"hundred|thousand|million)\b", answer.casefold()))
    return True


def rerank_answers(question, candidates, method, weights=None):
    if method in ("typed", "nli"):
        matching = [item for item in candidates if compatible_type(question, item["answer"])]
        candidates = matching or candidates

    for item in candidates:
        # The score is a ranking signal rather than a correctness probability.
        item["score"] = item["confidence"] + 0.30 / item["rank"]
    if weights is not None:
        for item in candidates:
            feature = candidate_features(question, item, candidates)
            item["score"] = weights["intercept"] + sum(w * x for w, x in zip(weights["weights"], feature))
    if method == "nli":
        apply_entailment(question, candidates)
    ranked = sorted(candidates, key=lambda item: item["score"], reverse=True)
    unique = {}
    for item in ranked:
        unique.setdefault(item["answer"].casefold(), item)
    return list(unique.values())


def candidate_features(question, item, candidates):
    answer = item["answer"].casefold()
    agreements = len({cand["doc"]["document_id"].split("_chunk_")[0] for cand in candidates
                      if cand["answer"].casefold() == answer})
    return [item["confidence"], 1 / item["rank"], log1p(agreements),
            float(compatible_type(question, item["answer"])), min(10, len(answer.split())) / 10]


def answer_claim(question, answer):
    # Use a declarative claim where the question exposes a clear relation.
    question = question.strip().rstrip("?")
    rules = (
        (r"(?:When|In what year|In which year) was (.+) (founded|established|created|published|born|released|opened)", 1),
        (r"Who (founded|owned|wrote|published|directed|created|established) (.+)", 2),
        (r"Where is (.+) (located|based|headquartered)", 3)
    )
    for pattern, kind in rules:
        match = re.fullmatch(pattern, question, flags=re.IGNORECASE)
        if match and kind == 1:
            return f"{match[1]} was {match[2]} in {answer}."
        if match and kind == 2:
            return f"{answer} {match[1]} {match[2]}."
        if match and kind == 3:
            return f"{match[1]} is {match[2]} in {answer}."
    subject, separator, relation = question.partition(">>")
    if separator:
        return f"The {relation.strip()} of {subject.strip()} is {answer}."
    return f"The answer to '{question}?' is {answer}."


def apply_entailment(question, candidates):
    if not candidates:
        return
    tokenizer, model = load_reader(NLI)
    inputs = tokenizer(
        [item["doc"]["content"] for item in candidates],
        [answer_claim(question, item["answer"]) for item in candidates],
        padding=True, truncation="only_first", max_length=384, return_tensors="pt"
    )
    with torch.inference_mode():
        scores = model(**inputs).logits.softmax(-1)
    labels = {str(label).lower(): int(i) for i, label in model.config.id2label.items()}
    for item, score in zip(candidates, scores):
        entailment = float(score[labels["entailment"]])
        contradiction = float(score[labels["contradiction"]])
        item["entailment"] = entailment
        item["contradiction"] = contradiction
        item["score"] += 0.5 * (entailment - contradiction)


def extract_distil(question, docs):
    # Use one exact passage span from the SQuAD 1.1 model per document.
    if not docs:
        return []
    tokenizer, model = load_reader(DISTIL)
    inputs = tokenizer(
        [natural_question(question)] * len(docs), [doc["content"] for doc in docs],
        padding=True, truncation="only_second", max_length=384,
        return_offsets_mapping=True, return_tensors="pt"
    )
    offsets = inputs.pop("offset_mapping")
    with torch.inference_mode():
        output = model(**inputs)
    candidates = []
    for i, doc in enumerate(docs):
        valid = torch.tensor([part == 1 for part in inputs.sequence_ids(i)])
        length = len(valid)
        positions = torch.arange(length)
        gap = positions[None, :] - positions[:, None]
        start = output.start_logits[i].masked_fill(~valid, float("-inf")).softmax(0)
        end = output.end_logits[i].masked_fill(~valid, float("-inf")).softmax(0)
        valid_pair = valid[:, None] & valid[None, :] & (gap >= 0) & (gap < 20)
        scores = (start[:, None] * end[None, :]).masked_fill(~valid_pair, -1)
        a, b = divmod(int(scores.argmax()), length)
        confidence = float(scores[a, b])
        if confidence >= 0.10:
            answer = doc["content"][int(offsets[i, a, 0]):int(offsets[i, b, 1])].strip()
            if grounded(answer, doc["content"]):
                candidates.append({"answer": answer, "doc": doc, "rank": i + 1,
                                   "confidence": confidence, "score": confidence + 0.10 / (i + 1)})
    return sorted(candidates, key=lambda item: item["score"], reverse=True)


def read_context(question, docs, checkpoint=SMALL):
    # Put a controlled amount of each source in one prompt.
    docs = docs[:2]
    if not docs:
        return None
    tokenizer, model = load_reader(checkpoint)
    passages = [tokenizer.decode(tokenizer.encode(doc["content"], add_special_tokens=False)[:180],
                                 skip_special_tokens=True) for doc in docs]
    context = "\n".join(f"Passage {i}: {body}" for i, body in enumerate(passages, 1))
    prompt = CONTEXT_PROMPT.format(question=question, content=context)
    if checkpoint == SMOL:
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                               tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, max_length=512, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=24, do_sample=False)
    tokens = output[0]
    if checkpoint == SMOL:
        tokens = tokens[inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(tokens, skip_special_tokens=True).strip().strip('"“”')
    if answer.endswith("."):
        answer = answer[:-1].rstrip()
    for rank, (doc, passage) in enumerate(zip(docs, passages), 1):
        if grounded(answer, passage) and grounded(answer, doc["content"]):
            return {"answer": answer, "doc": doc, "rank": rank, "confidence": 0.0, "score": 0.0}
    return None


def relevant_windows(question, docs):
    # Keep the best neighboring sentence pair in each passage.
    terms = set(re.findall(r"\w+", question.casefold())) - ENGLISH_STOP_WORDS
    result = []
    for doc in docs:
        sentences = re.split(r"(?<=[.!?])\s+", doc["content"].strip())
        options = [a + " " + b for a, b in zip(sentences, sentences[1:])] or sentences
        best = max(options, key=lambda text: len(terms & set(re.findall(r"\w+", text.casefold()))))
        result.append({**doc, "content": best})
    return result


@lru_cache(maxsize=1)
def load_cross12():
    return CrossEncoder(CROSS12, device="cpu")


def cross_order(question, docs, use_cross12=False):
    if not docs:
        return []
    if use_cross12:
        reranker = load_cross12()
    else:
        if multi_hop_methods.reranker is None:
            multi_hop_methods.reranker = CrossEncoder(multi_hop_methods.CROSS_ENCODER, device="cpu")
        reranker = multi_hop_methods.reranker
    pairs = [(question, doc.get("rank_text", doc["content"])) for doc in docs]
    scores = reranker.predict(pairs, show_progress_bar=False)
    return [doc for _, doc in sorted(zip(scores, docs), key=lambda pair: pair[0], reverse=True)]


def prepare_titles(path, scopes):
    # Read source titles from the indexed corpus, which carries no evidence labels.
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row["scope_id"] in scopes and row["metadata"].get("title"):
                passage_titles[row["document_id"]] = row["metadata"]["title"]


def fuse_rankings(rankings, k):
    scores = {}
    docs = {}
    for ranking in rankings:
        for i, doc in enumerate(ranking, 1):
            key = doc["document_id"]
            docs[key] = doc
            scores[key] = scores.get(key, 0) + 1 / (60 + i)
    return [docs[key] for key in sorted(scores, key=scores.get, reverse=True)[:k]]


PASSAGE_FEATURES = (
    "dense_similarity", "reciprocal_dense_rank", "bm25", "term_coverage",
    "sentence_coverage", "bigram_coverage", "title_coverage"
)


def passage_features(question, docs):
    query = re.findall(r"\w+", question.casefold())
    terms = set(query) - ENGLISH_STOP_WORDS
    pairs = set(zip(query, query[1:]))
    corpus = [re.findall(r"\w+", doc["content"].casefold()) for doc in docs]
    sparse = BM25Okapi([words or [""] for words in corpus]).get_scores(query)
    scale = max(1.0, max(abs(score) for score in sparse))
    features = []
    for i, (doc, words, score) in enumerate(zip(docs, corpus, sparse), 1):
        sentences = re.split(r"(?<=[.!?])\s+", doc["content"].casefold())
        sentence_hit = max(len(terms & set(re.findall(r"\w+", sentence))) for sentence in sentences)
        title = set(re.findall(r"\w+", passage_titles.get(doc["document_id"], "").casefold()))
        features.append([
            doc["relevance_score"], 1 / i, float(score / scale),
            len(terms & set(words)) / max(1, len(terms)), sentence_hit / max(1, len(terms)),
            len(pairs & set(zip(words, words[1:]))) / max(1, len(pairs)),
            len(terms & title) / max(1, len(terms))
        ])
    return features


@lru_cache(maxsize=1)
def load_passage_weights():
    path = Path(__file__).resolve().parent / "accuracy_results" / "passage_ranker.json"
    return json.loads(path.read_text(encoding="utf-8"))["weights"]


def search_passages(question, state, mode, original):
    k = state["k"]
    if mode == "dense":
        return real_retrieve(question, state)
    if mode == "hybrid":
        return retrieve_lexical(question, state, hybrid=True)
    if mode == "e5":
        return retrieve_e5(question, state)
    if mode == "passage_ranker":
        docs = real_retrieve(question, {**state, "k": 20})
        if not docs:
            return []
        weights = load_passage_weights()
        scores = [sum(w * x for w, x in zip(weights, row)) for row in passage_features(question, docs)]
        return [doc for _, doc in sorted(zip(scores, docs), key=lambda pair: pair[0], reverse=True)[:k]]
    if mode == "cross":
        return cross_order(question, real_retrieve(question, state))
    if mode == "cross12":
        return cross_order(question, real_retrieve(question, state), use_cross12=True)
    if mode == "titles":
        docs = real_retrieve(question, state)
        titled = [
            {**doc, "rank_text": "Title: " + passage_titles[doc["document_id"]] + "\n" + doc["content"]}
            if doc["document_id"] in passage_titles else doc
            for doc in docs
        ]
        return cross_order(question, titled)
    pool = {**state, "k": 10}
    dense = real_retrieve(question, pool)
    if mode == "fused":
        alternatives = [retrieve_e5(question, pool), retrieve_lexical(question, pool)]
    else:
        queries = list(dict.fromkeys([natural_question(question), original]))
        alternatives = [real_retrieve(query, pool) for query in queries if query != question]
    return cross_order(question, fuse_rankings([dense, *alternatives], 10))[:k]

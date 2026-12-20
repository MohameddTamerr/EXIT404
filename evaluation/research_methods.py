# Experimental retrieval and question answering for the research benchmark.

import re

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from backend.reasoning import answer_generator
from backend.reasoning.self_correction import run_self_correction
from backend.retrieval.real_retriever import real_retrieve
from evaluation.multi_hop_methods import retrieve_with_cross_encoder


QA_MODEL = "deepset/tinyroberta-squad2"
QA_REVISION = "12b287c"
E5_MODEL = "intfloat/e5-small-v2"
qa_tokenizer = None
qa_model = None
e5_model = None
e5_passages = {}
FOCUSED_PROMPT = (
    "Question: {question}\n"
    "Give only the short answer stated in the passage. "
    "If the passage does not answer the question, say unknown.\n"
    "Passage: {content}\nAnswer:"
)


def natural_question(question):
    # Turn a symbolic subquestion into a question with the same relation.
    subject, separator, relation = question.partition(">>")
    subject = subject.strip()
    relation = relation.strip(" ?")
    if separator and subject and relation:
        if relation in ("owned by", "founded by", "written by", "directed by",
                        "distributed by", "published by", "created by", "produced by"):
            return f"Who {relation.removesuffix(' by')} {subject}?"
        return f"What is the {relation} of {subject}?"
    return question


def retrieve_lexical(question, state, hybrid=False):
    # Compare BM25 and dense ranks over all paragraphs in this scope.
    dense = real_retrieve(question, {**state, "k": 1000})
    if not dense:
        return []
    docs = sorted(dense, key=lambda doc: doc["document_id"])
    words = [re.findall(r"\w+", doc["content"].lower()) for doc in docs]
    scores = BM25Okapi(words).get_scores(re.findall(r"\w+", question.lower()))
    lexical = sorted(zip(scores, docs), key=lambda pair: pair[0], reverse=True)
    ranked = [doc for _, doc in lexical]

    if hybrid:
        ranks = {}
        for ordering in (dense, ranked):
            for i, doc in enumerate(ordering, start=1):
                doc_id = doc["document_id"]
                ranks[doc_id] = ranks.get(doc_id, 0) + 1 / (60 + i)
        ranked = sorted(dense, key=lambda doc: ranks[doc["document_id"]], reverse=True)

    return ranked[:state["k"]]


def retrieve_cross_10(question, state):
    # Keep five passages after scoring a pool of ten.
    docs = retrieve_with_cross_encoder(question, {**state, "k": 10})
    return docs[:state["k"]]


def prepare_e5_scope(state):
    # Embed all passages in this MuSiQue scope once, like an index build.
    global e5_model
    scope = state["scope_id"]
    if scope not in e5_passages:
        if e5_model is None:
            e5_model = SentenceTransformer(E5_MODEL, device="cpu")
        docs = real_retrieve("Find a passage.", {**state, "k": 1000})
        vectors = e5_model.encode(
            ["passage: " + doc["content"] for doc in docs], normalize_embeddings=True,
            show_progress_bar=False
        )
        e5_passages[scope] = docs, vectors
    return e5_passages[scope]


def retrieve_e5(question, state):
    docs, vectors = prepare_e5_scope(state)
    if not docs:
        return []
    query = e5_model.encode("query: " + question, normalize_embeddings=True)
    scores = vectors @ query
    ranked = sorted(zip(scores, docs), key=lambda pair: pair[0], reverse=True)
    return [dict(doc, relevance_score=float(score)) for score, doc in ranked[:state["k"]]]


def extract_candidates(question, docs):
    # Compare extracted spans from the retrieved paragraphs, with SQuAD 2 null answers.
    global qa_tokenizer, qa_model
    if not docs:
        return []
    if qa_model is None:
        qa_tokenizer = AutoTokenizer.from_pretrained(QA_MODEL, revision=QA_REVISION)
        qa_model = AutoModelForQuestionAnswering.from_pretrained(
            QA_MODEL, revision=QA_REVISION, use_safetensors=True
        )
        qa_model.eval()

    inputs = qa_tokenizer(
        [question] * len(docs), [doc["content"] for doc in docs], padding=True,
        truncation="only_second", max_length=384, return_offsets_mapping=True, return_tensors="pt"
    )
    offsets = inputs.pop("offset_mapping")
    with torch.inference_mode():
        outputs = qa_model(**inputs)
    candidates = []
    for i, doc in enumerate(docs):
        context = torch.tensor([segment == 1 for segment in inputs.sequence_ids(i)])
        span = best_span(outputs.start_logits[i], outputs.end_logits[i], context)
        if span is not None:
            first, last, score = span
            start = int(offsets[i, first, 0])
            end = int(offsets[i, last, 1])
            answer = doc["content"][start:end].strip()
            if not answer:
                continue
            candidates.append({
                "answer": answer,
                "supporting_documents": [doc["document_id"]],
                "status": "answered",
                "confidence": score,
                "start": start,
                "end": end,
                "content": doc["content"]
            })
    return sorted(candidates, key=lambda item: item["confidence"], reverse=True)


def best_span(start_logits, end_logits, context):
    # Compare legal passage spans with the no-answer score at the first token.
    allowed = context.clone()
    allowed[0] = True
    starts = start_logits.masked_fill(~allowed, float("-inf")).softmax(dim=0)
    ends = end_logits.masked_fill(~allowed, float("-inf")).softmax(dim=0)
    positions = torch.arange(len(context))
    lengths = positions[None, :] - positions[:, None] + 1
    valid = context[:, None] & context[None, :] & (lengths > 0) & (lengths <= 20)
    scores = (starts[:, None] * ends[None, :]).masked_fill(~valid, -1)
    first, last = divmod(int(scores.argmax()), len(context))
    score = float(scores[first, last])
    if score <= float(starts[0] * ends[0]):
        return None
    return first, last, score


def choose_span(question, docs, method="extractive"):
    candidates = extract_candidates(question, docs)
    if not candidates:
        return answer_generator.generate_answer(question, [])

    if method == "entity":
        # Prefer spans in a sentence that names the same multiword entity.
        names = re.findall(r"\b[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)+\b", question)
        for candidate in candidates:
            text = candidate["content"]
            left = re.split(r"(?<=[.!?])\s+", text[:candidate["start"]])[-1]
            right = re.split(r"(?<=[.!?])\s+", text[candidate["start"]:])[0]
            sentence = (left + right).casefold()
            candidate["rank_score"] = candidate["confidence"]
            if any(name.casefold() in sentence for name in names):
                candidate["rank_score"] *= 1.25
        return max(candidates, key=lambda item: item["rank_score"])

    if method == "agreement":
        # Give one vote per distinct paragraph, weighted by span score.
        weights = {}
        seen = set()
        for candidate in candidates:
            answer = candidate["answer"].casefold()
            paragraph = candidate["supporting_documents"][0].split("_chunk_")[0]
            if (answer, paragraph) not in seen:
                weights[answer] = weights.get(answer, 0) + candidate["confidence"]
                seen.add((answer, paragraph))
        return max(candidates, key=lambda item: weights[item["answer"].casefold()])

    return candidates[0]


def retry_retrieval(question, state, retrieve, answer):
    # Retry once when the span model abstains or gives a low score.
    def search(query, retry_state):
        k = 10 if retry_state["retry_count"] else state["k"]
        return retrieve(query, {**retry_state, "k": k})

    def check(docs, retry_state):
        candidate = answer(question, docs)
        return {"passed": candidate.get("confidence", 0) >= 0.25, "missing_information": []}

    result = run_self_correction(
        {**state, "query": question, "max_retries": 1},
        search, check, lambda query, missing: natural_question(query)
    )
    return result["retrieved_documents"]


def focused_answer(question, docs):
    # Use the same FLAN model and decoding with the question before the passage.
    if docs:
        answer_generator.load_model()
    tokenizer = answer_generator.tokenizer
    for doc in docs:
        prompt = FOCUSED_PROMPT.format(question=question, content=doc["content"])
        inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        output = answer_generator.model.generate(**inputs, max_new_tokens=40, do_sample=False)
        answer = tokenizer.decode(output[0], skip_special_tokens=True).strip()
        if answer and answer.lower() not in ("unknown", "unanswerable") and answer.lower() in doc["content"].lower():
            return {"answer": answer, "supporting_documents": [doc["document_id"]], "status": "answered"}
    return answer_generator.generate_answer(question, [])

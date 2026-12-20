# Try subject and relation checks at hop two, using only the question and retrieved text.

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from backend.reasoning.answer_generator import generate_answer
from evaluation.accuracy_methods import BASE, SMALL, grounded, load_reader
from evaluation.research_methods import natural_question


RELATIONS = (
    {"found", "founded", "established", "establish", "opened", "opening"},
    {"born", "birth"}, {"died", "death"}, {"released", "premiered", "published"},
    {"closed", "abolished", "ceased", "dissolved", "disbanded"},
    {"husband", "wife", "spouse", "married", "marriage"},
    {"owned", "owner", "owns", "ownership"}, {"located", "location", "situated"},
    {"ranking", "rank", "ranked"},
)


def words(text):
    return re.findall(r"\w+", text.casefold())


def relation_terms(query, subject):
    terms = set(words(query)) - set(words(subject)) - ENGLISH_STOP_WORDS
    terms -= {"year", "date", "name", "first", "did", "many", "much"}
    for related in RELATIONS:
        if terms & related:
            terms |= related
    return terms


def subject_windows(query, subject, documents):
    name = " ".join(words(subject))
    if not name or len(words(subject)) > 12 or not any(c.isalpha() for c in name):
        return []
    if not re.search(r"\b" + re.escape(name) + r"\b", " ".join(words(query))):
        return []
    start = re.compile(r"^(?:the )?" + re.escape(name) + r"\b")
    terms = relation_terms(query, subject)
    found = []
    for doc in documents:
        sentences = re.split(r"(?<!\b[A-Z])[.!?](?=\s+[A-Z])\s+|\n+", doc["content"])
        previous = ""
        for sentence in sentences:
            text = " ".join(words(sentence))
            own_clause = bool(start.match(text))
            pronoun = text.split()[:1] in (["it"], ["he"], ["she"], ["they"])
            linked = pronoun and bool(start.match(" ".join(words(previous))))
            hits = terms.intersection(words(sentence))
            if hits and (own_clause or linked):
                window = previous + ". " + sentence if linked else sentence
                found.append((len(hits), {**doc, "content": window}))
            previous = sentence
    return [doc for _, doc in sorted(found, key=lambda item: item[0], reverse=True)]


def subject_order(query, docs, subject):
    order = {}
    for window in subject_windows(query, subject, docs):
        order.setdefault(window["document_id"], len(order))
    ranked = sorted(docs, key=lambda doc: order.get(doc["document_id"], len(order)))
    result = generate_answer(query, ranked)
    return {**result, "reader": "subject_order" if order else "flan"}


def subject_window(query, docs, subject):
    windows = subject_windows(query, subject, docs)
    if windows:
        result = generate_answer(query, windows[:2])
        citations = result["supporting_documents"]
        if any(doc["document_id"] in citations and grounded(result["answer"], doc["content"])
               for doc in windows[:2]):
            return {**result, "reader": "subject_window"}
    return generate_answer(query, docs)


def read_target(query, docs, subject, checkpoint):
    if not docs:
        return generate_answer(query, docs)
    question = natural_question(query)
    prompts = [
        f"Question: {question}\nTarget: {subject}\n"
        "Copy the short answer to the question about the target. "
        f"If the passage answers a different question, say unknown.\nPassage: {doc['content']}\nAnswer:"
        for doc in docs
    ]
    tokenizer, model = load_reader(checkpoint)
    inputs = tokenizer(prompts, return_tensors="pt", max_length=512, truncation=True, padding=True)
    outputs = model.generate(**inputs, max_new_tokens=32, do_sample=False)
    answers = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    for answer, doc in zip(answers, docs, strict=True):
        answer = answer.strip()
        if grounded(answer, doc["content"]):
            return {"answer": answer, "supporting_documents": [doc["document_id"]],
                    "status": "answered", "reader": "target_prompt"}
    return generate_answer(query, docs)


def target_prompt(query, docs, subject):
    return read_target(query, docs, subject, SMALL)


def target_prompt_base(query, docs, subject):
    return read_target(query, docs, subject, BASE)

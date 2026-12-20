
import re
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "google/flan-t5-small"

tokenizer = None
model = None


def load_model():
    global tokenizer, model

    if model is None:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        model.eval()


def normalize_question(question):
    match = re.search(
        r'What did .+ name\s+["“]([^"”]+)["”]?\s*\??$',
        question,
        flags=re.IGNORECASE
    )

    if match:
        phrase = match.group(1).strip()
        return f'What name was given to "{phrase}"?'

    return question


def generate_answer(question, evidence):
    if not evidence:
        return {
            "answer": "",
            "supporting_documents": [],
            "status": "insufficient_evidence"
        }

    load_model()

    for doc in evidence:
        prompt = (
            "Answer the question using only the context. "
            "Give a short, direct answer. "
            "If unknown, say unknown.\n"
            f"Context: {doc['content']}\n"
            f"Question: {question}\n"
            "Answer:"
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True
        )

        outputs = model.generate(
            **inputs,
            max_new_tokens=40,
            do_sample=False
        )

        answer = tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        ).strip()

        if (
            answer
            and answer.lower() not in ("unknown", "unanswerable")
            and answer.lower() in doc["content"].lower()
        ):
            return {
                "answer": answer,
                "supporting_documents": [doc["document_id"]],
                "status": "answered"
            }

    return {
        "answer": "",
        "supporting_documents": [],
        "status": "insufficient_evidence"
    }


def generate_multi_hop_answer(hops):
    previous_answers = []
    reasoning_steps = []

    for hop in hops:
        question = hop["question"]

        for i, answer in enumerate(previous_answers, start=1):
            question = question.replace(f"#{i}", answer)

        question = normalize_question(question)

        result = generate_answer(
            question,
            hop["documents"]
        )

        reasoning_steps.append({
            "question": question,
            "answer": result["answer"],
            "status": result["status"]
        })

        if result["status"] != "answered":
            return {
                "answer": "",
                "reasoning_steps": reasoning_steps,
                "status": "insufficient_evidence"
            }

        previous_answers.append(result["answer"])

    return {
        "answer": previous_answers[-1] if previous_answers else "",
        "reasoning_steps": reasoning_steps,
        "status": "answered" if previous_answers else "insufficient_evidence"
    }

# Methods used only by the multi-hop benchmark.

from sentence_transformers import CrossEncoder

from backend.reasoning import answer_generator
from backend.retrieval import real_retriever


CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L6-v2"
reranker = None


def use_answer_model(model_name):
    # Switch the model in this benchmark process and keep the same prompt.
    answer_generator.tokenizer = answer_generator.AutoTokenizer.from_pretrained(model_name)
    answer_generator.model = answer_generator.AutoModelForSeq2SeqLM.from_pretrained(
        model_name, use_safetensors=True
    )
    answer_generator.model.eval()


def retrieve_with_cross_encoder(question, state):
    # Score each retrieved passage together with the question.
    global reranker
    documents = real_retriever.real_retrieve(question, state)
    if not documents:
        return []

    if reranker is None:
        reranker = CrossEncoder(CROSS_ENCODER, device="cpu")

    pairs = [(question, doc["content"]) for doc in documents]
    scores = reranker.predict(pairs, show_progress_bar=False)
    ranked = sorted(zip(scores, documents), key=lambda item: item[0], reverse=True)
    return [doc for _, doc in ranked]


def generate_verified_answer(question, documents):
    # Ask a second question about the candidate and its source.
    for doc in documents:
        result = answer_generator.generate_answer(question, [doc])
        if result["status"] != "answered":
            continue

        prompt = (
            "Does the passage directly support the proposed answer to the question? "
            "Check that the answer refers to the person, place, or thing asked about. "
            "Answer yes or no.\n"
            f"Question: {question}\n"
            f"Proposed answer: {result['answer']}\n"
            f"Passage: {doc['content']}\n"
            "Answer:"
        )
        tokenizer = answer_generator.tokenizer
        inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        output = answer_generator.model.generate(**inputs, max_new_tokens=4, do_sample=False)
        verdict = tokenizer.decode(output[0], skip_special_tokens=True).strip()
        if verdict.lower().rstrip(".") == "yes":
            return result

    return answer_generator.generate_answer(question, [])

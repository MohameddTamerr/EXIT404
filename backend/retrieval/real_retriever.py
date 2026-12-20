
# EXIT404 - Real Dataset Retriever
# Uses the FAISS indexes created in Notebook 06.

from pathlib import Path
import pickle
import re
import sqlite3

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


PROJECT_PATH = Path(__file__).resolve().parents[2]
VECTOR_PATH = PROJECT_PATH / "data" / "processed" / "vector_store"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

model = None
indexes = {}
documents = {}


def load_dataset(dataset):
    global model

    if dataset not in ("escape_bench", "agent_escape_bench", "musique"):
        raise ValueError("Unknown dataset: " + dataset)

    if model is None:
        model = SentenceTransformer(MODEL_NAME)

    if dataset in indexes:
        return

    index_name = "musique_full.index" if dataset == "musique" else dataset + ".index"
    indexes[dataset] = faiss.read_index(str(VECTOR_PATH / index_name))

    if dataset != "musique":
        # Only load pickle files created by your own trusted Notebook 06.
        with open(VECTOR_PATH / (dataset + "_documents.pkl"), "rb") as file:
            documents[dataset] = pickle.load(file)

        if indexes[dataset].ntotal != len(documents[dataset]):
            raise ValueError("FAISS index and document count do not match")


def retrieve(query, dataset, scope_id, allowed_ids=None, k=5):
    load_dataset(dataset)

    if not query.strip() or k < 1:
        return []

    if dataset == "escape_bench" and allowed_ids is None:
        raise ValueError("EscapeBench requires allowed_ids from Game State")

    selected = []
    vector_ids = []

    if dataset == "musique":
        database = VECTOR_PATH / "musique_full_lookup.db"

        with sqlite3.connect(database) as connection:
            rows = connection.execute(
                "SELECT vector_id, document_id, text "
                "FROM documents WHERE scope_id = ?",
                (scope_id,)
            ).fetchall()

        for vector_id, document_id, text in rows:
            vector_ids.append(vector_id)
            selected.append({
                "document_id": document_id,
                "content": text,
                "scope_id": scope_id,
                "source": "musique"
            })

    else:
        for i, doc in enumerate(documents[dataset]):
            if doc["scope_id"] != scope_id:
                continue

            if dataset == "escape_bench" and doc["document_id"] not in allowed_ids:
                continue

            # Only use initially visible AgentEscapeBench documents.
            if dataset == "agent_escape_bench" and doc.get("access") != "visible":
                continue

            vector_ids.append(i)
            selected.append(doc)

    if not selected:
        return []

    index = indexes[dataset]
    ids = np.asarray(vector_ids, dtype="int64")
    vectors = index.reconstruct_batch(ids)

    # Search only documents in the selected game or question.
    local_index = faiss.IndexFlatIP(index.d)
    local_index.add(np.asarray(vectors, dtype="float32"))

    query_vector = model.encode(
        [query],
        normalize_embeddings=True
    )
    query_vector = np.asarray(query_vector, dtype="float32")

    scores, positions = local_index.search(
        query_vector,
        min(k, len(selected))
    )

    results = []

    for position, score in zip(positions[0], scores[0]):
        doc = selected[int(position)].copy()

        doc["content"] = doc.get(
            "content",
            doc.get("text", "")
        )

        doc["relevance_score"] = float(score)
        results.append(doc)

    return results


def real_retrieve(query, state):
    # Matches the callback used by the Self-Correction backend.
    return retrieve(
        query=query,
        dataset=state["dataset"],
        scope_id=state["scope_id"],
        allowed_ids=state.get("allowed_ids"),
        k=state.get("k", 5)
    )


def retrieve_by_sentence(question, state):
    # Rank the retrieved documents by their best pair of neighboring sentences.
    retrieved = real_retrieve(question, state)
    if not retrieved:
        return []

    passages = [question]
    passage_counts = []
    for doc in retrieved:
        sentences = re.split(r"(?<=[.!?])\s+", doc["content"].strip())
        pairs = [first + " " + second for first, second in zip(sentences, sentences[1:])]
        pairs = pairs or sentences
        passages.extend(pairs)
        passage_counts.append(len(pairs))

    vectors = model.encode(passages, normalize_embeddings=True)
    scores = vectors[1:] @ vectors[0]
    ranked = []
    start = 0
    for doc, count in zip(retrieved, passage_counts):
        ranked.append((max(scores[start:start + count]), doc))
        start += count

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in ranked]

"""Scope-bound retrieval over the artifacts built by notebooks 05 and 06."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from functools import cached_property
import json
import math
import os
from pathlib import Path
import sqlite3


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
COLLECTIONS = {
    "escape_bench": ("EscapeBench", "escape_bench_documents.jsonl"),
    "agent_escape_bench": ("AgentEscapeBench", "agent_escape_bench_documents.jsonl"),
    "musique": ("MuSiQue", "musique_questions.jsonl"),
}


@dataclass(frozen=True)
class Evidence:
    document_id: str
    text: str
    source_type: str


def _read_jsonl(path: Path):
    with path.open(encoding="utf-8") as rows:
        for row in rows:
            if row.strip():
                yield json.loads(row)


def _bm25(query: str, documents: list[Evidence]) -> list[tuple[Evidence, float]]:
    """BM25Okapi using notebook 06's whitespace tokenization and defaults."""
    if not documents:
        return []
    tokenized = [item.text.lower().split() for item in documents]
    frequencies = [Counter(tokens) for tokens in tokenized]
    average_length = sum(map(len, tokenized)) / len(documents)
    if not average_length:
        return []

    document_frequency = Counter(term for terms in frequencies for term in terms)
    query_terms = [term for term in query.lower().split() if term in document_frequency]
    if not query_terms:
        return []
    idf = {
        term: math.log(len(documents) - count + 0.5) - math.log(count + 0.5)
        for term, count in document_frequency.items()
    }
    floor = 0.25 * (sum(idf.values()) / len(idf))
    k1, b = 1.5, 0.75
    ranked = []
    for item, terms, tokens in zip(documents, frequencies, tokenized, strict=True):
        scale = k1 * (1 - b + b * len(tokens) / average_length)
        score = sum(
            (idf[term] if idf[term] >= 0 else floor)
            * terms[term] * (k1 + 1) / (terms[term] + scale)
            for term in query_terms
        )
        ranked.append((item, score))
    return sorted(ranked, key=lambda result: (-result[1], result[0].document_id))


def _paragraph_id(document_id: str) -> str:
    return document_id.rsplit("_chunk_", 1)[0]


class NotebookRetriever:
    """Search public, exact-scope notebook evidence separately from game clues."""

    def __init__(self, data_dir: str | Path | None = None):
        self.data_dir = Path(data_dir or os.getenv("EXIT404_DATA_DIR") or DEFAULT_DATA_DIR)
        self.lookup = self.data_dir / "vector_store" / "musique_full_lookup.db"

    def collections(self) -> list[dict]:
        return [
            {"id": name, "label": label, "available": (self.data_dir / path).is_file()
             and (name != "musique" or self.lookup.is_file())}
            for name, (label, path) in COLLECTIONS.items()
        ]

    def _require_collection(self, dataset: str) -> None:
        if dataset not in COLLECTIONS:
            raise ValueError(f"Unknown notebook dataset: {dataset}")
        requirements = [self.data_dir / COLLECTIONS[dataset][1]]
        if dataset == "musique":
            requirements.append(self.lookup)
        for path in requirements:
            if not path.is_file():
                raise FileNotFoundError(f"Missing generated notebook artifact: {path.name}")

    def _game_documents(self, dataset: str, access: str, source_type: str) -> dict[str, list[Evidence]]:
        scopes: dict[str, list[Evidence]] = {}
        prefix = f"{dataset}/"
        for row in _read_jsonl(self.data_dir / COLLECTIONS[dataset][1]):
            if row["collection"] != dataset or row["access"] != access or row["source_type"] != source_type:
                continue
            scope, document_id = row["scope_id"], row["document_id"]
            if document_id.startswith(f"{prefix}{scope}/") and row["text"].strip():
                scopes.setdefault(scope, []).append(Evidence(document_id, row["text"], source_type))
        return scopes

    @cached_property
    def _escape(self) -> dict[str, list[Evidence]]:
        return self._game_documents("escape_bench", "scene", "scene")

    @cached_property
    def _agent(self) -> dict[str, list[Evidence]]:
        return self._game_documents("agent_escape_bench", "visible", "node")

    @cached_property
    def _questions(self) -> dict[str, dict]:
        questions = {
            row["question_id"]: {
                "question": row["question"], "split": row["split"],
                "supporting_indices": row["supporting_indices"] if row["answerable"] else [],
            }
            for row in _read_jsonl(self.data_dir / COLLECTIONS["musique"][1])
        }
        return dict(sorted(questions.items(), key=lambda entry: entry[1]["split"] != "dev"))

    def _known_scopes(self, dataset: str) -> dict:
        if dataset == "escape_bench":
            return self._escape
        if dataset == "agent_escape_bench":
            return self._agent
        return self._questions

    def scopes(self, dataset: str, query: str = "", limit: int = 20) -> list[dict]:
        self._require_collection(dataset)
        if not 1 <= limit <= 100:
            raise ValueError("Scope limit must be between 1 and 100.")
        term = query.strip().casefold()
        results = []
        for scope_id, value in self._known_scopes(dataset).items():
            question = value["question"] if dataset == "musique" else ""
            if term not in scope_id.casefold() and term not in question.casefold():
                continue
            item = {"id": scope_id, "label": scope_id}
            if question:
                item["query"] = question
            results.append(item)
            if len(results) == limit:
                break
        return results

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.lookup.resolve().as_uri() + "?mode=ro", uri=True)

    def _musique_documents(self, db: sqlite3.Connection, scope_id: str) -> list[Evidence]:
        question = self._questions[scope_id]
        prefix = f"musique/{question['split']}/{scope_id}/"
        rows = db.execute("SELECT document_id, text FROM documents WHERE scope_id = ?", (scope_id,))
        found = [
            Evidence(document_id, content, "paragraph")
            for document_id, content in rows
            if document_id.startswith(prefix) and content.strip()
        ]
        if not found:
            raise LookupError(f"MuSiQue scope missing from the notebook 06 lookup: {scope_id}")
        return found

    @staticmethod
    def _rank(query: str, documents: list[Evidence], dataset: str, top_k: int) -> list[dict]:
        hits = []
        seen = set()
        for document, score in _bm25(query, documents):
            unit = _paragraph_id(document.document_id) if dataset == "musique" else document.document_id
            if unit in seen:
                continue
            seen.add(unit)
            hits.append({
                "document_id": document.document_id, "text": document.text,
                "source_type": document.source_type, "relevance_score": score,
            })
            if len(hits) == top_k:
                break
        return hits

    def search(self, dataset: str, scope_id: str, query: str, top_k: int = 5) -> list[dict]:
        self._require_collection(dataset)
        if not query.strip():
            raise ValueError("Search query must contain text.")
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20.")
        scopes = self._known_scopes(dataset)
        if scope_id not in scopes:
            raise LookupError(f"Unknown scope in {dataset}: {scope_id}")
        if dataset == "musique":
            with closing(self._connect()) as db:
                documents = self._musique_documents(db, scope_id)
        else:
            documents = scopes[scope_id]
        return self._rank(query, documents, dataset, top_k)

    def evaluate_musique_dev(self, ks: tuple[int, ...] = (1, 3, 5, 10)) -> dict:
        """Macro-average exact notebook-scope evidence precision and recall."""
        self._require_collection("musique")
        if not ks or not all(1 <= k <= 20 for k in ks):
            raise ValueError("Evaluation cutoffs must be between 1 and 20.")
        counts = {k: [0.0, 0.0] for k in sorted(set(ks))}
        examples = 0
        with closing(self._connect()) as db:
            for scope, row in self._questions.items():
                if row["split"] != "dev" or not row["supporting_indices"]:
                    continue
                parents = {f"musique/dev/{scope}/{paragraph}" for paragraph in row["supporting_indices"]}
                documents = self._musique_documents(db, scope)
                if not parents <= {_paragraph_id(document.document_id) for document in documents}:
                    raise ValueError(f"Notebook 06 lookup is missing labeled evidence for {scope}.")
                results = self._rank(row["question"], documents, "musique", max(counts))
                retrieved = [_paragraph_id(doc["document_id"]) for doc in results]
                for k, scores in counts.items():
                    matched = len(parents.intersection(retrieved[:k]))
                    scores[0] += matched / k
                    scores[1] += matched / len(parents)
                examples += 1
        if not examples:
            raise ValueError("No labeled MuSiQue development questions found.")
        return {
            "collection": "musique", "split": "dev", "examples": examples,
            "candidate_scope": "gold question scope", "ranker": "bm25",
            "metrics": [
                {"k": k, "precision": precision / examples, "recall": recall / examples}
                for k, (precision, recall) in counts.items()
            ],
        }

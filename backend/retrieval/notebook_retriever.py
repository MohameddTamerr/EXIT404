"""Scope-bound retrieval over the artifacts built by notebooks 05 and 06.

Rankers
-------
bm25              legacy whitespace BM25 over chunks (the notebook 06 baseline)
semantic          dense retrieval (default: BAAI/bge-small-en-v1.5)
hybrid            weighted reciprocal-rank fusion of semantic + paragraph BM25
semantic_rerank   semantic candidates reranked by a cross-encoder
hybrid_rerank     hybrid candidates reranked by a cross-encoder
multiquery        BGE semantic retrieval with bridge/entity query variants (train-selected)
multiquery_rerank experimental multi-query + diversity-aware cross-encoder reranking (rejected on train)
iterative_multiquery optional multi-query retrieval with iterative pseudo-relevance feedback

The default ``bm25`` ranker is kept for backwards compatibility with the
existing notebook-data API. Semantic and hybrid modes require optional ML
dependencies (sentence-transformers; transformers + torch for reranking).
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from contextlib import closing
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import sqlite3


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
LEGACY_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
DEFAULT_HYBRID_WEIGHTS = (4.0, 0.25)
# Multi-query defaults selected on a hop-balanced MuSiQue train sample;
# see evaluation/multihop_improvement.py. The diversity value is only the
# experimental default for the rejected multiquery_rerank ranker.
DEFAULT_SEMANTIC_UNIT = "paragraph"
DEFAULT_MULTIQUERY_SEED_DEPTH = 1
DEFAULT_MULTIQUERY_FUSION = "max"
DEFAULT_MULTIQUERY_BRIDGE_WEIGHT = 1.25
DEFAULT_MULTIQUERY_INCLUDE_KEYWORDS = False
DEFAULT_MULTIQUERY_INCLUDE_ENTITIES = True
DEFAULT_MULTIQUERY_BRIDGE_NATURAL = True
DEFAULT_COMPLEMENTARY_DIVERSITY = 0.2
DEFAULT_ITERATIVE_MAX_ITERATIONS = 2
DEFAULT_ITERATIVE_SEED_DEPTH = 2
DEFAULT_ITERATIVE_MAX_ENTITIES = 4
DEFAULT_ITERATIVE_FOLLOWUP_WEIGHT = 1.25
DEFAULT_ITERATIVE_FOLLOWUP_FUSION = "max"
DEFAULT_ITERATIVE_SEPARATE_SEEDS = True
DEFAULT_ITERATIVE_FOCUS_SENTENCES = True
DEFAULT_ITERATIVE_REQUIRE_QUESTION_MATCH = False
SEMANTIC_UNITS = ("paragraph", "chunk_max", "paragraph+chunk_max")
RANKERS = (
    "bm25", "semantic", "hybrid", "semantic_rerank", "hybrid_rerank",
    "multiquery", "multiquery_rerank", "iterative_multiquery",
)
STOPWORDS = frozenset("""
a an the and or but if then than that this these those of in on at to for from by with without as is are was
were be been being do does did doing have has had having who whom whose what which when where why how can could
should would may might will shall about into over under between among during before after above below up down out
off again further once here there all any both each few more most other some such no nor not only own same so too
very
""".split())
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


def _merge_overlapping_chunks(texts: list[str]) -> str:
    """Rebuild a parent paragraph from notebook 05's overlapping chunks."""
    if not texts:
        return ""
    merged = texts[0]
    for text in texts[1:]:
        if not text:
            continue
        max_overlap = min(len(merged), len(text), 1000)
        overlap = 0
        for size in range(max_overlap, 0, -1):
            if merged.endswith(text[:size]):
                overlap = size
                break
        merged += text[overlap:]
    return merged


def _local_models_only() -> bool:
    return os.getenv("EXIT404_LOCAL_MODELS_ONLY", "1").strip().lower() not in {"0", "false", "no"}


def keyword_query(question: str) -> str:
    """Drop stopwords and punctuation while keeping names and numbers."""
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'_-]*", question)
    content = [token for token in tokens if token.lower() not in STOPWORDS and len(token) > 1]
    return " ".join(content) if content else question


def entity_terms(text: str, limit: int = 10) -> list[str]:
    """Extract capitalised phrases (a cheap, model-free bridge-entity proxy)."""
    candidates = re.findall(
        r"\b[A-Z][A-Za-z0-9'_-]*(?:\s+(?:of|the|and|de|la|le|[A-Z][A-Za-z0-9'_-]*))*",
        text,
    )
    result: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        candidate = " ".join(candidate.split())
        if len(candidate) < 3 or candidate.lower() in STOPWORDS or candidate.lower() in seen:
            continue
        seen.add(candidate.lower())
        result.append(candidate)
        if len(result) >= limit:
            break
    return result


_ENTITY_STARTERS = STOPWORDS | frozenset({
    "although", "both", "owing", "thus", "however", "while", "when", "where",
    "which", "what", "who", "after", "before", "during", "because", "since",
    "as", "in", "on", "at", "from", "by", "with", "they", "their", "this",
    "these", "those", "it", "its", "there", "here", "also", "then", "than",
})
_ENTITY_TRAILERS = frozenset({
    "the", "a", "an", "of", "and", "in", "on", "at", "to", "for", "from", "by", "with",
})


def clean_entity_terms(text: str, limit: int = 10) -> list[str]:
    """Extract capitalised phrases with leading/trailing function words removed."""
    candidates = re.findall(
        r"\b[A-Z][A-Za-z0-9'_-]*(?:\s+(?:of|the|and|de|la|le|[A-Z][A-Za-z0-9'_-]*))*",
        text,
    )
    result: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        tokens = " ".join(candidate.split()).split()
        while tokens and tokens[0].lower() in _ENTITY_STARTERS:
            tokens.pop(0)
        while tokens and tokens[-1].lower() in _ENTITY_TRAILERS:
            tokens.pop()
        phrase = " ".join(tokens)
        key = phrase.lower()
        if len(phrase) < 3 or key in STOPWORDS or key in seen:
            continue
        seen.add(key)
        result.append(phrase)
        if len(result) >= limit:
            break
    return result


def bridge_entity_terms(
    text: str, question: str, *, max_entities: int = 8,
    focus_question_sentences: bool = True,
    require_question_match: bool = False,
    used: set[str] | None = None,
) -> list[str]:
    """Select novel, question-aware bridge entities from retrieved paragraph text.

    Extraction is model-free and only uses the question plus already-retrieved
    text (never gold evidence). When ``focus_question_sentences`` is enabled,
    only sentences mentioning a capitalised question entity contribute bridge
    terms. ``require_question_match`` rejects paragraphs without such a sentence.
    """
    if not text.strip() or max_entities < 1:
        return []
    question_entities = [term.casefold() for term in entity_terms(question, limit=10)]
    base_text = text
    if focus_question_sentences and question_entities:
        sentences = [
            piece.strip()
            for piece in re.split(r"(?<=[.!?])\s+", text)
            if piece.strip()
        ]
        matched = [
            piece for piece in sentences
            if any(entity in piece.casefold() for entity in question_entities)
        ]
        if matched:
            base_text = " ".join(matched)
        elif require_question_match:
            return []
    question_words = set(re.findall(r"\w+", question.casefold()))
    selected: list[str] = []
    for entity in clean_entity_terms(base_text, limit=30):
        key = entity.casefold()
        if key in question_entities:
            continue
        if used is not None and key in used:
            continue
        entity_words = set(re.findall(r"\w+", key))
        if entity_words and entity_words <= question_words:
            continue
        selected.append(entity)
        if used is not None:
            used.add(key)
        if len(selected) >= max_entities:
            break
    return selected


def _torch_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


class NotebookRetriever:
    """Search public, exact-scope notebook evidence separately from game clues."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        embedding_model: str | None = None,
        reranker_model: str | None = None,
        rerank_depth: int = 20,
        rerank_max_length: int = 256,
        scope_cache: int = 4096,
        semantic_unit: str = DEFAULT_SEMANTIC_UNIT,
        multiquery_seed_depth: int = DEFAULT_MULTIQUERY_SEED_DEPTH,
        multiquery_fusion: str = DEFAULT_MULTIQUERY_FUSION,
        multiquery_bridge_weight: float = DEFAULT_MULTIQUERY_BRIDGE_WEIGHT,
        multiquery_include_keywords: bool = DEFAULT_MULTIQUERY_INCLUDE_KEYWORDS,
        multiquery_include_entities: bool = DEFAULT_MULTIQUERY_INCLUDE_ENTITIES,
        multiquery_bridge_natural: bool = DEFAULT_MULTIQUERY_BRIDGE_NATURAL,
        complementary_diversity: float = DEFAULT_COMPLEMENTARY_DIVERSITY,
        iterative_max_iterations: int = DEFAULT_ITERATIVE_MAX_ITERATIONS,
        iterative_seed_depth: int = DEFAULT_ITERATIVE_SEED_DEPTH,
        iterative_max_entities: int = DEFAULT_ITERATIVE_MAX_ENTITIES,
        iterative_followup_weight: float = DEFAULT_ITERATIVE_FOLLOWUP_WEIGHT,
        iterative_followup_fusion: str = DEFAULT_ITERATIVE_FOLLOWUP_FUSION,
        iterative_separate_seeds: bool = DEFAULT_ITERATIVE_SEPARATE_SEEDS,
        iterative_focus_sentences: bool = DEFAULT_ITERATIVE_FOCUS_SENTENCES,
        iterative_require_question_match: bool = DEFAULT_ITERATIVE_REQUIRE_QUESTION_MATCH,
    ):
        self.data_dir = Path(data_dir or os.getenv("EXIT404_DATA_DIR") or DEFAULT_DATA_DIR)
        self.lookup = self.data_dir / "vector_store" / "musique_full_lookup.db"
        self.musique_index = self.data_dir / "vector_store" / "musique_full.index"
        self.embedding_model = (
            embedding_model or os.getenv("EXIT404_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
        )
        self.reranker_model = (
            reranker_model or os.getenv("EXIT404_RERANKER_MODEL") or DEFAULT_RERANKER_MODEL
        )
        self.rerank_depth = int(os.getenv("EXIT404_RERANK_DEPTH", str(rerank_depth)))
        self.rerank_max_length = int(os.getenv("EXIT404_RERANK_MAX_LENGTH", str(rerank_max_length)))
        self.rerank_batch_size = int(os.getenv("EXIT404_RERANK_BATCH_SIZE", "32"))
        if semantic_unit not in SEMANTIC_UNITS:
            raise ValueError(
                f"Unknown semantic unit: {semantic_unit}. Choose from {', '.join(SEMANTIC_UNITS)}."
            )
        if multiquery_fusion not in {"max", "mean", "sum"}:
            raise ValueError(
                f"Unknown multi-query fusion: {multiquery_fusion}. Choose from max, mean, sum."
            )
        if iterative_followup_fusion not in {"max", "sum"}:
            raise ValueError(
                "Unknown iterative follow-up fusion: "
                f"{iterative_followup_fusion}. Choose from max, sum."
            )
        if int(iterative_max_iterations) < 0:
            raise ValueError("iterative_max_iterations must be non-negative.")
        if int(iterative_seed_depth) < 1:
            raise ValueError("iterative_seed_depth must be at least 1.")
        if int(iterative_max_entities) < 1:
            raise ValueError("iterative_max_entities must be at least 1.")
        if float(iterative_followup_weight) <= 0:
            raise ValueError("iterative_followup_weight must be positive.")
        self.semantic_unit = semantic_unit
        self.multiquery_seed_depth = max(1, int(multiquery_seed_depth))
        self.multiquery_fusion = multiquery_fusion
        self.multiquery_bridge_weight = float(multiquery_bridge_weight)
        self.multiquery_include_keywords = bool(multiquery_include_keywords)
        self.multiquery_include_entities = bool(multiquery_include_entities)
        self.multiquery_bridge_natural = bool(multiquery_bridge_natural)
        self.complementary_diversity = float(complementary_diversity)
        self.iterative_max_iterations = int(iterative_max_iterations)
        self.iterative_seed_depth = int(iterative_seed_depth)
        self.iterative_max_entities = int(iterative_max_entities)
        self.iterative_followup_weight = float(iterative_followup_weight)
        self.iterative_followup_fusion = iterative_followup_fusion
        self.iterative_separate_seeds = bool(iterative_separate_seeds)
        self.iterative_focus_sentences = bool(iterative_focus_sentences)
        self.iterative_require_question_match = bool(iterative_require_question_match)
        self._scope_cache_limit = max(1, int(scope_cache))
        self._embedder_obj = None
        self._faiss_index_obj = None
        self._reranker_tokenizer = None
        self._reranker_obj = None
        self._reranker_device = None
        self._scope_vector_cache: OrderedDict[str, "object"] = OrderedDict()
        self._scope_chunk_vector_cache: OrderedDict[str, "object"] = OrderedDict()

    # ------------------------------------------------------------------ data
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

    @property
    def _escape(self) -> dict[str, list[Evidence]]:
        if not hasattr(self, "_escape_cache"):
            self._escape_cache = self._game_documents("escape_bench", "scene", "scene")
        return self._escape_cache

    @property
    def _agent(self) -> dict[str, list[Evidence]]:
        if not hasattr(self, "_agent_cache"):
            self._agent_cache = self._game_documents("agent_escape_bench", "visible", "node")
        return self._agent_cache

    @property
    def _questions(self) -> dict[str, dict]:
        if not hasattr(self, "_questions_cache"):
            questions = {
                row["question_id"]: {
                    "question": row["question"], "split": row["split"],
                    "supporting_indices": row["supporting_indices"] if row["answerable"] else [],
                    "decomposition": row.get("decomposition") or [],
                    "answerable": row.get("answerable", False),
                }
                for row in _read_jsonl(self.data_dir / COLLECTIONS["musique"][1])
            }
            self._questions_cache = dict(sorted(questions.items(), key=lambda entry: entry[1]["split"] != "dev"))
        return self._questions_cache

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

    def _musique_scope(self, db: sqlite3.Connection, scope_id: str) -> tuple[list[tuple[int, Evidence]], list[Evidence]]:
        """Return (chunk rows, merged parent paragraphs) for one MuSiQue scope."""
        question = self._questions[scope_id]
        prefix = f"musique/{question['split']}/{scope_id}/"
        rows = db.execute(
            "SELECT vector_id, document_id, text FROM documents WHERE scope_id = ? ORDER BY vector_id",
            (scope_id,),
        ).fetchall()
        chunks: list[tuple[int, Evidence]] = []
        groups: OrderedDict[str, list[str]] = OrderedDict()
        for vector_id, document_id, text in rows:
            if not document_id.startswith(prefix) or not text.strip():
                continue
            chunks.append((int(vector_id), Evidence(document_id, text, "paragraph")))
            groups.setdefault(_paragraph_id(document_id), []).append(text)
        if not chunks:
            raise LookupError(f"MuSiQue scope missing from the notebook 06 lookup: {scope_id}")
        paragraphs = [
            Evidence(parent_id, _merge_overlapping_chunks(texts), "paragraph")
            for parent_id, texts in groups.items()
        ]
        return chunks, paragraphs

    def musique_scope(self, scope_id: str) -> tuple[list[tuple[int, Evidence]], list[Evidence]]:
        """Public wrapper used by the evaluation script."""
        self._require_collection("musique")
        if scope_id not in self._questions:
            raise LookupError(f"Unknown scope in musique: {scope_id}")
        with closing(self._connect()) as db:
            return self._musique_scope(db, scope_id)

    def _musique_documents(self, db: sqlite3.Connection, scope_id: str) -> list[Evidence]:
        chunks, _ = self._musique_scope(db, scope_id)
        return [document for _, document in chunks]

    # --------------------------------------------------------------- models
    def _get_embedder(self):
        if self._embedder_obj is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise RuntimeError(
                    "Semantic retrieval needs sentence-transformers. Install the evaluation dependencies "
                    "or keep using ranker='bm25'."
                ) from exc
            kwargs = {"device": _torch_device()}
            if _local_models_only():
                kwargs["local_files_only"] = True
            self._embedder_obj = SentenceTransformer(self.embedding_model, **kwargs)
        return self._embedder_obj

    def _get_faiss_index(self):
        if self._faiss_index_obj is None:
            if not self.musique_index.is_file():
                raise FileNotFoundError(f"Missing FAISS index: {self.musique_index.name}")
            try:
                import faiss
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise RuntimeError("Semantic retrieval needs faiss-cpu or faiss-gpu.") from exc
            self._faiss_index_obj = faiss.read_index(str(self.musique_index))
        return self._faiss_index_obj

    def _get_reranker(self):
        if self._reranker_obj is None:
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise RuntimeError(
                    "Reranked retrieval needs transformers and torch. Install the evaluation dependencies "
                    "or use ranker='semantic'."
                ) from exc
            kwargs = {"local_files_only": True} if _local_models_only() else {}
            self._reranker_tokenizer = AutoTokenizer.from_pretrained(self.reranker_model, **kwargs)
            self._reranker_obj = AutoModelForSequenceClassification.from_pretrained(self.reranker_model, **kwargs)
            self._reranker_device = _torch_device()
            self._reranker_obj.to(self._reranker_device)
            self._reranker_obj.eval()
        return self._reranker_tokenizer, self._reranker_obj

    def encode_queries(self, queries: list[str], batch_size: int = 64):
        """Encode queries with the configured sentence-transformer, L2-normalized."""
        import numpy as np

        encoder = self._get_embedder()
        vectors = encoder.encode(
            list(queries), normalize_embeddings=True, batch_size=batch_size,
            convert_to_numpy=True, show_progress_bar=False,
        )
        return np.asarray(vectors, dtype="float32")

    def _scope_vectors(self, scope_id: str, paragraphs: list[Evidence]):
        """Encode (and cache) the merged paragraphs of one scope."""
        import numpy as np

        cached = self._scope_vector_cache.get(scope_id)
        if cached is not None and cached.shape[0] == len(paragraphs):
            self._scope_vector_cache.move_to_end(scope_id)
            return cached
        if not paragraphs:
            vectors = np.zeros((0, 0), dtype="float32")
        else:
            vectors = self.encode_queries([paragraph.text for paragraph in paragraphs], batch_size=64)
        self._scope_vector_cache[scope_id] = vectors
        while len(self._scope_vector_cache) > self._scope_cache_limit:
            self._scope_vector_cache.popitem(last=False)
        return vectors

    def prime_scope_vectors(self, scope_id: str, vectors) -> None:
        """Populate the per-scope embedding cache (used by batched evaluation)."""
        self._scope_vector_cache[scope_id] = vectors
        self._scope_vector_cache.move_to_end(scope_id)
        while len(self._scope_vector_cache) > self._scope_cache_limit:
            self._scope_vector_cache.popitem(last=False)

    def _chunk_vectors(self, scope_id: str, chunks: list[tuple[int, Evidence]]):
        """Encode (and cache) the overlapping chunks of one scope."""
        import numpy as np

        cached = self._scope_chunk_vector_cache.get(scope_id)
        if cached is not None and cached.shape[0] == len(chunks):
            self._scope_chunk_vector_cache.move_to_end(scope_id)
            return cached
        if not chunks:
            vectors = np.zeros((0, 0), dtype="float32")
        else:
            vectors = self.encode_queries([document.text for _, document in chunks], batch_size=64)
        self._scope_chunk_vector_cache[scope_id] = vectors
        while len(self._scope_chunk_vector_cache) > self._scope_cache_limit:
            self._scope_chunk_vector_cache.popitem(last=False)
        return vectors

    def prime_scope_chunk_vectors(self, scope_id: str, vectors) -> None:
        """Populate the per-scope chunk-vector cache (used by batched evaluation)."""
        self._scope_chunk_vector_cache[scope_id] = vectors
        self._scope_chunk_vector_cache.move_to_end(scope_id)
        while len(self._scope_chunk_vector_cache) > self._scope_cache_limit:
            self._scope_chunk_vector_cache.popitem(last=False)

    # ------------------------------------------------------------- rankings
    def _bm25_chunk_ranking(self, query: str, chunks: list[tuple[int, Evidence]]) -> list[tuple[Evidence, float]]:
        """Notebook 06 BM25 ranking, deduplicated to parent paragraphs in rank order."""
        ranked_chunks = _bm25(query, [document for _, document in chunks])
        seen = set()
        result = []
        for document, score in ranked_chunks:
            parent = _paragraph_id(document.document_id)
            if parent in seen:
                continue
            seen.add(parent)
            result.append((Evidence(parent, document.text, "paragraph"), score))
        return result

    def bm25_musique_ranking(
        self, scope_id: str, query: str, db: sqlite3.Connection | None = None,
        chunks: list[tuple[int, Evidence]] | None = None, paragraphs: list[Evidence] | None = None,
        include_all: bool = True,
    ) -> list[tuple[Evidence, float]]:
        """Legacy chunk BM25 ordering, deduplicated to merged parent paragraphs."""
        if db is None:
            with closing(self._connect()) as own:
                return self.bm25_musique_ranking(scope_id, query, db=own, chunks=chunks,
                                                 paragraphs=paragraphs, include_all=include_all)
        if chunks is None or paragraphs is None:
            chunks, paragraphs = self._musique_scope(db, scope_id)
        by_parent = {paragraph.document_id: paragraph for paragraph in paragraphs}
        ranked_chunks = self._bm25_chunk_ranking(query, chunks)
        result = []
        seen = set()
        for document, score in ranked_chunks:
            parent = by_parent.get(document.document_id, document)
            result.append((parent, score))
            seen.add(parent.document_id)
        if not include_all:
            return result
        for paragraph in paragraphs:
            if paragraph.document_id not in seen:
                result.append((paragraph, 0.0))
        return result

    @staticmethod
    def bm25_paragraph_musique_ranking(
        query: str, paragraphs: list[Evidence], include_all: bool = True,
    ) -> list[tuple[Evidence, float]]:
        """BM25 over merged parent paragraphs (the units used by semantic/hybrid/rerank)."""
        ranked = _bm25(query, paragraphs)
        if not include_all or len(ranked) >= len(paragraphs):
            return ranked
        seen = {document.document_id for document, _ in ranked}
        result = list(ranked)
        for paragraph in paragraphs:
            if paragraph.document_id not in seen:
                result.append((paragraph, 0.0))
        return result

    def _legacy_parent_scores(self, scope_id: str, chunks: list[tuple[int, Evidence]], qv) -> dict[str, float]:
        """Max-pool the prebuilt MiniLM chunk FAISS index to parent paragraphs."""
        import numpy as np

        by_parent: OrderedDict[str, list[int]] = OrderedDict()
        for vector_id, document in chunks:
            by_parent.setdefault(_paragraph_id(document.document_id), []).append(vector_id)
        vector_ids = np.asarray(
            [vector_id for ids in by_parent.values() for vector_id in ids], dtype="int64"
        )
        index = self._get_faiss_index()
        vectors = index.reconstruct_batch(vector_ids)
        scores = {}
        offset = 0
        for parent_id, ids in by_parent.items():
            count = len(ids)
            scores[parent_id] = float(np.max(vectors[offset:offset + count] @ qv))
            offset += count
        return scores

    def semantic_musique_scores(
        self, scope_id: str, query_vector, paragraphs: list[Evidence],
        chunks: list[tuple[int, Evidence]] | None = None, unit: str = "paragraph",
    ):
        """Raw dense scores aligned with ``paragraphs``.

        ``unit`` selects the chunking strategy: ``paragraph`` encodes the merged
        parent paragraph; ``chunk_max`` encodes notebook 05's overlapping chunks
        and max-pools them per parent; ``paragraph+chunk_max`` averages the two.
        """
        import numpy as np

        qv = np.asarray(query_vector, dtype="float32").reshape(-1)

        if unit not in {"paragraph", "chunk_max", "paragraph+chunk_max"}:
            raise ValueError(f"Unknown semantic unit: {unit}")
        if unit in {"chunk_max", "paragraph+chunk_max"} and chunks is None:
            raise ValueError(f"Semantic unit '{unit}' needs the scope's chunks.")

        if self.embedding_model == LEGACY_EMBEDDING_MODEL and self.musique_index.is_file():
            parent_scores = self._legacy_parent_scores(scope_id, chunks, qv)
            return np.asarray(
                [parent_scores.get(paragraph.document_id, -np.inf) for paragraph in paragraphs],
                dtype="float32",
            )

        paragraph_scores = None
        if unit in {"paragraph", "paragraph+chunk_max"}:
            vectors = self._scope_vectors(scope_id, paragraphs)
            if vectors.shape[0] != len(paragraphs):
                raise RuntimeError("Cached scope vectors do not match the scope paragraphs.")
            if vectors.shape[1] != qv.shape[0]:
                raise ValueError(
                    f"Embedding dimension mismatch: scope vectors have {vectors.shape[1]}, "
                    f"query has {qv.shape[0]}. Use the same embedding model for both."
                )
            paragraph_scores = vectors @ qv

        if unit == "paragraph":
            return np.asarray(paragraph_scores, dtype="float32")

        chunk_vectors = self._chunk_vectors(scope_id, chunks)
        if chunk_vectors.shape[1] != qv.shape[0]:
            raise ValueError(
                f"Embedding dimension mismatch: chunk vectors have {chunk_vectors.shape[1]}, "
                f"query has {qv.shape[0]}."
            )
        chunk_scores = chunk_vectors @ qv
        by_parent: dict[str, float] = {}
        for (_, document), score in zip(chunks, chunk_scores, strict=True):
            parent = _paragraph_id(document.document_id)
            by_parent[parent] = max(by_parent.get(parent, -np.inf), float(score))
        chunk_max_scores = np.asarray(
            [by_parent.get(paragraph.document_id, -np.inf) for paragraph in paragraphs],
            dtype="float32",
        )
        if unit == "chunk_max":
            return chunk_max_scores
        return ((paragraph_scores + chunk_max_scores) / 2.0).astype("float32")

    def semantic_musique_ranking(
        self, scope_id: str, query: str | None = None, query_vector=None,
        db: sqlite3.Connection | None = None,
        chunks: list[tuple[int, Evidence]] | None = None, paragraphs: list[Evidence] | None = None,
        unit: str = "paragraph",
    ) -> list[tuple[Evidence, float]]:
        """Dense ranking over parent paragraphs under the chosen chunking strategy.

        The legacy MiniLM model uses the prebuilt chunk-level FAISS index so its
        numbers reproduce notebook 06. Other models encode the scope paragraphs
        directly, which keeps semantic search scope-bound without a 527k-doc
        re-index and also supplies full parent text to the reranker.
        """
        if db is None:
            with closing(self._connect()) as own:
                return self.semantic_musique_ranking(
                    scope_id, query=query, query_vector=query_vector, db=own,
                    chunks=chunks, paragraphs=paragraphs, unit=unit,
                )
        if chunks is None or paragraphs is None:
            chunks, paragraphs = self._musique_scope(db, scope_id)
        if query_vector is None:
            if not query or not query.strip():
                raise ValueError("Search query must contain text.")
            query_vector = self.encode_queries([query])[0]
        scores = self.semantic_musique_scores(
            scope_id, query_vector, paragraphs, chunks=chunks, unit=unit,
        )
        ranked = [(paragraph, float(score)) for paragraph, score in zip(paragraphs, scores, strict=True)]
        return sorted(ranked, key=lambda item: (-item[1], item[0].document_id))

    @staticmethod
    def fuse_scores(score_matrix, weights, fusion: str = "max"):
        """Fuse one score vector per query variant (rows align with variants)."""
        import numpy as np

        matrix = np.asarray(score_matrix, dtype="float32")
        if matrix.ndim != 2 or matrix.shape[0] != len(weights):
            raise ValueError("score_matrix must have one row per variant weight.")
        weight_array = np.asarray(weights, dtype="float32").reshape(-1, 1)
        if fusion == "max":
            return np.max(matrix * weight_array, axis=0)
        if fusion == "mean":
            total = float(weight_array.sum())
            if total <= 0:
                raise ValueError("Fusion weights must sum to a positive value.")
            return (matrix * weight_array).sum(axis=0) / total
        if fusion == "sum":
            return (matrix * weight_array).sum(axis=0)
        raise ValueError(f"Unknown multi-query fusion: {fusion}")

    def build_query_variants(
        self, query: str, base_ranking: list[tuple[Evidence, float]],
        seed_depth: int = DEFAULT_MULTIQUERY_SEED_DEPTH,
        include_keywords: bool = DEFAULT_MULTIQUERY_INCLUDE_KEYWORDS,
        include_entities: bool = DEFAULT_MULTIQUERY_INCLUDE_ENTITIES,
        bridge_weight: float = DEFAULT_MULTIQUERY_BRIDGE_WEIGHT,
        bridge_natural: bool = DEFAULT_MULTIQUERY_BRIDGE_NATURAL,
    ) -> list[tuple[str, str, float]]:
        """Build lightweight query variants without using gold evidence.

        The bridge query is pseudo-relevance feedback: it extracts capitalised
        entity phrases from the top retrieved paragraph(s) and appends them to
        the question. This targets the second hop of a multi-hop question.
        """
        variants: list[tuple[str, str, float]] = [("original", query, 1.0)]
        if include_keywords:
            keywords = keyword_query(query)
            if keywords and keywords != query:
                variants.append(("keywords", keywords, 1.0))
        if include_entities:
            entities = entity_terms(query)
            if entities:
                variants.append(("entities", " ".join(entities), 1.0))
        seed_text = " ".join(
            document.text for document, _ in base_ranking[:max(1, seed_depth)]
        )
        bridge_terms = entity_terms(seed_text, limit=10)
        if bridge_terms:
            bridge_base = query if bridge_natural else keyword_query(query)
            bridge_text = f"{bridge_base} {' '.join(bridge_terms)}".strip()
            if bridge_text and bridge_text != query:
                variants.append(("bridge", bridge_text, float(bridge_weight)))
        return variants

    @staticmethod
    def build_followup_queries(
        query: str, ranking: list[tuple[Evidence, float]], *,
        seed_depth: int = DEFAULT_ITERATIVE_SEED_DEPTH,
        max_entities: int = DEFAULT_ITERATIVE_MAX_ENTITIES,
        separate_seeds: bool = DEFAULT_ITERATIVE_SEPARATE_SEEDS,
        focus_question_sentences: bool = DEFAULT_ITERATIVE_FOCUS_SENTENCES,
        require_question_match: bool = DEFAULT_ITERATIVE_REQUIRE_QUESTION_MATCH,
        used_entities: set[str] | None = None,
    ) -> list[str]:
        """Build targeted follow-up queries from high-confidence retrieved paragraphs."""
        depth = max(1, int(seed_depth))
        seeds = [document for document, _ in ranking[:depth]]
        if not seeds:
            return []
        groups = [[seed] for seed in seeds] if separate_seeds else [seeds]
        queries: list[str] = []
        for group in groups:
            text = " ".join(seed.text for seed in group)
            entities = bridge_entity_terms(
                text, query, max_entities=max_entities,
                focus_question_sentences=focus_question_sentences,
                require_question_match=require_question_match,
                used=used_entities,
            )
            if not entities:
                continue
            followup = f"{query} {' '.join(entities)}".strip()
            if followup and followup != query and followup not in queries:
                queries.append(followup)
        return queries

    @staticmethod
    def combine_followup_scores(
        fused, score_rows, weight: float, fusion: str = DEFAULT_ITERATIVE_FOLLOWUP_FUSION,
    ):
        """Fuse follow-up query score rows into the current paragraph scores."""
        import numpy as np

        current = np.asarray(fused, dtype="float32")
        if not score_rows:
            return current.copy()
        if float(weight) <= 0:
            raise ValueError("Follow-up weight must be positive.")
        matrix = np.asarray(score_rows, dtype="float32")
        if matrix.ndim != 2 or matrix.shape[1] != current.shape[0]:
            raise ValueError("Follow-up scores must align with the ranked paragraphs.")
        if fusion == "max":
            followup = np.max(matrix, axis=0)
            return np.maximum(current, float(weight) * followup)
        if fusion == "sum":
            followup = np.sum(matrix, axis=0)
            return current + float(weight) * followup
        raise ValueError(f"Unknown iterative follow-up fusion: {fusion}. Choose from max, sum.")

    def iterative_multiquery_musique_ranking(
        self, scope_id: str, query: str, query_vector=None,
        db: sqlite3.Connection | None = None,
        chunks: list[tuple[int, Evidence]] | None = None, paragraphs: list[Evidence] | None = None,
        max_iterations: int | None = None, seed_depth: int | None = None,
        max_entities: int | None = None, followup_weight: float | None = None,
        separate_seeds: bool | None = None, focus_question_sentences: bool | None = None,
        require_question_match: bool | None = None, fusion: str | None = None,
        unit: str | None = None, variant_vectors: dict | None = None,
    ) -> list[tuple[Evidence, float]]:
        """Multi-query retrieval plus a small number of targeted feedback rounds.

        Each iteration extracts novel bridge entities from the current top
        retrieved paragraph(s), encodes question+entity follow-up queries,
        merges their dense scores into the fused scores (deduplicated by parent
        paragraph document id), and stops after ``max_iterations``, when no
        novel bridge entities remain, or when scores cannot change further.
        No gold evidence or external LLM is used.
        """
        if db is None:
            with closing(self._connect()) as own:
                return self.iterative_multiquery_musique_ranking(
                    scope_id, query, query_vector=query_vector, db=own, chunks=chunks,
                    paragraphs=paragraphs, max_iterations=max_iterations, seed_depth=seed_depth,
                    max_entities=max_entities, followup_weight=followup_weight,
                    separate_seeds=separate_seeds,
                    focus_question_sentences=focus_question_sentences,
                    require_question_match=require_question_match, fusion=fusion,
                    unit=unit, variant_vectors=variant_vectors,
                )
        import numpy as np

        if chunks is None or paragraphs is None:
            chunks, paragraphs = self._musique_scope(db, scope_id)
        iterations = (
            self.iterative_max_iterations if max_iterations is None else int(max_iterations)
        )
        if iterations < 0:
            raise ValueError("max_iterations must be non-negative.")
        depth = self.iterative_seed_depth if seed_depth is None else int(seed_depth)
        if depth < 1:
            raise ValueError("seed_depth must be at least 1.")
        entity_limit = (
            self.iterative_max_entities if max_entities is None else int(max_entities)
        )
        if entity_limit < 1:
            raise ValueError("max_entities must be at least 1.")
        weight = (
            self.iterative_followup_weight if followup_weight is None else float(followup_weight)
        )
        if weight <= 0:
            raise ValueError("followup_weight must be positive.")
        fusion_mode = fusion or self.iterative_followup_fusion
        if fusion_mode not in {"max", "sum"}:
            raise ValueError(
                f"Unknown iterative follow-up fusion: {fusion_mode}. Choose from max, sum."
            )
        split_seeds = self.iterative_separate_seeds if separate_seeds is None else bool(separate_seeds)
        focus_sentences = (
            self.iterative_focus_sentences
            if focus_question_sentences is None else bool(focus_question_sentences)
        )
        require_match = (
            self.iterative_require_question_match
            if require_question_match is None else bool(require_question_match)
        )
        semantic_unit = unit or self.semantic_unit

        # Deduplicate paragraphs so fused follow-up evidence cannot duplicate
        # the same parent document (highest/fused score is kept once).
        unique_paragraphs: list[Evidence] = []
        seen_ids: set[str] = set()
        for paragraph in paragraphs:
            if paragraph.document_id in seen_ids:
                continue
            seen_ids.add(paragraph.document_id)
            unique_paragraphs.append(paragraph)
        paragraphs = unique_paragraphs
        if not paragraphs:
            return []

        base_ranking = self.multiquery_musique_ranking(
            scope_id, query, query_vector=query_vector, db=db, chunks=chunks,
            paragraphs=paragraphs, unit=semantic_unit, variant_vectors=variant_vectors,
        )
        base_scores = {document.document_id: float(score) for document, score in base_ranking}
        fused = np.asarray(
            [base_scores[paragraph.document_id] for paragraph in paragraphs], dtype="float32",
        )
        current_ranking = sorted(
            zip(paragraphs, fused, strict=True),
            key=lambda item: (-float(item[1]), item[0].document_id),
        )
        used_entities: set[str] = set()
        for _ in range(iterations):
            followup_queries = self.build_followup_queries(
                query, current_ranking, seed_depth=depth, max_entities=entity_limit,
                separate_seeds=split_seeds, focus_question_sentences=focus_sentences,
                require_question_match=require_match, used_entities=used_entities,
            )
            if not followup_queries:
                break
            followup_vectors = self.encode_queries(followup_queries)
            score_rows = [
                self.semantic_musique_scores(
                    scope_id, vector, paragraphs, chunks=chunks, unit=semantic_unit,
                )
                for vector in followup_vectors
            ]
            updated = self.combine_followup_scores(fused, score_rows, weight, fusion_mode)
            if np.array_equal(updated, fused):
                break
            fused = updated
            current_ranking = sorted(
                zip(paragraphs, fused, strict=True),
                key=lambda item: (-float(item[1]), item[0].document_id),
            )
        return [(document, float(score)) for document, score in current_ranking]

    def multiquery_musique_ranking(
        self, scope_id: str, query: str, query_vector=None,
        db: sqlite3.Connection | None = None,
        chunks: list[tuple[int, Evidence]] | None = None, paragraphs: list[Evidence] | None = None,
        seed_depth: int | None = None, fusion: str | None = None,
        bridge_weight: float | None = None, include_keywords: bool | None = None,
        include_entities: bool | None = None, unit: str | None = None,
        bridge_natural: bool | None = None, variant_vectors: dict | None = None,
    ) -> list[tuple[Evidence, float]]:
        """Dense retrieval with original + keyword/entity/bridge query variants."""
        if db is None:
            with closing(self._connect()) as own:
                return self.multiquery_musique_ranking(
                    scope_id, query, query_vector=query_vector, db=own, chunks=chunks,
                    paragraphs=paragraphs, seed_depth=seed_depth, fusion=fusion,
                    bridge_weight=bridge_weight, include_keywords=include_keywords,
                    include_entities=include_entities, unit=unit, bridge_natural=bridge_natural,
                    variant_vectors=variant_vectors,
                )
        if chunks is None or paragraphs is None:
            chunks, paragraphs = self._musique_scope(db, scope_id)
        if query_vector is None:
            if not query.strip():
                raise ValueError("Search query must contain text.")
            query_vector = self.encode_queries([query])[0]
        depth = max(1, int(seed_depth if seed_depth is not None else self.multiquery_seed_depth))
        fusion_mode = fusion or self.multiquery_fusion
        weight = self.multiquery_bridge_weight if bridge_weight is None else float(bridge_weight)
        keywords = self.multiquery_include_keywords if include_keywords is None else bool(include_keywords)
        entities = self.multiquery_include_entities if include_entities is None else bool(include_entities)
        semantic_unit = unit or self.semantic_unit
        natural = self.multiquery_bridge_natural if bridge_natural is None else bool(bridge_natural)

        base = self.semantic_musique_ranking(
            scope_id, query=query, query_vector=query_vector, db=db, chunks=chunks,
            paragraphs=paragraphs, unit=semantic_unit,
        )
        variants = self.build_query_variants(
            query, base, seed_depth=depth, include_keywords=keywords,
            include_entities=entities, bridge_weight=weight,
            bridge_natural=natural,
        )
        vectors = dict(variant_vectors or {})
        for name, text, _ in variants:
            if name == "original":
                vectors.setdefault(name, query_vector)
            elif name not in vectors:
                vectors[name] = self.encode_queries([text])[0]
        score_rows = [
            self.semantic_musique_scores(scope_id, vectors[name], paragraphs, chunks=chunks, unit=semantic_unit)
            for name, _, _ in variants
        ]
        fused = self.fuse_scores(score_rows, [variant_weight for _, _, variant_weight in variants], fusion_mode)
        ranked = [(paragraph, float(score)) for paragraph, score in zip(paragraphs, fused, strict=True)]
        return sorted(ranked, key=lambda item: (-item[1], item[0].document_id))

    def complementary_rerank(
        self, query: str, candidates: list[Evidence], candidate_vectors=None,
        pool: int = 20, diversity: float | None = None, top_k: int | None = None,
        scores: list[float] | None = None,
    ) -> list[tuple[Evidence, float]]:
        """Cross-encoder rerank followed by diversity-aware (MMR) selection.

        Pure relevance selection is ``diversity=0``. A small positive diversity
        penalises candidates that are near-duplicates of already selected
        evidence, which protects complementary second-hop paragraphs.
        """
        import numpy as np

        candidates = list(candidates[:max(1, pool)])
        if not candidates:
            return []
        if scores is None:
            scores = self.score_pairs([(query, candidate.text) for candidate in candidates])
        score_array = np.asarray(scores, dtype="float32").reshape(-1)
        if score_array.shape[0] != len(candidates):
            raise ValueError("scores must align with candidates.")
        if candidate_vectors is None:
            candidate_vectors = self.encode_queries([candidate.text for candidate in candidates])
        vectors = np.asarray(candidate_vectors, dtype="float32")
        if vectors.ndim != 2 or vectors.shape[0] != len(candidates):
            raise ValueError("candidate_vectors must align with candidates.")
        diversity = self.complementary_diversity if diversity is None else float(diversity)
        if not 0.0 <= diversity <= 1.0:
            raise ValueError("diversity must be between 0 and 1.")
        low, high = float(score_array.min()), float(score_array.max())
        relevance = (score_array - low) / (high - low) if high > low else np.ones_like(score_array)
        selected: list[int] = []
        remaining = list(range(len(candidates)))
        while remaining:
            if not selected:
                best = max(remaining, key=lambda idx: (relevance[idx], -idx))
            else:
                similarities = vectors[remaining] @ vectors[selected].T
                max_similarity = similarities.max(axis=1)
                values = (1.0 - diversity) * relevance[remaining] - diversity * max_similarity
                best = remaining[int(np.argmax(values))]
            selected.append(best)
            remaining.remove(best)
        ranked = [(candidates[idx], float(score_array[idx])) for idx in selected]
        return ranked[:top_k] if top_k is not None else ranked

    @staticmethod
    def hybrid_musique_ranking(
        semantic_ranking: list[tuple[Evidence, float]],
        bm25_ranking: list[tuple[Evidence, float]],
        weights: tuple[float, float] | None = None,
        rrf_k: int = 60,
    ) -> list[tuple[Evidence, float]]:
        """Weighted reciprocal-rank fusion at the parent-paragraph level."""
        w_semantic, w_bm25 = weights or DEFAULT_HYBRID_WEIGHTS
        if w_semantic < 0 or w_bm25 < 0 or (w_semantic == 0 and w_bm25 == 0):
            raise ValueError("Hybrid weights must be non-negative and not both zero.")
        scores: dict[str, float] = {}
        documents: dict[str, Evidence] = {}
        for ranking, weight in ((semantic_ranking, w_semantic), (bm25_ranking, w_bm25)):
            for rank, (document, _) in enumerate(ranking, start=1):
                documents.setdefault(document.document_id, document)
                scores[document.document_id] = scores.get(document.document_id, 0.0) + weight / (rrf_k + rank)
        return sorted(((documents[doc_id], score) for doc_id, score in scores.items()),
                      key=lambda item: (-item[1], item[0].document_id))

    def score_pairs(
        self, pairs: list[tuple[str, str]], batch_size: int | None = None,
    ) -> list[float]:
        """Batch-score (query, text) pairs with the cross-encoder, length-sorted for speed."""
        if not pairs:
            return []
        import torch

        tokenizer, model = self._get_reranker()
        device = self._reranker_device
        size = max(1, batch_size or self.rerank_batch_size)
        scores = [0.0] * len(pairs)
        order = sorted(range(len(pairs)), key=lambda index: len(pairs[index][1]))
        for start in range(0, len(order), size):
            indices = order[start:start + size]
            encoded = tokenizer(
                [pairs[index][0] for index in indices],
                [pairs[index][1] for index in indices],
                padding=True, truncation=True, max_length=self.rerank_max_length, return_tensors="pt",
            ).to(device)
            with torch.inference_mode():
                logits = model(**encoded).logits.reshape(-1).float().cpu().tolist()
            for index, score in zip(indices, logits, strict=True):
                scores[index] = score
        return scores

    def rerank(self, query: str, candidates: list[Evidence], top_k: int | None = None) -> list[tuple[Evidence, float]]:
        """Score (query, paragraph) pairs with the configured cross-encoder."""
        if not candidates:
            return []
        scores = self.score_pairs([(query, candidate.text) for candidate in candidates])
        ranked = sorted(zip(candidates, scores, strict=True), key=lambda item: (-item[1], item[0].document_id))
        return ranked[:top_k] if top_k is not None else ranked

    def _rerank_ranking(self, query: str, ranking: list[tuple[Evidence, float]], depth: int | None = None):
        depth = max(1, depth or self.rerank_depth)
        candidates = [document for document, _ in ranking[:depth]]
        reranked = self.rerank(query, candidates)
        # If a caller asks for more than depth, append the untouched tail.
        if len(reranked) < len(candidates):
            reranked_ids = {doc.document_id for doc, _ in reranked}
            reranked.extend((doc, score) for doc, score in ranking[:depth] if doc.document_id not in reranked_ids)
        return reranked

    # --------------------------------------------------------------- search
    @staticmethod
    def _format_hits(ranking: list[tuple[Evidence, float]], top_k: int) -> list[dict]:
        return [
            {
                "document_id": document.document_id,
                "text": document.text,
                "source_type": document.source_type,
                "relevance_score": float(score),
            }
            for document, score in ranking[:top_k]
        ]

    @staticmethod
    def _rank(query: str, documents: list[Evidence], dataset: str, top_k: int) -> list[dict]:
        """Legacy chunk-level BM25 for the game collections."""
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

    def rank_musique(
        self, scope_id: str, query: str, ranker: str = "semantic", top_k: int = 10,
        weights: tuple[float, float] | None = None, rerank_depth: int | None = None,
        query_vector=None, db: sqlite3.Connection | None = None,
    ) -> list[dict]:
        """Rank one MuSiQue scope with any supported ranker."""
        if ranker not in RANKERS:
            raise ValueError(f"Unknown ranker: {ranker}. Choose from {', '.join(RANKERS)}.")
        if not query.strip():
            raise ValueError("Search query must contain text.")
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20.")
        if db is None:
            with closing(self._connect()) as own:
                return self.rank_musique(scope_id, query, ranker=ranker, top_k=top_k, weights=weights,
                                         rerank_depth=rerank_depth, query_vector=query_vector, db=own)
        chunks, paragraphs = self._musique_scope(db, scope_id)
        if ranker == "bm25":
            ranking = self.bm25_musique_ranking(scope_id, query, db=db, chunks=chunks, paragraphs=paragraphs)
        elif ranker == "semantic":
            ranking = self.semantic_musique_ranking(
                scope_id, query=query, query_vector=query_vector, db=db, chunks=chunks,
                paragraphs=paragraphs, unit=self.semantic_unit,
            )
        elif ranker in {"multiquery", "multiquery_rerank", "iterative_multiquery"}:
            if ranker == "iterative_multiquery":
                ranking = self.iterative_multiquery_musique_ranking(
                    scope_id, query=query, query_vector=query_vector, db=db, chunks=chunks,
                    paragraphs=paragraphs,
                )
            else:
                ranking = self.multiquery_musique_ranking(
                    scope_id, query=query, query_vector=query_vector, db=db, chunks=chunks,
                    paragraphs=paragraphs,
                )
        elif ranker == "semantic_rerank":
            ranking = self.semantic_musique_ranking(
                scope_id, query=query, query_vector=query_vector, db=db, chunks=chunks,
                paragraphs=paragraphs, unit=self.semantic_unit,
            )
            ranking = self._rerank_ranking(query, ranking, depth=rerank_depth)
        else:
            semantic = self.semantic_musique_ranking(
                scope_id, query=query, query_vector=query_vector, db=db, chunks=chunks,
                paragraphs=paragraphs, unit=self.semantic_unit,
            )
            bm25 = self.bm25_paragraph_musique_ranking(query, paragraphs)
            ranking = self.hybrid_musique_ranking(semantic, bm25, weights=weights)
            if ranker == "hybrid_rerank":
                ranking = self._rerank_ranking(query, ranking, depth=rerank_depth)
        if ranker == "multiquery_rerank":
            depth = max(1, int(rerank_depth or self.rerank_depth))
            candidates = [document for document, _ in ranking[:depth]]
            vectors = self._scope_vectors(scope_id, paragraphs)
            offset = {paragraph.document_id: index for index, paragraph in enumerate(paragraphs)}
            candidate_vectors = vectors[[offset[document.document_id] for document in candidates]]
            reranked = self.complementary_rerank(
                query, candidates, candidate_vectors=candidate_vectors, pool=depth,
            )
            seen = {document.document_id for document, _ in reranked}
            reranked.extend((document, score) for document, score in ranking if document.document_id not in seen)
            ranking = reranked
        return self._format_hits(ranking, top_k)

    def search(
        self, dataset: str, scope_id: str, query: str, top_k: int = 5, ranker: str = "bm25",
        weights: tuple[float, float] | None = None, rerank_depth: int | None = None,
    ) -> list[dict]:
        self._require_collection(dataset)
        if not query.strip():
            raise ValueError("Search query must contain text.")
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20.")
        if ranker not in RANKERS:
            raise ValueError(f"Unknown ranker: {ranker}. Choose from {', '.join(RANKERS)}.")
        scopes = self._known_scopes(dataset)
        if scope_id not in scopes:
            raise LookupError(f"Unknown scope in {dataset}: {scope_id}")
        if dataset == "musique":
            return self.rank_musique(scope_id, query, ranker=ranker, top_k=top_k, weights=weights,
                                     rerank_depth=rerank_depth)
        if ranker != "bm25":
            raise ValueError("Semantic, hybrid and rerank rankers are only available for the MuSiQue collection.")
        return self._rank(query, scopes[scope_id], dataset, top_k)

    # ----------------------------------------------------------- evaluation
    def evaluate_musique_dev(
        self, ks: tuple[int, ...] = (1, 3, 5, 10), ranker: str = "bm25",
        weights: tuple[float, float] | None = None, rerank_depth: int | None = None,
    ) -> dict:
        """Macro-average exact notebook-scope evidence precision and recall.

        The return shape stays compatible with notebooks 13 and 14. The
        enhanced benchmark (held-out split, per-hop, nDCG, bootstrap CIs) lives
        in ``evaluation/retrieval_enhancement.py``.
        """
        self._require_collection("musique")
        if not ks or not all(1 <= k <= 20 for k in ks):
            raise ValueError("Evaluation cutoffs must be between 1 and 20.")
        if ranker not in RANKERS:
            raise ValueError(f"Unknown ranker: {ranker}. Choose from {', '.join(RANKERS)}.")
        cutoffs = sorted(set(ks))
        max_k = max(cutoffs)
        counts = {k: [0.0, 0.0, 0.0] for k in cutoffs}
        examples = 0
        with closing(self._connect()) as db:
            for scope, row in self._questions.items():
                if row["split"] != "dev" or not row["supporting_indices"]:
                    continue
                parents = {f"musique/dev/{scope}/{paragraph}" for paragraph in row["supporting_indices"]}
                chunks, paragraphs = self._musique_scope(db, scope)
                if not parents <= {paragraph.document_id for paragraph in paragraphs}:
                    raise ValueError(f"Notebook 06 lookup is missing labeled evidence for {scope}.")
                results = self.rank_musique(
                    scope, row["question"], ranker=ranker, top_k=max_k, weights=weights,
                    rerank_depth=rerank_depth, db=db,
                )
                retrieved = [result["document_id"] for result in results]
                for k, scores in counts.items():
                    matched = len(parents.intersection(retrieved[:k]))
                    scores[0] += matched / k
                    scores[1] += matched / len(parents)
                    scores[2] += 1.0 if matched == len(parents) else 0.0
                examples += 1
        if not examples:
            raise ValueError("No labeled MuSiQue development questions found.")
        return {
            "collection": "musique", "split": "dev", "examples": examples,
            "candidate_scope": "gold question scope", "ranker": ranker,
            "semantic_unit": self.semantic_unit if ranker != "bm25" else None,
            "embedding_model": self.embedding_model if ranker != "bm25" else None,
            "reranker_model": self.reranker_model
            if ranker in {"semantic_rerank", "hybrid_rerank", "multiquery_rerank"} else None,
            "metrics": [
                {
                    "k": k,
                    "precision": precision / examples,
                    "recall": recall / examples,
                    "all_evidence": all_evidence / examples,
                }
                for k, (precision, recall, all_evidence) in counts.items()
            ],
        }

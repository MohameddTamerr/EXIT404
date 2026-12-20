import numpy as np

from backend.retrieval.notebook_retriever import (
    DEFAULT_COMPLEMENTARY_DIVERSITY,
    DEFAULT_MULTIQUERY_BRIDGE_NATURAL,
    DEFAULT_MULTIQUERY_BRIDGE_WEIGHT,
    DEFAULT_MULTIQUERY_FUSION,
    DEFAULT_MULTIQUERY_INCLUDE_ENTITIES,
    DEFAULT_MULTIQUERY_INCLUDE_KEYWORDS,
    DEFAULT_MULTIQUERY_SEED_DEPTH,
    DEFAULT_SEMANTIC_UNIT,
    Evidence,
    NotebookRetriever,
    entity_terms,
    keyword_query,
)
from evaluation.multihop_improvement import (
    hop_balanced_sample,
    score_unit,
    variant_names_for_config,
)


def _retriever(tmp_path):
    return NotebookRetriever(data_dir=tmp_path, embedding_model="not-installed")


def test_keyword_query_and_entity_terms():
    question = "What is the southern tip of the continent where Togo is located named?"
    assert keyword_query(question) == "southern tip continent Togo located named"
    terms = entity_terms("Togo is a country in West Africa. The Republic of Togo borders Ghana.")
    assert terms[0] == "Togo"
    assert "West Africa" in terms
    assert len(terms) == len({term.lower() for term in terms})


def test_fuse_scores_max_mean_and_weighted_sum():
    matrix = np.asarray([[0.9, 0.1], [0.2, 0.8]], dtype=np.float32)
    assert np.allclose(NotebookRetriever.fuse_scores(matrix, [1.0, 1.0], "max"), [0.9, 0.8])
    assert np.allclose(NotebookRetriever.fuse_scores(matrix, [1.0, 1.0], "mean"), [0.55, 0.45])
    assert np.allclose(NotebookRetriever.fuse_scores(matrix, [2.0, 1.0], "sum"), [2.0, 1.0])


def test_build_query_variants_uses_retrieved_text_not_gold(tmp_path):
    retriever = _retriever(tmp_path)
    evidence = Evidence("doc/1", "Togo is a country in West Africa.", "paragraph")
    variants = retriever.build_query_variants(
        "Where is Togo located?", [(evidence, 1.0)],
        seed_depth=1, include_keywords=True,
    )
    names = [name for name, _, _ in variants]
    assert names[0] == "original"
    assert "keywords" in names
    bridge = next(text for name, text, _ in variants if name == "bridge")
    assert "Togo" in bridge and "West Africa" in bridge


def test_semantic_chunk_max_scores_differ_from_paragraph_scores(tmp_path):
    retriever = _retriever(tmp_path)
    paragraphs = [
        Evidence("musique/dev/q/0", "zero", "paragraph"),
        Evidence("musique/dev/q/1", "one", "paragraph"),
    ]
    chunks = [
        (0, Evidence("musique/dev/q/0_chunk_0", "a", "paragraph")),
        (1, Evidence("musique/dev/q/0_chunk_1", "b", "paragraph")),
        (2, Evidence("musique/dev/q/1_chunk_0", "c", "paragraph")),
    ]
    retriever.prime_scope_vectors(
        "q", np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32))
    retriever.prime_scope_chunk_vectors(
        "q", np.asarray([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32))
    query = np.asarray([1.0, 0.0], dtype=np.float32)
    paragraph = retriever.semantic_musique_scores(
        "q", query, paragraphs, chunks=chunks, unit="paragraph")
    chunk_max = retriever.semantic_musique_scores(
        "q", query, paragraphs, chunks=chunks, unit="chunk_max")
    combined = retriever.semantic_musique_scores(
        "q", query, paragraphs, chunks=chunks, unit="paragraph+chunk_max")
    assert np.allclose(paragraph, [0.0, 1.0])
    assert np.allclose(chunk_max, [1.0, 0.0])
    assert np.allclose(combined, [0.5, 0.5])


def test_multiquery_fusion_uses_bridge_scores_without_gold(tmp_path):
    retriever = _retriever(tmp_path)
    paragraphs = [
        Evidence("musique/dev/q/0", "Alpha country", "paragraph"),
        Evidence("musique/dev/q/1", "Beta country", "paragraph"),
    ]
    retriever.prime_scope_vectors(
        "q", np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32))
    original = np.asarray([1.0, 0.0], dtype=np.float32)
    bridge = np.asarray([0.0, 1.0], dtype=np.float32)
    strong = retriever.multiquery_musique_ranking(
        "q", "Where is Alpha located?", query_vector=original,
        db=object(), chunks=[], paragraphs=paragraphs, unit="paragraph",
        seed_depth=1, fusion="max", bridge_weight=1.2, include_keywords=False,
        include_entities=False, bridge_natural=False,
        variant_vectors={"original": original, "bridge": bridge},
    )
    weak = retriever.multiquery_musique_ranking(
        "q", "Where is Alpha located?", query_vector=original,
        db=object(), chunks=[], paragraphs=paragraphs, unit="paragraph",
        seed_depth=1, fusion="max", bridge_weight=0.5, include_keywords=False,
        include_entities=False, bridge_natural=False,
        variant_vectors={"original": original, "bridge": bridge},
    )
    assert [document.document_id for document, _ in strong][0] == "musique/dev/q/0"
    assert [document.document_id for document, _ in weak][0] == "musique/dev/q/1"


def test_complementary_rerank_prefers_novel_evidence_when_diversity_enabled(tmp_path):
    retriever = _retriever(tmp_path)
    evidence = [Evidence(name, name, "paragraph") for name in ("a", "b", "c")]
    vectors = np.asarray([[1.0, 0.0], [0.99, 0.14], [0.0, 1.0]], dtype=np.float32)
    scores = [10.0, 9.0, 8.0]
    pure = retriever.complementary_rerank(
        "q", evidence, candidate_vectors=vectors, scores=scores, diversity=0.0, pool=3)
    assert [document.document_id for document, _ in pure] == ["a", "b", "c"]
    diverse = retriever.complementary_rerank(
        "q", evidence, candidate_vectors=vectors, scores=scores, diversity=0.5, pool=3)
    assert [document.document_id for document, _ in diverse][:2] == ["a", "c"]


def test_score_unit_matches_retriever(tmp_path):
    retriever = _retriever(tmp_path)
    paragraphs = [
        Evidence("musique/dev/q/0", "zero", "paragraph"),
        Evidence("musique/dev/q/1", "one", "paragraph"),
    ]
    chunks = [
        (0, Evidence("musique/dev/q/0_chunk_0", "a", "paragraph")),
        (1, Evidence("musique/dev/q/0_chunk_1", "b", "paragraph")),
        (2, Evidence("musique/dev/q/1_chunk_0", "c", "paragraph")),
    ]
    paragraph_vectors = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    chunk_vectors = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    retriever.prime_scope_vectors("q", paragraph_vectors)
    retriever.prime_scope_chunk_vectors("q", chunk_vectors)
    record = {
        "vectors": paragraph_vectors,
        "chunk_vectors": chunk_vectors,
        "chunk_parent_indices": np.asarray([0, 0, 1], dtype=np.int64),
        "doc_ids": [paragraph.document_id for paragraph in paragraphs],
    }
    query = np.asarray([1.0, 0.0], dtype=np.float32)
    for unit in ("paragraph", "chunk_max", "paragraph+chunk_max"):
        expected = retriever.semantic_musique_scores(
            "q", query, paragraphs, chunks=chunks, unit=unit)
        assert np.allclose(score_unit(record, query, unit), expected)


def test_hop_balanced_sample_is_deterministic_and_excludes_duplicates():
    rows = [
        {"question_id": f"q{index}", "question": f"question {index}",
         "split": "train", "answerable": True, "supporting_indices": [0],
         "decomposition": [{}] * hops}
        for index, hops in enumerate([2] * 5 + [3] * 4 + [4] * 3)
    ]
    rows.append({"question_id": "devdup", "question": "duplicate",
                 "split": "dev", "answerable": True, "supporting_indices": [0],
                 "decomposition": [{}, {}]})
    first = hop_balanced_sample(rows, 2, 404, exclude_ids={"devdup"})
    second = hop_balanced_sample(rows, 2, 404, exclude_ids={"devdup"})
    assert [row["question_id"] for row in first] == [row["question_id"] for row in second]
    assert len(first) == 6
    counts = {2: 0, 3: 0, 4: 0}
    for row in first:
        counts[len(row["decomposition"])] += 1
    assert counts == {2: 2, 3: 2, 4: 2}


def test_variant_names_for_config():
    config = {
        "unit": "paragraph", "seed_depth": 2, "bridge_natural": True,
        "include_keywords": True, "include_entities": False,
        "fusion": "max", "bridge_weight": 1.25,
    }
    assert variant_names_for_config(config) == [
        ("original", 1.0), ("keywords", 1.0), ("bridge_natural_2", 1.25),
    ]


def test_production_defaults_match_train_selected_multiquery_config():
    assert DEFAULT_SEMANTIC_UNIT == "paragraph"
    assert DEFAULT_MULTIQUERY_SEED_DEPTH == 1
    assert DEFAULT_MULTIQUERY_FUSION == "max"
    assert DEFAULT_MULTIQUERY_BRIDGE_WEIGHT == 1.25
    assert DEFAULT_MULTIQUERY_INCLUDE_KEYWORDS is False
    assert DEFAULT_MULTIQUERY_INCLUDE_ENTITIES is True
    assert DEFAULT_MULTIQUERY_BRIDGE_NATURAL is True
    # Experimental reranker default (rejected on train); not a selected gain.
    assert 0.0 <= DEFAULT_COMPLEMENTARY_DIVERSITY <= 1.0

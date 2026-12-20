import numpy as np
import pytest

from backend.retrieval.notebook_retriever import (
    DEFAULT_ITERATIVE_FOLLOWUP_FUSION,
    DEFAULT_ITERATIVE_FOLLOWUP_WEIGHT,
    DEFAULT_ITERATIVE_MAX_ENTITIES,
    DEFAULT_ITERATIVE_MAX_ITERATIONS,
    DEFAULT_ITERATIVE_REQUIRE_QUESTION_MATCH,
    DEFAULT_ITERATIVE_SEED_DEPTH,
    DEFAULT_ITERATIVE_SEPARATE_SEEDS,
    RANKERS,
    Evidence,
    NotebookRetriever,
    bridge_entity_terms,
    clean_entity_terms,
)
from evaluation.iterative_multiquery import build_train_splits, tuning_grid


def _retriever(tmp_path):
    return NotebookRetriever(data_dir=tmp_path, embedding_model="not-installed")


def _paragraphs():
    return [
        Evidence("p1", "Alpha is in Beta.", "paragraph"),
        Evidence("p2", "Alpha is also in Gamma.", "paragraph"),
        Evidence("p3", "Delta is elsewhere.", "paragraph"),
    ]


def test_clean_and_bridge_entity_terms_are_question_aware():
    text = "Although the Alpha is in Beta, the Gamma region is nearby."
    assert clean_entity_terms(text)[:2] == ["Alpha", "Beta"]
    selected = bridge_entity_terms(
        text, "Where is Alpha?", max_entities=8, focus_question_sentences=True)
    assert selected == ["Beta", "Gamma"]
    focused_sentences = bridge_entity_terms(
        "Gamma is elsewhere. Alpha is in Beta.",
        "Where is Alpha?", max_entities=8, focus_question_sentences=True)
    assert focused_sentences == ["Beta"]
    assert bridge_entity_terms(
        "Gamma is elsewhere.", "Where is Alpha?", require_question_match=True) == []
    used = {"beta"}
    assert bridge_entity_terms(
        text, "Where is Alpha?", focus_question_sentences=True, used=used) == ["Gamma"]


def test_build_followup_queries_uses_separate_seeds_and_deduplicates(tmp_path):
    retriever = _retriever(tmp_path)
    p1, p2, p3 = _paragraphs()
    ranking = [(p1, 0.9), (p2, 0.8), (p3, 0.7)]
    used: set[str] = set()
    separate = retriever.build_followup_queries(
        "Where is Alpha?", ranking, seed_depth=2, separate_seeds=True,
        focus_question_sentences=True, used_entities=used,
    )
    assert separate == ["Where is Alpha? Beta", "Where is Alpha? Gamma"]
    assert retriever.build_followup_queries(
        "Where is Alpha?", ranking, seed_depth=2, separate_seeds=True,
        focus_question_sentences=True, used_entities=used,
    ) == []
    combined = retriever.build_followup_queries(
        "Where is Alpha?", ranking, seed_depth=2, separate_seeds=False,
        focus_question_sentences=True,
    )
    assert combined == ["Where is Alpha? Beta Gamma"]


def test_combine_followup_scores_max_and_sum():
    fused = np.asarray([0.9, 0.8, 0.7], dtype=np.float32)
    rows = [np.asarray([0.0, 1.0, 0.5], dtype=np.float32),
            np.asarray([0.1, 0.2, 0.3], dtype=np.float32)]
    max_fused = NotebookRetriever.combine_followup_scores(fused, rows, 1.25, "max")
    assert np.allclose(max_fused, [0.9, 1.25, 0.7])
    sum_fused = NotebookRetriever.combine_followup_scores(fused, rows, 1.0, "sum")
    assert np.allclose(sum_fused, [1.0, 2.0, 1.5])
    with pytest.raises(ValueError):
        NotebookRetriever.combine_followup_scores(fused, rows, 1.0, "mean")
    with pytest.raises(ValueError):
        NotebookRetriever.combine_followup_scores(fused, [np.asarray([1.0])], 1.0, "max")


def test_iterative_ranking_merges_followup_scores_and_stops(tmp_path, monkeypatch):
    retriever = _retriever(tmp_path)
    p1, p2, p3 = _paragraphs()
    paragraphs = [p1, p2, p3]
    retriever.prime_scope_vectors(
        "q", np.asarray([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32))
    original = np.asarray([1.0, 0.0], dtype=np.float32)

    def fake_multiquery(scope_id, query, **kwargs):
        return [(paragraph, score) for paragraph, score in zip(
            kwargs["paragraphs"], (0.9, 0.8, 0.7), strict=True)]

    calls = []

    def fake_encode(queries, batch_size=64):
        calls.extend(queries)
        return np.asarray([[0.0, 1.0] for _ in queries], dtype=np.float32)

    monkeypatch.setattr(retriever, "multiquery_musique_ranking", fake_multiquery)
    monkeypatch.setattr(retriever, "encode_queries", fake_encode)
    ranking = retriever.iterative_multiquery_musique_ranking(
        "q", "Where is Alpha?", query_vector=original, db=object(), chunks=[],
        paragraphs=paragraphs, max_iterations=2, seed_depth=2, max_entities=4,
        followup_weight=1.25, separate_seeds=True,
        focus_question_sentences=True, require_question_match=False,
    )
    assert [document.document_id for document, _ in ranking] == ["p2", "p3", "p1"]
    # Second iteration reads the reordered top-2 (p2 has a used entity, p3 has
    # a novel fallback entity because require_question_match=False), then stops
    # because scores cannot change further.
    assert calls == [
        "Where is Alpha? Beta", "Where is Alpha? Gamma", "Where is Alpha? Delta"]
    zero = retriever.iterative_multiquery_musique_ranking(
        "q", "Where is Alpha?", query_vector=original, db=object(), chunks=[],
        paragraphs=paragraphs, max_iterations=0,
    )
    assert [document.document_id for document, _ in zero] == ["p1", "p2", "p3"]


def test_iterative_ranking_deduplicates_parent_paragraphs(tmp_path, monkeypatch):
    retriever = _retriever(tmp_path)
    p1 = Evidence("p1", "lowercase text without entities", "paragraph")
    p2 = Evidence("p2", "another lowercase paragraph", "paragraph")
    retriever.prime_scope_vectors(
        "q", np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))

    def fake_multiquery(scope_id, query, **kwargs):
        return [(paragraph, 1.0) for paragraph in kwargs["paragraphs"]]

    monkeypatch.setattr(retriever, "multiquery_musique_ranking", fake_multiquery)
    ranking = retriever.iterative_multiquery_musique_ranking(
        "q", "Where is it?", query_vector=np.asarray([1.0, 0.0], dtype=np.float32),
        db=object(), chunks=[], paragraphs=[p1, p1, p2],
        max_iterations=2, require_question_match=True,
    )
    ids = [document.document_id for document, _ in ranking]
    assert ids == ["p1", "p2"]
    assert len(ids) == len(set(ids))


def test_iterative_ranking_handles_empty_and_noisy_inputs(tmp_path, monkeypatch):
    retriever = _retriever(tmp_path)
    assert retriever.iterative_multiquery_musique_ranking(
        "q", "Where is it?", query_vector=np.asarray([1.0, 0.0], dtype=np.float32),
        db=object(), chunks=[], paragraphs=[], max_iterations=2,
    ) == []

    noisy = Evidence("p1", "the quick brown fox jumps", "paragraph")
    retriever.prime_scope_vectors("q", np.asarray([[1.0, 0.0]], dtype=np.float32))

    def fake_multiquery(scope_id, query, **kwargs):
        return [(noisy, 1.0)]

    def fail_encode(*args, **kwargs):
        raise AssertionError("No follow-up query should be encoded without bridge entities.")

    monkeypatch.setattr(retriever, "multiquery_musique_ranking", fake_multiquery)
    monkeypatch.setattr(retriever, "encode_queries", fail_encode)
    ranking = retriever.iterative_multiquery_musique_ranking(
        "q", "Where is it?", query_vector=np.asarray([1.0, 0.0], dtype=np.float32),
        db=object(), chunks=[], paragraphs=[noisy], max_iterations=2,
    )
    assert [document.document_id for document, _ in ranking] == ["p1"]


def test_iterative_ranker_is_registered_and_api_schema_accepts_it():
    from app.schemas import NotebookSearchRequest

    assert "iterative_multiquery" in RANKERS
    request = NotebookSearchRequest(
        dataset="musique", scope_id="q", query="where is it",
        ranker="iterative_multiquery",
    )
    assert request.ranker == "iterative_multiquery"
    assert NotebookSearchRequest(
        dataset="musique", scope_id="q", query="where is it").ranker == "bm25"


def test_iterative_defaults_match_frozen_train_selection():
    assert DEFAULT_ITERATIVE_MAX_ITERATIONS == 2
    assert DEFAULT_ITERATIVE_SEED_DEPTH == 2
    assert DEFAULT_ITERATIVE_MAX_ENTITIES == 4
    assert DEFAULT_ITERATIVE_FOLLOWUP_WEIGHT == 1.25
    assert DEFAULT_ITERATIVE_FOLLOWUP_FUSION == "max"
    assert DEFAULT_ITERATIVE_SEPARATE_SEEDS is True
    assert DEFAULT_ITERATIVE_REQUIRE_QUESTION_MATCH is False


def test_train_validation_split_is_deterministic_and_disjoint():
    rows = []
    for index in range(60):
        hops = 2 + index % 3
        rows.append({
            "question_id": f"train-{index:03d}",
            "question": f"Unique question {index} about topic {index} and place {index}?",
            "split": "train", "answerable": True, "supporting_indices": [0],
            "decomposition": [{}] * hops,
        })
    dev = [{
        "question_id": "dev-1", "question": "A separate dev question about elsewhere?",
        "split": "dev", "answerable": True, "supporting_indices": [0],
        "decomposition": [{}, {}],
    }]
    first = build_train_splits(
        rows, dev, tune_per_hop=3, validation_per_hop=3, seed=404, validation_seed=405)
    second = build_train_splits(
        rows, dev, tune_per_hop=3, validation_per_hop=3, seed=404, validation_seed=405)
    tune_a, validation_a, audit_a = first
    tune_b, validation_b, audit_b = second
    assert [row["question_id"] for row in tune_a] == [row["question_id"] for row in tune_b]
    assert [row["question_id"] for row in validation_a] == [
        row["question_id"] for row in validation_b]
    assert not ({row["question_id"] for row in tune_a} & {
        row["question_id"] for row in validation_a})
    assert audit_a["tune_vs_validation"]["id_overlap"] == 0
    assert audit_a["tune_vs_validation"]["exact_text_overlap"] == 0
    assert audit_a["tune_internal"]["near_duplicate_pairs_ge_0_90"] == 0
    assert tuning_grid() == tuning_grid()

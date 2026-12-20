import json

import pytest

from backend.retrieval.notebook_retriever import (
    Evidence,
    NotebookRetriever,
    RANKERS,
    _merge_overlapping_chunks,
)
from evaluation.retrieval_enhancement import score_ranking, stratified_sample


def test_hybrid_rrf_respects_weights_and_is_deterministic():
    a, b, c = (Evidence(name, name, "paragraph") for name in ("a", "b", "c"))
    semantic = [(a, 0.9), (b, 0.8), (c, 0.1)]
    bm25 = [(c, 5.0), (b, 4.0), (a, 1.0)]

    semantic_heavy = NotebookRetriever.hybrid_musique_ranking(semantic, bm25, weights=(10.0, 1.0))
    bm25_heavy = NotebookRetriever.hybrid_musique_ranking(semantic, bm25, weights=(1.0, 10.0))

    assert semantic_heavy[0][0].document_id == "a"
    assert bm25_heavy[0][0].document_id == "c"
    with pytest.raises(ValueError):
        NotebookRetriever.hybrid_musique_ranking(semantic, bm25, weights=(0.0, 0.0))


def test_paragraph_bm25_keeps_unmatched_paragraphs_in_stable_order():
    paragraphs = [Evidence("p2", "gamma delta", "paragraph"), Evidence("p1", "alpha beta", "paragraph")]
    ranked = NotebookRetriever.bm25_paragraph_musique_ranking("alpha", paragraphs)
    assert [document.document_id for document, _ in ranked] == ["p1", "p2"]
    assert ranked[1][1] == 0.0


def test_merged_paragraph_is_returned_by_semantic_and_bm25_paths(tmp_path):
    overlapping = "A long paragraph about lanterns " + "word " * 20
    first = overlapping[:60]
    second = overlapping[30:]
    assert _merge_overlapping_chunks([first, second]) == overlapping

    (tmp_path / "musique_questions.jsonl").write_text(json.dumps({
        "question_id": "q1", "question": "Where is the lantern?", "split": "dev",
        "supporting_indices": [0], "answerable": True, "decomposition": [],
    }) + "\n", encoding="utf-8")
    lookup = tmp_path / "vector_store" / "musique_full_lookup.db"
    lookup.parent.mkdir(parents=True)
    import sqlite3
    with sqlite3.connect(lookup) as db:
        db.execute("CREATE TABLE documents (vector_id INTEGER PRIMARY KEY, scope_id TEXT, document_id TEXT, text TEXT)")
        prefix = "musique/dev/q1/0_chunk_"
        db.executemany("INSERT INTO documents VALUES (?, ?, ?, ?)", [
            (0, "q1", prefix + "0", first),
            (1, "q1", prefix + "1", second),
        ])
    retriever = NotebookRetriever(data_dir=tmp_path, embedding_model="not-installed")
    chunks, paragraphs = retriever.musique_scope("q1")
    assert len(chunks) == 2
    assert [paragraph.document_id for paragraph in paragraphs] == ["musique/dev/q1/0"]
    assert paragraphs[0].text == overlapping
    ranking = retriever.bm25_musique_ranking("q1", "lanterns", chunks=chunks, paragraphs=paragraphs)
    assert ranking[0][0].text == overlapping


def test_valid_rankers_are_declared():
    assert RANKERS == (
        "bm25", "semantic", "hybrid", "semantic_rerank", "hybrid_rerank",
        "multiquery", "multiquery_rerank", "iterative_multiquery",
    )


def test_score_ranking_metrics():
    metrics = score_ranking(["gold1", "noise", "gold2"], {"gold1", "gold2"})
    assert metrics["precision_at_1"] == 1.0
    assert metrics["recall_at_1"] == 0.5
    assert metrics["recall_at_5"] == 1.0
    assert metrics["all_evidence_at_5"] == 1.0
    assert metrics["all_evidence_at_10"] == 1.0
    assert metrics["mrr_at_10"] == 1.0
    assert 0.0 < metrics["ndcg_at_10"] < 1.0


def test_stratified_sample_is_deterministic_and_hop_balanced():
    rows = [
        {"question_id": f"q{index}", "question": f"question {index}",
         "split": "train", "answerable": True, "supporting_indices": [0],
         "decomposition": [{}] * hops}
        for index, hops in enumerate(([2] * 10 + [3] * 5 + [4] * 5))
    ]
    first = stratified_sample(rows, 8, seed=404)
    second = stratified_sample(rows, 8, seed=404)
    assert [row["question_id"] for row in first] == [row["question_id"] for row in second]
    assert len(first) == 8
    hops = [len(row["decomposition"]) for row in first]
    assert hops.count(2) == 4 and hops.count(3) == 2 and hops.count(4) == 2

# Check the bounded search and grounding rules without loading model weights.

from evaluation import accuracy_benchmark
from evaluation.accuracy_analysis import paired_statistics
from evaluation.accuracy_methods import fuse_rankings, grounded


def test_grounding_rejects_a_number_inside_another_number():
    assert grounded("1960", "The university was founded in 1960.")
    assert not grounded("1960", "The university was founded in 19601.")


def test_fusion_keeps_one_record_per_scoped_document():
    first = {"document_id": "scope/1", "content": "First clue"}
    second = {"document_id": "scope/2", "content": "Second clue"}
    assert fuse_rankings([[first, second], [second]], 2) == [second, first]


def test_joint_search_can_reconsider_the_first_answer(monkeypatch):
    visited = []

    def search(query, state, mode, original):
        assert state["scope_id"] == "test-scope"
        visited.append(query)
        return [{"document_id": "test-scope/1", "content": query}]

    def read(query, docs, checkpoint):
        if query == "Who owned the paper?":
            options = [("First College", -0.10), ("Second College", -0.20)]
        elif query == "When did First College start?":
            options = [("1920", -1.0)]
        else:
            assert query == "When did Second College start?"
            options = [("1960", -0.05)]
        return [{"answer": answer, "confidence": score, "doc": docs[0], "rank": i}
                for i, (answer, score) in enumerate(options, 1)]

    monkeypatch.setattr(accuracy_benchmark, "search_passages", search)
    monkeypatch.setattr(accuracy_benchmark, "read_passages", read)
    row = accuracy_benchmark.solve(
        "When was the owner founded?", ["Who owned the paper?", "When did #1 start?"],
        "test-scope", {"reader": "rank", "beam": 2}
    )
    assert row["answer"] == "1960"
    assert row["hops"][0]["answer"] == "Second College"
    assert len(visited) == 3
    assert len(row["alternatives"]) == 2


def test_paired_statistics_keep_gains_and_losses_separate():
    def predictions(values):
        return [{"question_id": str(i), "scores": {"final_em": value}}
                for i, value in enumerate(values)]

    result = paired_statistics(predictions([0, 0, 1, 1]), predictions([1, 1, 0, 1]), "final_em")
    assert result["gains"] == 2
    assert result["losses"] == 1
    assert result["difference"] == 0.25

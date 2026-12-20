import json

from fastapi.testclient import TestClient

import app.main as application
from backend.retrieval.notebook_retriever import NotebookRetriever


def test_notebook_data_search_is_scoped_and_excludes_hidden_evidence(tmp_path, monkeypatch):
    dataset = "agent_escape_bench"
    common = {"collection": dataset, "source_type": "node"}
    records = [
        {**common, "document_id": f"{dataset}/room-a/public", "scope_id": "room-a", "access": "visible",
         "text": "The brass lantern sits on the desk."},
        {**common, "document_id": f"{dataset}/room-a/hidden", "scope_id": "room-a", "access": "hidden",
         "text": "The brass lantern is a hidden game object."},
        {**common, "document_id": f"{dataset}/room-b/other", "scope_id": "room-b", "access": "visible",
         "text": "A brass lantern is in a different room."},
    ]
    (tmp_path / f"{dataset}_documents.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8",
    )
    monkeypatch.setattr(application, "notebook_retriever", NotebookRetriever(data_dir=tmp_path))
    client = TestClient(application.app)

    collections = client.get("/api/notebooks/collections").json()["collections"]
    assert next(item for item in collections if item["id"] == dataset)["available"]
    scopes = client.get("/api/notebooks/scopes", params={"dataset": dataset, "q": "room-a"})
    assert scopes.status_code == 200
    assert [item["id"] for item in scopes.json()["scopes"]] == ["room-a"]

    body = {"dataset": dataset, "scope_id": "room-a", "query": "brass lantern"}
    response = client.post("/api/notebooks/search", json=body)
    assert response.status_code == 200
    result = response.json()
    assert result["ranker"] == "bm25"
    assert [doc["document_id"] for doc in result["documents"]] == [f"{dataset}/room-a/public"]
    assert client.post("/api/notebooks/search", json={**body, "scope_id": "missing"}).status_code == 404
    assert client.post("/api/notebooks/search", json={**body, "dataset": "musique"}).status_code == 503
    assert client.post("/api/notebooks/search", json={**body, "ranker": "semantic"}).status_code == 422
    assert client.post("/api/notebooks/search", json={**body, "ranker": "unknown"}).status_code == 422


def test_notebook_search_schema_accepts_multiquery_rankers():
    from app.schemas import NotebookSearchRequest

    for ranker in ("multiquery", "multiquery_rerank", "iterative_multiquery"):
        request = NotebookSearchRequest(
            dataset="musique", scope_id="q", query="where is it", ranker=ranker)
        assert request.ranker == ranker
    default = NotebookSearchRequest(dataset="musique", scope_id="q", query="where is it")
    assert default.ranker == "bm25"

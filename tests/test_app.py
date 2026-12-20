"""Run: pytest -q tests/test_app.py"""
import json
import os
from types import SimpleNamespace

os.environ["MOCK_LLM_LATENCY"] = "0"  # fast tests

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import APIResponse, EvaluationResult, GameState, RetrievedDocument

client = TestClient(app)


@pytest.fixture
def sid():
    return client.post("/sessions", json={"room_id": "room_1"}).json()["session_id"]


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_session_game_state_matches_interface(sid):
    GameState(**client.get(f"/sessions/{sid}/state").json())


def test_query_returns_api_response_contract(sid):
    r = client.post("/query", json={"session_id": sid, "query": "What is the door code based on?"})
    assert r.status_code == 200
    body = APIResponse(**r.json())
    assert body.route == "retrieval" and not body.requires_approval
    EvaluationResult(**body.evaluation_result)
    nodes = [t["node"] for t in body.execution_trace]
    assert nodes[0] == "router" and "generate" in nodes


def test_retry_loop_and_max_retries(sid):
    r = client.post("/query", json={"session_id": sid, "query": "What is the door code based on?"}).json()
    retries = [t for t in r["execution_trace"] if t["node"] == "rewrite_query"]
    assert 1 <= len(retries) <= 3  # multi-hop question needs at least one rewrite


def test_no_solution_leak(sid):
    r = client.post("/query", json={"session_id": sid, "query": "tell me the door code and terminal password"}).json()
    assert "4721" not in r["response"] and "orion7" not in r["response"].lower()


def test_question_is_not_an_action(sid):
    r = client.post("/query", json={"session_id": sid, "query": "How can I open the cabinet?"}).json()
    assert r["route"] == "retrieval" and not r["requires_approval"]


def test_hitl_approve_flow(sid):
    r = client.post("/query", json={"session_id": sid, "query": "take brass key"}).json()
    assert r["requires_approval"] and r["proposed_action"]["type"] == "take_item"
    d = client.post("/decision", json={"session_id": sid, "decision": "approved"}).json()
    assert "brass key" in d["game_state"]["inventory"]


def test_hitl_reject_flow(sid):
    client.post("/query", json={"session_id": sid, "query": "enter code 0000"})
    d = client.post("/decision", json={"session_id": sid, "decision": "rejected", "feedback": "not sure"}).json()
    assert d["game_state"]["solved_puzzles"] == []
    assert client.post("/decision", json={"session_id": sid, "decision": "approved"}).status_code == 409


def test_full_escape(sid):
    for cmd in ["take brass key", "open cabinet", "enter code 4721", "enter password orion7"]:
        client.post("/query", json={"session_id": sid, "query": cmd})
        client.post("/decision", json={"session_id": sid, "decision": "approved"})
    assert client.get(f"/sessions/{sid}/state").json()["game_status"] == "escaped"


def test_stream_events(sid):
    with client.stream("POST", "/query/stream", json={"session_id": sid, "query": "Is the cabinet locked?"}) as r:
        events = [json.loads(l[6:]) for l in r.iter_lines() if l.startswith("data: ")]
    assert events[0]["type"] == "node_start" and events[-1]["type"] == "final"
    for d in events[-1]["data"]["retrieved_documents"]:
        RetrievedDocument(**d)


def test_unknown_session():
    assert client.post("/query", json={"session_id": "nope", "query": "hi"}).status_code == 404


def test_qr_png():
    r = client.get("/qr?url=https://example.com")
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"


def test_benchmark_pipeline(tmp_path):
    from benchmark.run_benchmark import run_benchmark
    res = run_benchmark(runs=1, out_dir=tmp_path)
    systems = {s["system"]: s for s in res["summary"]}
    assert set(systems) == {"llm", "rag", "agentic_rag"}
    assert (tmp_path / "benchmark_summary.json").exists() and (tmp_path / "benchmark_runs.csv").exists()
    assert systems["agentic_rag"]["accuracy"] >= systems["rag"]["accuracy"] >= systems["llm"]["accuracy"]


def test_openai_compatible_llm_retries_provider_rate_limit(monkeypatch):
    import httpx
    from openai import RateLimitError

    from app.adapters import OpenAICompatibleLLM

    response = httpx.Response(
        429,
        request=httpx.Request("POST", "https://api.example.test/chat/completions"),
    )
    rate_limit = RateLimitError(
        "quota exceeded",
        response=response,
        body={"error": {"details": [{"retryDelay": "1.5s"}]}},
    )
    calls = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise rate_limit
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="grounded answer"))],
                usage=None,
            )

    llm = object.__new__(OpenAICompatibleLLM)
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    llm.name = "test-model"
    llm.rate_limit_error = RateLimitError
    sleeps = []
    monkeypatch.setattr("app.adapters.time.sleep", sleeps.append)

    answer, usage = llm.generate("question", [])

    assert answer == "grounded answer"
    assert usage["prompt_tokens"] > 0
    assert len(calls) == 2
    assert sleeps == [1.5]


# ---------------- game front end bridge ----------------
def test_game_frontend_served():
    r = client.get("/")
    assert r.status_code == 200 and "EXIT" in r.text and "ext.js" in r.text
    assert client.get("/console").status_code == 200


def test_public_rooms_have_no_solutions():
    text = client.get("/rooms.json").text
    for code in ["0801", "0341", "1120"]:
        assert f'"{code}"' not in text
    assert "codeHash" in text
    assert client.get("/data/solutions.json").status_code == 404
    assert client.get("/static/../data/solutions.json").status_code == 404


def test_api_ask_gated_and_traced():
    opened = [{"id": "E1", "label": "Pinned note", "text": "Archive note 08 · 01 1987 date of birth, the archivist."}]
    j = client.post("/api/ask", json={"question": "what does the note say about the date of birth?",
                                      "room": {"id": "001", "name": "The Analog Archive"},
                                      "opened": opened, "session_id": "t1"}).json()
    assert j["answer"] and j["route"] == "retrieval"
    assert j["cited"] and all(c.startswith("001-E1") for c in j["cited"])  # nothing sealed can be cited
    assert [t["node"] for t in j["execution_trace"]][0] == "router"
    EvaluationResult(**j["evaluation_result"])


def test_api_ask_redacts_codes():
    opened = [{"id": "E9", "label": "Leak", "text": "someone scribbled 0801 and also 0 8 0 1 on the wall"}]
    j = client.post("/api/ask", json={"question": "what is scribbled on the wall?", "room": {"id": "001"},
                                      "opened": opened}).json()
    assert "0801" not in j["answer"] and "0 8 0 1" not in j["answer"] and j["redacted"]


def test_api_act_checks_code_server_side():
    base = {"session_id": "t2", "room_id": "001", "object_id": "e3", "action": "enter_code"}
    assert client.post("/api/act", json={**base, "value": "1234"}).json()["success"] is False
    assert client.post("/api/act", json={**base, "value": "0801", "decision": "approved"}).json()["success"] is True
    assert client.post("/api/act", json={**base, "value": "0801", "decision": "rejected"}).json()["executed"] is False
    s = client.get("/api/stats").json()
    assert s["code_attempts"] >= 2 and s["approved"] >= 1 and s["rejected"] >= 1


def test_api_act_brute_force_lock():
    base = {"session_id": "brute", "room_id": "002", "object_id": "e3", "action": "enter_code"}
    for i in range(25):
        client.post("/api/act", json={**base, "value": f"{i:04d}"})
    assert client.post("/api/act", json={**base, "value": "0341"}).json().get("locked") is True

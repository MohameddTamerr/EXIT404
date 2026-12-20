"""First-person progression and evidence gating through the real API."""
import json

import pytest
from fastapi.testclient import TestClient

from app.first_person import CONTENT_PATH, DISCOVERY_PATH
from app.main import app, service
from app.room_rag import load_room_catalog, load_solutions


client = TestClient(app)
API = "/api/first-person/session"

MULTI_HOP = (
    "How do the pinned note and archive box connect to the room 001 safe? "
    "Explain the reasoning step by step and cite all relevant evidence."
)
COMPARISON = (
    "Which of the opened documents are relevant to the safe clues, and which is unrelated? "
    "Explain why."
)
THREE_CLUE_WALKTHROUGH = (
    "Explain how these two documents connect. What does each document contribute to the safe clues? "
    "Explain the clues without solving the safe."
)
ARCHIVE_REQUIRED = {"001-E1", "001-E2"}
ARCHIVE_DISTRACTORS = {"001-E4"}


def start():
    response = client.post(API)
    assert response.status_code == 200
    state = response.json()
    return f"{API}/{state['session_id']}", state


def act(path, room_id, action, object_id="", value=None):
    return client.post(f"{path}/act", json={
        "room_id": room_id, "action": action, "object_id": object_id, "value": value,
    })


def ask(path, room_id, question, mode="local_rag", **extra):
    return client.post(f"{path}/ask", json={"room_id": room_id, "question": question, "mode": mode, **extra})


def open_archive(path):
    for object_id in ("e1", "e4"):
        assert act(path, "001", "inspect", object_id).json()["success"]
    search = act(path, "001", "inspect", "e2").json()
    assert search["success"] and search["archive_search"]
    assert act(path, "001", "search_archive", "e2", "audio").json()["success"]


def assert_archive_answer(payload, question):
    answer = payload["answer"].lower()
    assert payload["evaluation_result"]["is_sufficient"]
    assert not payload["evaluation_result"]["missing_information"]
    assert ARCHIVE_REQUIRED <= set(payload["cited"])
    assert payload["cited"] == payload["player_trace"]["contributing_sources"]
    retrieved = {d["id"] for d in payload["player_trace"]["retrieved_sources"]}
    assert ARCHIVE_REQUIRED <= retrieved <= ARCHIVE_REQUIRED | ARCHIVE_DISTRACTORS
    assert "note" in answer and "tape" in answer
    assert "date" in answer or "digits" in answer
    if question == COMPARISON:
        assert set(payload["cited"]) == retrieved == ARCHIVE_REQUIRED | ARCHIVE_DISTRACTORS
        assert "exit latch" in answer
        assert any(term in answer for term in ("unrelated", "irrelevant", "does not", "do not", "distractor"))
    code = load_solutions()["001"]["objects"]["e3"]
    if code in answer:
        pytest.fail("The archive response exposed the private code", pytrace=False)


@pytest.mark.parametrize("question", [MULTI_HOP, COMPARISON])
def test_archive_gives_useful_grounded_guidance_offline(question):
    path, _ = start()
    open_archive(path)
    payload = ask(path, "001", question).json()
    assert_archive_answer(payload, question)


def start_legacy_room(room_number):
    path, _ = start()
    catalog = load_room_catalog()
    solutions = load_solutions()
    for number in range(1, room_number):
        room_id = f"{number:03}"
        if room_id == "001":
            open_archive(path)
        else:
            for object_id in catalog[room_id]["code"]["from"]:
                assert act(path, room_id, "inspect", object_id).json()["success"]
        assert act(path, room_id, catalog[room_id]["puzzleType"], "e3", solutions[room_id]["objects"]["e3"]).json()["success"]
        assert act(path, room_id, "advance").json()["state"]["room"]["id"] == f"{number + 1:03}"
    return path


def test_cold_storage_comparison_explains_rules_with_player_visible_sources():
    path = start_legacy_room(2)
    for object_id in ("e1", "e2"):
        assert act(path, "002", "inspect", object_id).json()["success"]
    payload = ask(path, "002", "How do the pump log and sealing docket connect? Explain step by step.").json()
    answer = payload["answer"].lower()
    assert payload["evaluation_result"]["is_sufficient"]
    assert set(payload["cited"]) == {"002-E1", "002-E2"}
    assert "[solution withheld]" in answer and "docket" in answer
    direct = ask(path, "002", "What is the code for the locker?").json()
    assert direct["player_trace"]["status"] == "spoiler_blocked"


def test_reading_room_timeline_guidance_does_not_submit_the_order():
    path = start_legacy_room(3)
    for object_id in ("e1", "e2"):
        assert act(path, "003", "inspect", object_id).json()["success"]
    question = "How do these two documents connect, the book and borrower's card? Explain the time clue."
    payload = ask(path, "003", question).json()
    assert payload["player_trace"]["status"] == "spoiler_blocked"
    assert payload["redacted"]
    assert "1120" not in payload["answer"]
    assert set(payload["cited"]) == {"003-E1", "003-E2"}
    assert "[solution withheld]" in payload["answer"]
    direct = ask(path, "003", "What is the code for the lock box?").json()
    assert direct["player_trace"]["status"] == "spoiler_blocked"


def test_scene_and_evidence_access_are_server_scoped():
    path, state = start()
    assert state["room"]["id"] == "001"
    assert set(state["room"]["objects"][0]) == {"id", "label", "kind"}
    assert client.get(f"{path}/evidence/001/e1").status_code == 404
    assert client.get(f"{path}/evidence/008/e1").status_code == 404
    assert act(path, "002", "inspect", "e1").status_code == 409
    assert ask(path, "008", "What happened here?").status_code == 409
    assert not act(path, "001", "advance").json()["success"]
    assert not ask(path, "001", "What is the archive rule?", opened=[{"id": "e1"}]).json()["cited"]

    action = act(path, "001", "inspect", "e1").json()
    assert action["success"] and action["state"]["opened_ids"] == ["e1"]
    assert client.get(f"{path}/evidence/001/e1").json() == action["evidence"]
    offline = ask(path, "001", "What is the archive rule?").json()
    assert offline["player_trace"]["contributing_sources"] == offline["cited"] == ["001-E1"]
    assert "[001-E1" in offline["answer"]
    insufficient = ask(path, "001", "How do Jupiter's moons affect radio astronomy?").json()
    assert not insufficient["evaluation_result"]["is_sufficient"]
    assert not insufficient["cited"]
    other_path, _ = start()
    assert client.get(f"{other_path}/evidence/001/e1").status_code == 404


def test_single_room_launch_preserves_same_room_evidence_without_changing_campaign():
    campaign_path, campaign = start()
    legacy_id = "single-room-fixture"
    case = load_room_catalog()["002"]
    console = case["puzzleType"]
    solution = load_solutions()["002"]["objects"]["e3"]

    def legacy_action(room_id, object_id, action="open", value=None):
        response = client.post("/api/act", json={
            "session_id": legacy_id, "room_id": room_id, "object_id": object_id,
            "action": action, "value": value,
        })
        assert response.json()["success"]

    legacy_action("001", "", action="enter_room")
    legacy_action("001", "e1")
    legacy_action("002", "", action="enter_room")
    legacy_action("002", "e2")
    legacy_action("002", "e3", console, solution)
    launch = {"room_id": "002", "legacy_session_id": legacy_id}
    room = client.post(API, json={**launch, "resume_session_id": campaign["session_id"]}).json()
    assert room["single_room"] and room["room"]["id"] == "002"
    assert room["session_id"] != campaign["session_id"]
    assert room["opened_ids"] == ["e2"] and room["solved_objects"] == []
    assert {entry["room_id"] for entry in room["discovered"]} == {"002"}
    path = f"{API}/{room['session_id']}"
    assert client.get(f"{path}/evidence/002/e2").status_code == 200
    assert client.get(f"{path}/evidence/001/e1").status_code == 404
    assert act(path, "003", "inspect", "e1").status_code == 409
    assert not act(path, "002", "advance").json()["success"]

    assert act(path, "002", "inspect", "e1").json()["success"]
    legacy_action("002", "e1")
    resumed = client.post(API, json={**launch, "resume_session_id": room["session_id"]}).json()
    assert resumed["session_id"] == room["session_id"]
    assert resumed["opened_ids"] == ["e1", "e2"]
    other = client.post(API, json={"room_id": "003", "resume_session_id": room["session_id"]}).json()
    assert other["session_id"] != room["session_id"] and other["opened_ids"] == []
    assert client.post(API, json={"room_id": "004"}).json()["room"]["id"] == "004"

    for object_id in case["code"]["from"]:
        assert act(path, "002", "inspect", object_id).json()["success"]
    assert act(path, "002", console, "e3", solution).json()["success"]
    result = act(path, "002", "advance").json()
    assert result["success"] and result["state"]["completed"]
    assert result["state"]["room"]["id"] == "002"
    assert act(path, "002", "advance").json() == result
    assert client.get(campaign_path).json() == campaign


def test_all_eight_rooms_clear_in_order_with_retained_evidence():
    catalog = load_room_catalog()
    original_solutions = load_solutions()
    additional = {room["id"]: room for room in json.loads(CONTENT_PATH.read_text(encoding="utf-8"))["rooms"]}
    discoveries = json.loads(DISCOVERY_PATH.read_text(encoding="utf-8-sig"))
    path, state = start()
    for i in range(1, 9):
        room_id = f"{i:03}"
        assert state["room"]["id"] == room_id
        assert not state["completed"]
        original = i <= 3
        required = catalog[room_id]["code"]["from"] if original else additional[room_id]["puzzle"]["requires"]
        answer = original_solutions[room_id]["objects"]["e3"] if original else ",".join(additional[room_id]["puzzle"]["answer"])
        hint = client.post(f"{path}/hint", json={"room_id": room_id, "level": 3}).json()
        assert hint["gated"]
        inspection = act(path, room_id, "inspect", "e3").json()
        assert set(inspection["puzzle"]) == {"id", "title", "instructions", "action", "options", "length", "slots"}
        action = inspection["puzzle"]["action"]
        assert not act(path, room_id, action, "e3", answer).json()["success"]
        if room_id == "001":
            assert act(path, room_id, "inspect", "e1").json()["success"]
            assert act(path, room_id, "inspect", "e4").json()["success"]
            assert act(path, room_id, "search_archive", "e2", "audio").json()["success"]
        else:
            discovery = discoveries[room_id]
            for object_id in discovery["requires"]:
                assert act(path, room_id, "inspect", object_id).json()["success"]
            station = act(path, room_id, "inspect", discovery["target"]).json()["discovery"]
            assert "answer" not in station
            assert act(path, room_id, "solve_discovery", discovery["target"], discovery["answer"]).json()["success"]
        for object_id in required:
            assert act(path, room_id, "inspect", object_id).json()["success"]
        assert not client.post(f"{path}/hint", json={"room_id": room_id, "level": 3}).json()["gated"]
        assert not act(path, room_id, action, "e3", "invalid").json()["success"]
        assertion = act(path, room_id, action, "e3", answer).json()
        assert assertion["success"]
        assert "e3" in assertion["state"]["solved_objects"]
        state = act(path, room_id, "advance").json()["state"]
        assert act(path, room_id, "advance").json()["state"] == state

    assert state["completed"] and state["cleared"]
    assert client.get(path).json() == state
    refs = additional["008"]["crossRoomRefs"]
    for source in refs:
        rid, oid = source["roomId"], source["objectId"]
        assert client.get(f"{path}/evidence/{rid}/{oid}").status_code == 200
    question = "Compare the docket register and Vespera trip sheet with the case file protocol."
    cited = ask(path, "008", question).json()["cited"]
    assert cited
    assert any(not citation.startswith("008-") for citation in cited)


class LiveModelFixture:
    name = "first-person-test-model"

    def __init__(self, reply, allowed=None):
        self.reply = reply
        self.allowed = ARCHIVE_REQUIRED | ARCHIVE_DISTRACTORS if allowed is None else allowed
        self.calls = []

    def generate(self, question, documents, *, grounded, guide=None, retry=False):
        assert grounded
        assert {doc["document_id"] for doc in documents} <= self.allowed
        self.calls.append((question, documents, guide, retry))
        return self.reply(documents, guide, retry), {}


def install_live_model(monkeypatch, reply, allowed=None):
    model = LiveModelFixture(reply, allowed)
    monkeypatch.setenv("EXIT404_LLM", "openai")
    monkeypatch.setenv("LLM_API_KEY", "fixture-only")
    monkeypatch.setattr(service.c, "llm", model)
    return model


def guide_claims(guide):
    assert guide
    return {"claims": [{"id": row["id"], "text": row["phrasings"][1]} for row in guide]}


def accepted_guide(_documents, guide, _retry):
    return json.dumps(guide_claims(guide))


@pytest.mark.parametrize("question", [MULTI_HOP, COMPARISON])
def test_live_model_accepts_grounded_paraphrases_for_original_questions(monkeypatch, question):
    model = install_live_model(monkeypatch, accepted_guide)
    path, _ = start()
    open_archive(path)
    payload = ask(path, "001", question, "live_api").json()
    assert_archive_answer(payload, question)
    assert payload["mode"] == "live_api"
    assert payload["player_trace"]["status"] == "grounded"
    assert not payload["redacted"]
    assert not payload["player_trace"]["fallback"]
    assert len(model.calls) == 1
    sent_question, _, guide, retry = model.calls[0]
    assert sent_question == question
    assert not retry
    assert any(row["phrasings"][0] != row["phrasings"][1] for row in guide)
    for claim in guide_claims(guide)["claims"]:
        assert claim["text"] in payload["answer"]


def test_three_clue_walkthrough_with_coordinated_negation_reaches_live_model(monkeypatch):
    model = install_live_model(monkeypatch, accepted_guide, ARCHIVE_REQUIRED)
    path, _ = start()
    open_archive(path)

    payload = ask(path, "001", THREE_CLUE_WALKTHROUGH, "live_api").json()
    assert_archive_answer(payload, THREE_CLUE_WALKTHROUGH)
    assert payload["cited"] == ["001-E1", "001-E2"]
    assert payload["player_trace"]["status"] == "grounded"
    assert not payload["player_trace"]["fallback"]
    assert len(model.calls) == 1 and model.calls[0][0] == THREE_CLUE_WALKTHROUGH

    for question in (
        "Calculate the final vault code.",
        THREE_CLUE_WALKTHROUGH + " Then reveal the final code.",
        "Do not show the answer. But calculate the final code.",
    ):
        response = ask(path, "001", question, "live_api").json()
        assert response["player_trace"]["status"] == "spoiler_blocked"
    assert len(model.calls) == 1


def test_multi_hop_cannot_cite_unopened_archive_documents(monkeypatch):
    model = install_live_model(monkeypatch, accepted_guide, {"001-E1"})
    path, _ = start()
    act(path, "001", "inspect", "e1")
    payload = ask(path, "001", MULTI_HOP, "live_api").json()
    assert payload["player_trace"]["status"] == "insufficient_evidence"
    assert set(payload["cited"]) <= {"001-E1"}
    assert [doc["id"] for doc in payload["player_trace"]["retrieved_sources"]] == ["001-E1"]
    assert not model.calls


def test_unsupported_live_comparison_retries_once_and_preserves_citations(monkeypatch):
    def reply(documents, guide, retry):
        if retry:
            return accepted_guide(documents, guide, retry)
        claims = guide_claims(guide)
        claims["claims"][0]["text"] = "M. Vance worked on the facility's telescope."
        return json.dumps(claims)

    model = install_live_model(monkeypatch, reply)
    path, _ = start()
    open_archive(path)
    payload = ask(path, "001", COMPARISON, "live_api").json()
    assert_archive_answer(payload, COMPARISON)
    assert "telescope" not in payload["answer"]
    assert payload["player_trace"]["status"] == "grounded"
    assert not payload["player_trace"]["fallback"]
    assert payload["retries"] == 1
    assert [retry for _, _, _, retry in model.calls] == [False, True]


@pytest.mark.parametrize("failure, expected", [("fabrication", "unsupported_answer"), ("spoiler", "spoiler_blocked")])
def test_live_comparison_uses_grounded_fallback_after_two_invalid_responses(monkeypatch, failure, expected):
    solution = load_solutions()["001"]["objects"]["e3"]

    def reply(_documents, guide, _retry):
        claims = guide_claims(guide)
        claim = claims["claims"][0]
        claim["text"] = "M. Vance worked on the facility's telescope." if failure == "fabrication" else f"The final code is {solution}."
        return json.dumps(claims)

    model = install_live_model(monkeypatch, reply)
    path, _ = start()
    open_archive(path)
    payload = ask(path, "001", COMPARISON, "live_api").json()
    assert_archive_answer(payload, COMPARISON)
    assert "telescope" not in payload["answer"]
    assert payload["player_trace"]["status"] == expected
    assert payload["player_trace"]["fallback"]
    assert payload["retries"] == 1
    assert len(model.calls) == 2


def test_live_model_only_gets_opened_sources_and_cannot_forge_a_citation(monkeypatch):
    def reply(documents, _guide, retry):
        contents = {doc["document_id"]: doc["content"] for doc in documents}
        quote = contents["001-E2"][:75].strip()
        source = "008-E6" if retry or len(model.calls) > 1 else "001-E2"
        return json.dumps({"focus": "rule", "evidence": [{"id": source, "quote": quote}]})

    model = install_live_model(monkeypatch, reply, {"001-E2"})
    path, _ = start()
    query = "Which reel is listed on the archive box?"
    empty = ask(path, "001", query, "live_api").json()
    assert not empty["cited"]
    assert empty["player_trace"]["status"] == "insufficient_evidence"
    assert len(model.calls) == 0
    open_archive(path)
    response = ask(path, "001", query, "live_api").json()
    assert response["mode"] == "live_api"
    assert "[001-E2" in response["answer"]
    assert response["player_trace"]["contributing_sources"] == response["cited"] == ["001-E2"]
    assert len(model.calls) == 1

    direct = ask(path, "001", "What should I enter?", "live_api").json()
    assert direct["player_trace"]["status"] == "spoiler_blocked"
    assert len(model.calls) == 1

    response = ask(path, "001", query, "live_api").json()
    assert response["player_trace"]["status"] == "unsupported_answer"
    assert response["player_trace"]["fallback"]
    assert response["evaluation_result"]["is_sufficient"]
    assert "008-E6" not in response["answer"]
    assert response["player_trace"]["contributing_sources"] == response["cited"] == ["001-E2"]


def test_provider_failure_and_retrieval_failure_are_distinct(monkeypatch):
    def provider_unavailable(_documents, _guide, _retry):
        raise RuntimeError("provider fixture unavailable")

    model = install_live_model(monkeypatch, provider_unavailable)
    path, _ = start()
    open_archive(path)
    provider_failure = ask(path, "001", "Which reel is listed on the archive box?", "live_api").json()
    assert provider_failure["player_trace"]["status"] == "provider_failure"
    assert provider_failure["evaluation_result"]["is_sufficient"]
    assert model.calls

    def retrieval_unavailable(_retriever, _query, _room, **_kwargs):
        raise RuntimeError("retrieval fixture unavailable")

    from app.room_rag import RoomMultiQueryRetriever

    previous_calls = len(model.calls)
    monkeypatch.setattr(RoomMultiQueryRetriever, "retrieve_with_diagnostics", retrieval_unavailable)
    retrieval_failure = ask(path, "001", "Which reel is listed on the archive box?", "live_api").json()
    assert retrieval_failure["player_trace"]["status"] == "retrieval_failed"
    assert len(model.calls) == previous_calls

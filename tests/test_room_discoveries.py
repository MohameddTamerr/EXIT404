"""Verify each new station's evidence gate and independent completion."""

import json

import pytest
from fastapi.testclient import TestClient

from app.first_person import CONTENT_PATH, DISCOVERY_PATH
from app.main import app
from app.room_rag import load_solutions


DISCOVERIES = json.loads(DISCOVERY_PATH.read_text(encoding="utf-8-sig"))


@pytest.mark.parametrize("room_id", sorted(DISCOVERIES))
def test_single_room_discovery_and_exit(room_id):
    client = TestClient(app)
    discovery = DISCOVERIES[room_id]
    target = discovery["target"]
    session = client.post("/api/first-person/session", json={"room_id": room_id}).json()
    path = f'/api/first-person/session/{session["session_id"]}'

    def act(action, object_id, value=None):
        response = client.post(f"{path}/act", json={
            "room_id": room_id, "action": action, "object_id": object_id, "value": value,
        })
        assert response.status_code == 200
        return response.json()

    assert not act("solve_discovery", target, discovery["answer"])["success"]
    assert target in session["room"]["unmarked_objects"]
    assert not act("inspect", target)["success"]
    for object_id in discovery["requires"]:
        opening = act("inspect", object_id)
        assert opening["success"]
        if room_id == "008" and object_id == "e1":
            assert "Room 004 copy" in opening["evidence"]["text"]
            assert "Room 007 copy" in opening["evidence"]["text"]
    station = act("inspect", target)["discovery"]
    assert station["mode"] == discovery["mode"]
    assert "answer" not in station and "earlier" not in station
    assert not act("solve_discovery", target, "invalid")["success"]
    assert client.get(f"{path}/evidence/{room_id}/{target}").status_code == 404
    opened = act("solve_discovery", target, discovery["answer"])
    assert opened["success"] and opened["evidence"]["id"] == target
    assert act("inspect", target)["evidence"] == opened["evidence"]
    for obj in session["room"]["objects"]:
        if obj["kind"] != "safe":
            assert act("inspect", obj["id"])["success"]
    puzzle = act("inspect", "e3")["puzzle"]
    if room_id in {"002", "003"}:
        answer = load_solutions()[room_id]["objects"]["e3"]
    else:
        rooms = json.loads(CONTENT_PATH.read_text(encoding="utf-8"))["rooms"]
        answer = ",".join(next(room for room in rooms if room["id"] == room_id)["puzzle"]["answer"])
    assert act(puzzle["action"], "e3", answer)["success"]
    assert act("advance", "")["state"]["completed"]

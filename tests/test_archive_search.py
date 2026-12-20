"""Check the first-person archive's evidence gate through the live API surface."""

from fastapi.testclient import TestClient

from app.main import app


def test_archive_requires_two_clues_and_matching_file():
    client = TestClient(app)
    state = client.post("/api/first-person/session", json={"room_id": "001"}).json()
    path = f'/api/first-person/session/{state["session_id"]}'

    def act(action, object_id, value=None):
        response = client.post(f"{path}/act", json={
            "room_id": "001", "action": action, "object_id": object_id, "value": value,
        })
        assert response.status_code == 200
        return response.json()

    assert state["room"]["unmarked_objects"] == ["e2"]
    assert not act("inspect", "e2")["success"]
    assert not act("search_archive", "e2", "audio")["success"]
    assert "Filing instructions" in act("inspect", "e1")["evidence"]["text"]
    assert not act("inspect", "e2")["success"]
    assert "two round punches" in act("inspect", "e4")["evidence"]["text"]
    choices = act("inspect", "e2")
    assert len(choices["archive_search"]) == 3
    assert "evidence" not in choices
    assert "unmarked_objects" not in choices["state"]["room"]
    assert client.get(f"{path}/evidence/001/e2").status_code == 404
    assert not act("search_archive", "e2", "equipment")["success"]
    assert client.get(f"{path}/evidence/001/e2").status_code == 404
    found = act("search_archive", "e2", "audio")
    assert found["evidence"]["id"] == "e2"
    assert found["state"]["opened_ids"].count("e2") == 1
    assert act("inspect", "e2")["evidence"] == found["evidence"]

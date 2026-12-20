"""Server-owned sessions and evidence access for the first-person game."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from .adapters import Components
from .room_rag import build_staged_hint, extract_object_text
from .rooms_service import MAX_WRONG_CODES, RoomsService


CONTENT_PATH = Path(__file__).parent / "data" / "first_person_rooms.json"
PuzzleAction = Literal["enter_code", "select_record", "submit_order"]


class FirstPersonLaunch(BaseModel):
    room_id: str | None = None
    legacy_session_id: str | None = Field(default=None, min_length=1, max_length=64)
    resume_session_id: str | None = Field(default=None, min_length=1, max_length=64)


class FirstPersonAction(BaseModel):
    room_id: str = Field(min_length=3, max_length=3)
    action: Literal["inspect", "enter_code", "select_record", "submit_order", "advance"]
    object_id: str = Field(default="", max_length=40)
    value: str | None = Field(default=None, max_length=256)


class FirstPersonQuestion(BaseModel):
    room_id: str = Field(min_length=3, max_length=3)
    question: str = Field(min_length=1, max_length=400)
    mode: Literal["auto", "local_rag", "live_api"] = "auto"


class FirstPersonHint(BaseModel):
    room_id: str = Field(min_length=3, max_length=3)
    level: int = Field(ge=1, le=3)


class FirstPersonService(RoomsService):
    def __init__(self, components: Components):
        super().__init__(components)
        self._expeditions: dict[str, str] = {}
        self._single_room_sessions: set[str] = set()
        self._puzzles: dict[str, dict] = {}
        self._additional_rooms = self._load_additional_rooms()
        for room_id, room in self.catalog.items():
            if room_id in self._additional_rooms:
                self._configure_new_room(room, self._additional_rooms[room_id])
            elif room.get("playable"):
                self._configure_existing_room(room)
        self._room_order = sorted(self._puzzles)
        self._next_room = dict(zip(self._room_order, self._room_order[1:]))

    @staticmethod
    def _load_additional_rooms() -> dict[str, dict]:
        if not CONTENT_PATH.is_file():
            return {}
        data = json.loads(CONTENT_PATH.read_text(encoding="utf-8"))
        return {room["id"]: room for room in data["rooms"]}

    def _configure_existing_room(self, room: dict) -> None:
        console = next(obj for obj in room["objects"] if obj["id"] == "e3")
        # The first three original rooms use four-digit safes. Their room
        # definitions predate the `puzzleType` field, so infer their action
        # from the console itself instead of failing FastAPI startup.
        action = "enter_code" if console.get("kind") == "safe" else room.get("puzzleType", "enter_code")
        options = console.get("candidates") or console.get("orderItems") or []
        self._puzzles[room["id"]] = {
            "id": "e3",
            "title": console.get("title") or console["label"],
            "instructions": console["lead"],
            "action": action,
            "options": options,
            "length": 4 if action == "enter_code" else len(options) if action == "submit_order" else 1,
            "requires": room["code"]["from"],
            "answer": self.solutions[room["id"]]["objects"]["e3"],
        }

    def _configure_new_room(self, room: dict, content: dict) -> None:
        puzzle = content["puzzle"]
        console = next(obj for obj in content["objects"] if obj["id"] == puzzle["id"])
        action: PuzzleAction = "select_record" if puzzle["type"] == "select" else "submit_order"
        options = puzzle.get("orderItems") or puzzle.get("candidates") or []
        self._puzzles[room["id"]] = {
            "id": puzzle["id"],
            "title": console.get("title") or console["label"],
            "instructions": puzzle["prompt"],
            "action": action,
            "options": options,
            "slots": puzzle.get("matchItems", []),
            "length": len(puzzle["answer"]),
            "requires": puzzle["requires"],
            "answer": ",".join(puzzle["answer"]),
        }
        room.update(playable=True, objects=content["objects"], puzzleType=action,
                    code={"from": puzzle["requires"]})

    def _active_room(self, session_id: str) -> str:
        room_id = self._expeditions.get(session_id)
        if room_id is None:
            raise HTTPException(404, "Expedition session expired or missing.")
        return room_id

    def _require_active(self, session_id: str, room_id: str) -> None:
        if room_id != self._active_room(session_id):
            raise HTTPException(409, "This room is outside your current expedition.")

    @staticmethod
    def _label(obj: dict) -> str:
        return obj.get("label") or obj.get("short") or obj["id"].upper()

    @staticmethod
    def _listed_choices(choices: list[dict]) -> list[dict]:
        return [{"id": option["id"], "label": option["label"]} for option in choices]

    def _evidence_object(self, session_id: str, room_id: str, object_id: str) -> dict:
        obj = next((obj for obj in self.catalog.get(room_id, {}).get("objects", [])
                    if obj["id"] == object_id), None)
        opened = self._sessions.get((session_id, room_id), {}).get("opened_ids", set())
        if not obj or obj.get("sealed") or object_id not in opened:
            raise HTTPException(404, "This evidence has not been discovered.")
        return {
            "id": object_id,
            "room_id": room_id,
            "title": obj.get("title") or self._label(obj),
            "label": self._label(obj),
            "text": extract_object_text(obj, paragraphs=True),
        }

    def _snapshot(self, session_id: str) -> dict:
        room_id = self._active_room(session_id)
        room = self.catalog[room_id]
        state = self._sessions[(session_id, room_id)]
        public_room = {key: room.get(key, "") for key in ("id", "name", "year", "theme", "desc")}
        public_room["objects"] = [
            {"id": obj["id"], "kind": obj["kind"], "label": self._label(obj)}
            for obj in room["objects"] if not obj.get("sealed")
        ]
        discovered = []
        single_room = session_id in self._single_room_sessions
        visited_rooms = [room_id] if single_room else self._room_order
        for visited_room_id in visited_rooms:
            visited_state = self._sessions.get((session_id, visited_room_id))
            if visited_state is None:
                break
            for obj in self.catalog[visited_room_id]["objects"]:
                if obj["id"] in visited_state["opened_ids"]:
                    discovered.append({"room_id": visited_room_id, "id": obj["id"], "label": self._label(obj)})
        snapshot = {
            "session_id": session_id,
            "room": public_room,
            "opened_ids": sorted(state["opened_ids"]),
            "solved_objects": sorted(state["solved_objects"]),
            "hint_level": state["hint_level"],
            "cleared": state["cleared"],
            "completed": state["cleared"] and (single_room or room_id == self._room_order[-1]),
            "discovered": discovered,
        }
        if single_room:
            snapshot["single_room"] = True
        return snapshot

    def start(self, launch: FirstPersonLaunch, legacy: RoomsService) -> dict:
        single_room = launch.room_id is not None
        room_id = launch.room_id or self._room_order[0]
        if room_id not in self._puzzles:
            raise HTTPException(404, "This room is not available in first-person mode.")
        verified_evidence = set()
        if single_room and launch.legacy_session_id:
            legacy_state = legacy.get_room_state(launch.legacy_session_id, room_id)
            verified_evidence = set(legacy_state["opened_ids"])
            verified_evidence.intersection_update(
                obj["id"] for obj in self.catalog[room_id]["objects"]
                if not obj.get("sealed") and obj["id"] != self._puzzles[room_id]["id"]
            )
        with self._lock:
            resume_id = launch.resume_session_id
            if (single_room and resume_id and resume_id in self._single_room_sessions
                    and self._expeditions.get(resume_id) == room_id):
                session_id = resume_id
            else:
                session_id = uuid4().hex
                self._expeditions[session_id] = room_id
                if single_room:
                    self._single_room_sessions.add(session_id)
            self._ensure_session(session_id, room_id)["opened_ids"].update(verified_evidence)
            return self._snapshot(session_id)

    def snapshot(self, session_id: str) -> dict:
        with self._lock:
            return self._snapshot(session_id)

    def evidence(self, session_id: str, room_id: str, object_id: str) -> dict:
        with self._lock:
            self._active_room(session_id)
            return self._evidence_object(session_id, room_id, object_id)

    def perform(self, session_id: str, request: FirstPersonAction) -> dict:
        room_id = request.room_id
        object_id = request.object_id
        with self._lock:
            past_state = self._sessions.get((session_id, room_id))
            if request.action == "advance" and past_state and past_state["cleared"]:
                return {"success": True, "state": self._snapshot(session_id)}
            self._require_active(session_id, room_id)
            state = self._sessions[(session_id, room_id)]
            puzzle = self._puzzles[room_id]
            result = {"success": False}
            if request.action == "advance":
                if puzzle["id"] not in state["solved_objects"]:
                    result["message"] = "Solve the room console to unlock the exit."
                else:
                    state["cleared"] = True
                    next_room = None if session_id in self._single_room_sessions else self._next_room.get(room_id)
                    if next_room:
                        self._expeditions[session_id] = next_room
                        self._ensure_session(session_id, next_room)
                    result["success"] = True
            elif request.action == "inspect":
                obj = next((obj for obj in self.catalog[room_id]["objects"] if obj["id"] == object_id), None)
                if not obj or obj.get("sealed"):
                    raise HTTPException(404, "This object is unavailable.")
                if object_id == puzzle["id"]:
                    result["puzzle"] = {
                        key: puzzle[key] for key in ("id", "title", "instructions", "action", "length")
                    }
                    result["puzzle"]["options"] = self._listed_choices(puzzle["options"])
                    result["puzzle"]["slots"] = self._listed_choices(puzzle.get("slots", []))
                else:
                    state["opened_ids"].add(object_id)
                    result["evidence"] = self._evidence_object(session_id, room_id, object_id)
                result["success"] = True
            else:
                result = self._submit(session_id, request, puzzle, state)
            return {**result, "state": self._snapshot(session_id)}

    def _submit(self, session_id: str, request: FirstPersonAction, puzzle: dict, state: dict) -> dict:
        object_id = request.object_id
        if object_id != puzzle["id"] or request.action != puzzle["action"]:
            raise HTTPException(422, "Use the current console's submission action.")
        if object_id in state["solved_objects"]:
            return {"success": True, "message": "The exit is unlocked."}
        if not set(puzzle["requires"]) <= state["opened_ids"]:
            return {"success": False, "message": "Inspect the remaining evidence before submitting."}
        key = (session_id, request.room_id)
        if self.wrong[key] >= MAX_WRONG_CODES:
            return {"success": False, "message": "The console has locked after too many attempts."}
        submitted = self._normalize_answer(request.value)
        expected = self._normalize_answer(puzzle["answer"])
        if not submitted:
            return {"success": False, "message": "Enter your deduction to submit it."}
        if submitted != expected:
            self.wrong[key] += 1
            return {"success": False, "message": "The console rejected that deduction. Review your evidence."}
        state["solved_objects"].add(object_id)
        return {"success": True, "message": "The exit is unlocked."}

    @staticmethod
    def _normalize_answer(value: str | None) -> str:
        return ",".join(part.strip().casefold() for part in (value or "").split(","))

    def expedition_hint(self, session_id: str, request: FirstPersonHint) -> dict:
        room_id = request.room_id
        with self._lock:
            self._require_active(session_id, room_id)
            state = self._sessions[(session_id, room_id)]
            state["hint_level"] = max(state["hint_level"], request.level)
            if room_id in self._additional_rooms:
                hint = next(hint for hint in self._additional_rooms[room_id]["hints"] if hint["level"] == request.level)
                gated = not set(hint.get("requires", [])) <= state["opened_ids"]
                text = "Inspect more evidence to unlock this hint." if gated else hint["text"]
                result = {"level": request.level, "gated": gated, "hint": text}
            else:
                result = build_staged_hint(self.catalog[room_id], state["opened_ids"], request.level)
            result["hint"], _ = self._redact(result["hint"], room_id)
            return result

    def expedition_ask(self, session_id: str, request: FirstPersonQuestion) -> dict:
        with self._lock:
            self._require_active(session_id, request.room_id)
        return self.ask(request.question, {"id": request.room_id}, [], session_id, request.mode, strict=True)

    def _authorized_docs(self, session_id: str, room_id: str, client_opened: list[dict]) -> tuple[list[dict], set[str]]:
        if (session_id, room_id) not in self._sessions:
            return [], set()
        docs, allowed = super()._authorized_docs(session_id, room_id, [])
        for ref in self._additional_rooms.get(room_id, {}).get("crossRoomRefs", []):
            earlier_room = ref["roomId"]
            if (session_id, earlier_room) not in self._sessions or earlier_room >= room_id:
                continue
            past_docs, _ = super()._authorized_docs(session_id, earlier_room, [])
            docs.extend(doc for doc in past_docs if doc["metadata"]["object_id"] == ref["objectId"])
        return docs, allowed

    def _redact(self, text: str, room_id: str) -> tuple[str, bool]:
        for puzzle in self._puzzles.values():
            answer = self._normalize_answer(puzzle["answer"])
            parts = answer.split(",")
            if len(parts) > 1:
                pattern = r"\b" + r"(?:[\W_]+(?:then[\W_]+)?)".join(map(re.escape, parts)) + r"\b"
            elif answer.isdigit():
                pattern = r"(?<!\d)" + r"[\s.·-]*".join(answer) + r"(?!\d)"
            else:
                continue
            text, _ = re.subn(pattern, "[solution withheld]", text, flags=re.IGNORECASE)
        return text, "[solution withheld]" in text


def first_person_router(components: Components, legacy: RoomsService) -> APIRouter:
    game = FirstPersonService(components)
    router = APIRouter(prefix="/api/first-person/session", tags=["First person"])

    @router.post("")
    def start(body: FirstPersonLaunch | None = None):
        return game.start(body or FirstPersonLaunch(), legacy)

    @router.get("/{session_id}")
    def snapshot(session_id: str):
        return game.snapshot(session_id)

    @router.post("/{session_id}/act")
    def act(session_id: str, body: FirstPersonAction):
        return game.perform(session_id, body)

    @router.get("/{session_id}/evidence/{room_id}/{object_id}")
    def evidence(session_id: str, room_id: str, object_id: str):
        return game.evidence(session_id, room_id, object_id)

    @router.post("/{session_id}/hint")
    def hint(session_id: str, body: FirstPersonHint):
        return game.expedition_hint(session_id, body)

    @router.post("/{session_id}/ask")
    async def ask(session_id: str, body: FirstPersonQuestion):
        return await run_in_threadpool(game.expedition_ask, session_id, body)

    return router

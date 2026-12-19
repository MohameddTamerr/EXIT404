"""Bridge between the EXIT404 game front end (app/static) and the agent pipeline.

The front end sends only the clues the player has OPENED. They become the
retrieval corpus for that one request, so the agent physically cannot cite a
sealed clue (the "evidence gate"). Codes live in app/data/solutions.json, which
is never served; the browser asks /api/act to check a code instead.
"""
from __future__ import annotations

import json
import re
import statistics
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from .adapters import Components
from .mock_components import MockAgent, MockRetriever
from .schemas import EvaluationResult, RetrievedDocument
from .service import new_agent_state

SOLUTIONS_PATH = Path(__file__).parent / "data" / "solutions.json"
MAX_WRONG_CODES = 25  # per session and room: stops brute-forcing 0000-9999 through the API


class OpenedCluesRetriever:
    """Retriever over the opened clues only. Lexical ranking; if nothing matches,
    the whole (small) opened set is returned with a low score, so the evaluator
    can judge sufficiency instead of the agent seeing nothing."""

    def __init__(self, docs: list[dict]):
        self.docs = docs
        self._lexical = MockRetriever(corpus=docs)

    def retrieve(self, query: str, room_id: str, top_k: int = 3) -> list[dict]:
        hits = self._lexical.retrieve(query, room_id, top_k)
        if hits:
            return hits
        return [{**d, "relevance_score": 0.1} for d in self.docs[:top_k]]


class RoomsService:
    def __init__(self, components: Components):
        self.c = components
        self.solutions: dict[str, Any] = json.loads(SOLUTIONS_PATH.read_text()) if SOLUTIONS_PATH.exists() else {}
        self._lock = threading.Lock()
        self.latencies: list[float] = []
        self.tokens_total = 0
        self.decisions = defaultdict(int)          # approved / rejected (agent-proposed actions only)
        self.code_attempts = 0
        self.code_success = 0
        self.wrong: dict[tuple[str, str], int] = defaultdict(int)

    # ------------------------------------------------------------------ ask
    def _codes(self, room_id: str) -> list[str]:
        sol = self.solutions.get(room_id, {})
        return [c for c in list(sol.get("objects", {}).values()) + [sol.get("room_code")] if c]

    def _redact(self, text: str, room_id: str) -> tuple[str, bool]:
        """Last line of defence: never let a solution code out, whatever the LLM says."""
        redacted = False
        for code in set(self._codes(room_id)):
            # also catch "0 8 0 1", "08-01", "08·01"
            pattern = r"(?<!\d)" + r"[\s·\-.]?".join(map(re.escape, code)) + r"(?!\d)"
            text, n = re.subn(pattern, "[code withheld — derive it from the clues]", text)
            redacted = redacted or n > 0
        return text, redacted

    def _agent(self, retriever):
        from .adapters import _load, _instantiate  # same plug-in rules as the rest of the app

        agent_cls = _load("EXIT404_AGENT")
        args = (retriever, self.c.evaluator, self.c.llm, self.c.game_engine)
        return _instantiate(agent_cls, *args) if agent_cls is not None else MockAgent(*args)

    def _game_state(self, session_id: str, room_id: str) -> dict:
        gid = f"{session_id}:{room_id}"
        try:
            return self.c.game_engine.get_state(gid)
        except Exception:
            return self.c.game_engine.new_session(gid, room_id)

    def ask(self, question: str, room: dict, opened: list[dict], session_id: str = "anon") -> dict:
        room_id = str(room.get("id") or "")
        docs = []
        for o in opened[:24]:
            d = RetrievedDocument(
                document_id=f"{room_id}-{o.get('id', '?')}", room_id=room_id, puzzle_id=f"{room_id}-main",
                content=str(o.get("text") or "")[:2000], source=str(o.get("label") or o.get("id") or "clue"),
                relevance_score=None, metadata={"object": str(o.get("label") or ""), "object_id": o.get("id")},
            ).model_dump()
            docs.append(d)

        state = new_agent_state(f"{session_id}:{room_id}", room_id, question, self._game_state(session_id, room_id))
        t0 = time.perf_counter()
        state = self._agent(OpenedCluesRetriever(docs)).run(state)
        latency = (time.perf_counter() - t0) * 1000

        ev = state.get("evaluation_result") or None
        if ev:
            EvaluationResult(**ev)  # Menna's contract
        trace = state.get("execution_trace", [])
        tin = sum(int(t.get("data", {}).get("tokens_in", 0)) for t in trace)
        tout = sum(int(t.get("data", {}).get("tokens_out", 0)) for t in trace)
        answer, redacted = self._redact(state.get("response", ""), room_id)

        with self._lock:
            self.latencies.append(latency)
            self.tokens_total += tin + tout
        return {
            "answer": answer, "route": state.get("route", ""), "execution_trace": trace, "evaluation_result": ev,
            "latency_ms": round(latency, 1), "tokens_in": tin, "tokens_out": tout,
            "retries": state.get("retry_count", 0), "model": getattr(self.c.llm, "name", "?"),
            "requires_approval": state.get("proposed_action") is not None,
            "proposed_action": state.get("proposed_action"), "redacted": redacted,
            "cited": [d["document_id"] for d in state.get("retrieved_documents", [])],
        }

    # ------------------------------------------------------------------ act (HITL + keypad)
    def act(self, session_id: str, room_id: str, object_id: str, action: str,
            value: Optional[str], decision: str) -> dict:
        with self._lock:
            if decision in ("approved", "rejected"):
                self.decisions[decision] += 1
            if decision == "rejected":
                return {"executed": False, "success": False}
            if action != "enter_code":
                return {"executed": True, "success": True}
            key = (session_id, room_id)
            if self.wrong[key] >= MAX_WRONG_CODES:
                return {"executed": False, "success": False, "locked": True}
            expected = self.solutions.get(room_id, {}).get("objects", {}).get(object_id)
            ok = expected is not None and str(value or "") == expected
            self.code_attempts += 1
            if ok:
                self.code_success += 1
            else:
                self.wrong[key] += 1
            return {"executed": True, "success": ok}

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        with self._lock:
            lat = sorted(self.latencies)
            dec = self.decisions["approved"] + self.decisions["rejected"]

            def pct(p):
                return round(lat[min(len(lat) - 1, int(round((len(lat) - 1) * p)))], 1) if lat else None
            return {
                "asks": len(lat), "latency_mean_ms": round(statistics.mean(lat), 1) if lat else None,
                "latency_p50_ms": pct(.5), "latency_p95_ms": pct(.95), "tokens_total": self.tokens_total,
                "approved": self.decisions["approved"], "rejected": self.decisions["rejected"],
                "approval_rate": round(self.decisions["approved"] / dec, 3) if dec else None,
                "code_attempts": self.code_attempts, "code_success": self.code_success,
            }

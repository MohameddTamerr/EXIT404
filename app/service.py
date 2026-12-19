"""Business logic between the HTTP layer and the components.

Keeps main.py thin and lets the benchmark/tests call the same logic
without going through HTTP.
"""
from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Callable, Optional

from .adapters import Components, build_components
from .mock_components import now_iso
from .schemas import APIResponse, EvaluationResult, GameState, RetrievedDocument

MAX_RETRIES = 3  # agreed in interfaces.md


def new_agent_state(session_id: str, room_id: str, query: str, game_state: dict) -> dict:
    """Agent State exactly as defined in interfaces.md section 2."""
    return {
        "session_id": session_id, "room_id": room_id, "query": query, "refined_query": "",
        "route": "", "messages": [], "retrieved_documents": [], "retry_count": 0,
        "max_retries": MAX_RETRIES, "evaluation_result": {}, "response": "",
        "game_state": game_state, "proposed_action": None, "human_decision": None,
        "execution_trace": [],
    }


class SessionNotFound(KeyError):
    pass


class AppService:
    def __init__(self, components: Optional[Components] = None):
        self.c = components or build_components()
        self.sessions: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    # ---------- sessions ----------
    def create_session(self, room_id: str) -> dict:
        session_id = uuid.uuid4().hex[:12]
        game_state = self.c.game_engine.new_session(session_id, room_id)
        GameState(**game_state)  # validate Ramy's contract
        with self._lock:
            self.sessions[session_id] = {"room_id": room_id, "history": [], "pending": None,
                                         "created_at": now_iso(), "last_state": None}
        return {"session_id": session_id, "room_id": room_id, "game_state": game_state}

    def _session(self, session_id: str) -> dict:
        if session_id not in self.sessions:
            raise SessionNotFound(session_id)
        return self.sessions[session_id]

    def get_game_state(self, session_id: str) -> dict:
        self._session(session_id)
        return self.c.game_engine.get_state(session_id)

    def get_history(self, session_id: str) -> list[dict]:
        return self._session(session_id)["history"]

    # ---------- main query ----------
    def handle_query(self, session_id: str, query: str, emit: Optional[Callable[[dict], None]] = None) -> dict:
        sess = self._session(session_id)
        state = new_agent_state(session_id, sess["room_id"], query, self.c.game_engine.get_state(session_id))
        state["messages"] = [m for h in sess["history"][-5:] for m in h.get("messages", [])]

        t0 = time.perf_counter()
        state = self.c.agent.run(state, emit=emit)
        total_ms = round((time.perf_counter() - t0) * 1000, 2)

        docs = state.get("retrieved_documents") or []
        for d in docs:
            RetrievedDocument(**d)  # validate Mohamed's contract
        if docs and hasattr(self.c.game_engine, "record_clues"):
            self.c.game_engine.record_clues(session_id, [d["document_id"] for d in docs])

        ev = state.get("evaluation_result") or None
        if ev:
            EvaluationResult(**ev)  # validate Menna's contract

        requires_approval = state.get("proposed_action") is not None
        sess["pending"] = state if requires_approval else None
        state["game_state"] = self.c.game_engine.get_state(session_id)
        state["messages"] = [{"role": "user", "content": query}, {"role": "assistant", "content": state["response"]}]

        response = APIResponse(
            session_id=session_id, response=state["response"], route=state.get("route", ""),
            game_state=state["game_state"], execution_trace=state["execution_trace"],
            requires_approval=requires_approval, proposed_action=state.get("proposed_action"),
            evaluation_result=ev,
        ).model_dump()
        # extra (non-interface) info for the UI: documents for the evidence graph + timing
        response_extra = {"retrieved_documents": docs, "total_latency_ms": total_ms}
        sess["history"].append({"query": query, "messages": state["messages"], **response, **response_extra})
        sess["last_state"] = state
        return {**response, **response_extra}

    # ---------- HITL ----------
    def handle_decision(self, session_id: str, decision: str, feedback: Optional[str] = None) -> dict:
        sess = self._session(session_id)
        state = sess.get("pending")
        if not state:
            raise ValueError("No action is waiting for approval in this session.")
        state["human_decision"] = decision
        t0 = time.perf_counter()
        trace = state["execution_trace"]
        trace.append({"step": len(trace) + 1, "node": "human_review", "status": "completed", "timestamp": now_iso(),
                      "duration_ms": 0.0, "summary": f"human {decision}" + (f": {feedback}" if feedback else ""),
                      "data": {"decision": decision}})
        if decision == "approved":
            result = self.c.game_engine.apply_action(session_id, state["proposed_action"])
            state["response"] = result["message"]
            trace.append({"step": len(trace) + 1, "node": "execute_action", "status": "completed",
                          "timestamp": now_iso(), "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                          "summary": "success" if result["success"] else "action failed",
                          "data": {"success": result["success"]}})
        else:
            state["response"] = "Okay, I cancelled that action." + (f" Note: {feedback}" if feedback else "")
        sess["pending"] = None
        state["game_state"] = self.c.game_engine.get_state(session_id)
        response = APIResponse(
            session_id=session_id, response=state["response"], route=state.get("route", "game_action"),
            game_state=state["game_state"], execution_trace=trace, requires_approval=False,
            proposed_action=state["proposed_action"], evaluation_result=state.get("evaluation_result") or None,
        ).model_dump()
        sess["history"].append({"query": f"[{decision}]", **response})
        return {**response, "human_decision": decision}

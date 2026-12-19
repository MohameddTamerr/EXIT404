"""Mock versions of every teammate's component.

Why: interfaces.md says "use mock data for independent development". These mocks
let the API, UI and benchmark run end-to-end today. When a teammate's real
component is ready, point an env var at it (see app/adapters.py) — no code
change needed here.

Each mock follows the shared interfaces exactly (field names + types).
"""
from __future__ import annotations

import math
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional

# --------------------------------------------------------------------------
# Mock knowledge base (player-accessible clues ONLY — no solutions in here)
# --------------------------------------------------------------------------
CLUES: list[dict[str, Any]] = [
    {
        "document_id": "doc_001", "room_id": "room_1", "puzzle_id": "p1_door",
        "content": "A sticky note on the monitor reads: the door keypad code is the year the lab was founded, written in reverse.",
        "source": "sticky_note", "metadata": {"object": "monitor", "references": ["founded", "plaque"]},
    },
    {
        "document_id": "doc_002", "room_id": "room_1", "puzzle_id": "p1_door",
        "content": "A framed plaque on the wall says: Research Lab, founded 1274.",
        "source": "wall_plaque", "metadata": {"object": "plaque", "references": []},
    },
    {
        "document_id": "doc_003", "room_id": "room_1", "puzzle_id": "p2_cabinet",
        "content": "The metal cabinet is locked. Something small and brass glints under the keyboard.",
        "source": "room_description", "metadata": {"object": "cabinet", "references": ["keyboard", "brass"]},
    },
    {
        "document_id": "doc_004", "room_id": "room_1", "puzzle_id": "p2_cabinet",
        "content": "Under the keyboard you find a small brass key with a tag that says cabinet.",
        "source": "keyboard", "metadata": {"object": "keyboard", "references": []},
    },
    {
        "document_id": "doc_005", "room_id": "room_1", "puzzle_id": "p3_terminal",
        "content": "The terminal asks for a password. The whiteboard says: password is the server rack name followed by its number.",
        "source": "whiteboard", "metadata": {"object": "terminal", "references": ["rack", "orion"]},
    },
    {
        "document_id": "doc_006", "room_id": "room_1", "puzzle_id": "p3_terminal",
        "content": "The tall server rack has a metal label: ORION, rack number 7.",
        "source": "server_rack", "metadata": {"object": "rack", "references": []},
    },
    {
        "document_id": "doc_101", "room_id": "room_2", "puzzle_id": "p1_vault",
        "content": "The vault dial has three numbers. A painting shows three birds on a wire.",
        "source": "painting", "metadata": {"object": "vault", "references": []},
    },
]

# Hidden ground truth — ONLY the game engine reads this. Never retrievable.
_SOLUTIONS = {
    "p1_door": {"type": "enter_code", "value": "4721"},
    "p2_cabinet": {"type": "open", "requires_item": "brass key"},
    "p3_terminal": {"type": "enter_password", "value": "orion7"},
}

_STOPWORDS = set(
    "a an the is are was were be of to in on at for and or what how do i my me it this that "
    "with by from where which who can you we get out there any about tell".split()
)

# Query-expansion dictionary used by the mock evaluator to build refined queries
_SYNONYMS = {
    "door": ["keypad", "code"], "exit": ["door", "keypad", "code"], "escape": ["door", "keypad"],
    "drawer": ["cabinet"], "locker": ["cabinet"], "computer": ["terminal", "password"],
    "login": ["terminal", "password"], "pc": ["terminal", "password"], "key": ["brass", "cabinet"],
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


def estimate_tokens(text: str) -> int:
    """~4 chars per token. Real LLM backends return exact usage instead."""
    return max(1, math.ceil(len(text) / 4))


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------
# Mohamed — Retriever
# --------------------------------------------------------------------------
class MockRetriever:
    def __init__(self, corpus: Optional[list[dict]] = None):
        self.corpus = corpus or CLUES

    def retrieve(self, query: str, room_id: str, top_k: int = 3) -> list[dict]:
        q = set(tokenize(query))
        if not q:
            return []
        scored = []
        for doc in self.corpus:
            if doc["room_id"] != room_id:
                continue
            d = set(tokenize(doc["content"])) | set(tokenize(doc["metadata"].get("object", "")))
            overlap = len(q & d)
            if overlap:
                scored.append({**doc, "relevance_score": round(overlap / len(q), 3)})
        scored.sort(key=lambda x: x["relevance_score"], reverse=True)
        return scored[:top_k]


# --------------------------------------------------------------------------
# Menna — Evaluator
# --------------------------------------------------------------------------
class MockEvaluator:
    threshold = 0.25

    def evaluate(self, query: str, documents: list[dict], response: Optional[str] = None) -> dict:
        if not documents:
            refined = self._expand(query, [])
            return {
                "relevance_score": 0.0, "faithfulness_score": None, "groundedness_score": None,
                "is_sufficient": False, "passed": False, "missing_information": ["no relevant clues"],
                "feedback": "No documents retrieved.", "refined_query": refined if refined != query else None,
            }
        relevance = max(d.get("relevance_score") or 0 for d in documents)
        all_text = " ".join(d["content"] for d in documents).lower()
        # multi-hop check: a clue may point to another object we have not retrieved yet
        missing = sorted({
            ref for d in documents for ref in d.get("metadata", {}).get("references", [])
            if not any(ref in o["content"].lower() for o in documents if o is not d)
        })
        faith = ground = None
        if response:
            r = set(tokenize(response))
            ctx = set(tokenize(all_text))
            ground = round(len(r & ctx) / max(1, len(r)), 3)
            faith = ground
        sufficient = relevance >= self.threshold and not missing
        refined = None if sufficient else self._expand(query, missing)
        return {
            "relevance_score": round(min(1.0, relevance), 3),
            "faithfulness_score": faith,
            "groundedness_score": ground,
            "is_sufficient": sufficient,
            "passed": sufficient and (faith is None or faith >= 0.5),
            "missing_information": missing,
            "feedback": "Context sufficient." if sufficient else f"Missing: {', '.join(missing) or 'more relevant clues'}",
            "refined_query": refined,
        }

    @staticmethod
    def _expand(query: str, missing: list[str]) -> str:
        extra = list(missing)
        for t in tokenize(query):
            extra += _SYNONYMS.get(t, [])
        extra = [e for e in dict.fromkeys(extra) if e not in query.lower()]
        return f"{query} {' '.join(extra)}".strip()


# --------------------------------------------------------------------------
# LLM (mock)
# --------------------------------------------------------------------------
class MockLLM:
    name = "mock-llm"

    def __init__(self):
        # simulated latency so charts are not all zeros; set MOCK_LLM_LATENCY=0 to disable
        self.simulate = os.getenv("MOCK_LLM_LATENCY", "1") != "0"

    def generate(self, question: str, documents: list[dict]) -> tuple[str, dict]:
        prompt = question + " ".join(d["content"] for d in documents)
        if documents:
            facts = " ".join(d["content"] for d in documents[:3])
            text = f"Here is what the clues tell us: {facts}"
        else:
            text = ("I don't have specific information about this room. "
                    "Try examining the objects around you, like the monitor, cabinet or terminal.")
        usage = {"prompt_tokens": estimate_tokens(prompt) + 120, "completion_tokens": estimate_tokens(text)}
        if self.simulate:
            time.sleep(0.03 + 0.0004 * (usage["prompt_tokens"] + 3 * usage["completion_tokens"]))
        return text, usage


# --------------------------------------------------------------------------
# Ramy — Game engine
# --------------------------------------------------------------------------
_ACTION_PATTERNS = [
    (r"\b(?:enter|type|input|try)\s+(?:the\s+)?(?:door\s+)?(?:code|pin)\s+([a-z0-9]+)", "enter_code", "door_keypad"),
    (r"\b(?:enter|type|input|try)\s+(?:the\s+)?password\s+([a-z0-9]+)", "enter_password", "terminal"),
    (r"\b(?:take|pick up|grab)\s+(?:the\s+)?(.+?)\s*$", "take_item", None),
    (r"\b(?:open|unlock)\s+(?:the\s+)?([a-z]+)", "open", None),
]


class MockGameEngine:
    def __init__(self):
        self.sessions: dict[str, dict] = {}

    def new_session(self, session_id: str, room_id: str) -> dict:
        self.sessions[session_id] = {
            "session_id": session_id, "room_id": room_id, "inventory": [], "discovered_clues": [],
            "solved_puzzles": [], "available_actions": self._actions([], []), "hint_level": 0,
            "game_status": "in_progress",
        }
        return self.get_state(session_id)

    def get_state(self, session_id: str) -> dict:
        return dict(self.sessions[session_id])

    def record_clues(self, session_id: str, document_ids: list[str]) -> None:
        s = self.sessions[session_id]
        for d in document_ids:
            if d not in s["discovered_clues"]:
                s["discovered_clues"].append(d)

    def parse_action(self, text: str) -> Optional[dict]:
        t = text.lower().strip()
        for pattern, kind, target in _ACTION_PATTERNS:
            m = re.search(pattern, t)
            if m:
                value = m.group(1).strip()
                if kind in ("take_item", "open"):
                    return {"type": kind, "target": value, "value": None}
                return {"type": kind, "target": target, "value": value}
        return None

    def apply_action(self, session_id: str, action: dict) -> dict:
        s = self.sessions[session_id]
        kind, target, value = action.get("type"), action.get("target"), action.get("value")
        ok, msg = False, "Nothing happens."
        if kind == "take_item" and "brass" in (target or "") and "brass key" not in s["inventory"]:
            ok, msg = True, "You picked up the brass key."
            s["inventory"].append("brass key")
        elif kind == "open" and target == "cabinet":
            if "brass key" in s["inventory"]:
                ok, msg = True, "The cabinet opens. Inside are dusty server manuals."
                self._solve(s, "p2_cabinet")
            else:
                msg = "The cabinet is locked."
        elif kind == "enter_code":
            if value == _SOLUTIONS["p1_door"]["value"]:
                ok, msg = True, "The keypad beeps green. The door unlocks!"
                self._solve(s, "p1_door")
            else:
                msg = "The keypad flashes red. Wrong code."
        elif kind == "enter_password":
            if value == _SOLUTIONS["p3_terminal"]["value"]:
                ok, msg = True, "Access granted. The terminal shows the exit log."
                self._solve(s, "p3_terminal")
            else:
                msg = "ACCESS DENIED."
        if len(s["solved_puzzles"]) == len(_SOLUTIONS):
            s["game_status"] = "escaped"
        s["available_actions"] = self._actions(s["inventory"], s["solved_puzzles"])
        return {"success": ok, "message": msg, "game_state": self.get_state(session_id)}

    @staticmethod
    def _solve(s: dict, pid: str) -> None:
        if pid not in s["solved_puzzles"]:
            s["solved_puzzles"].append(pid)

    @staticmethod
    def _actions(inventory: list, solved: list) -> list[str]:
        acts = ["examine room", "enter code <code>", "enter password <password>"]
        if "brass key" not in inventory:
            acts.append("take brass key")
        if "p2_cabinet" not in solved:
            acts.append("open cabinet")
        return acts


# --------------------------------------------------------------------------
# Farida — Agentic RAG graph (mock of the LangGraph flow)
# --------------------------------------------------------------------------
_GREETINGS = {"hi", "hello", "hey", "thanks", "thank"}


class MockAgent:
    """Simulates the LangGraph nodes: router → retrieve → evaluate → (rewrite → retrieve)* → generate.

    Uses whatever retriever/evaluator/llm/game_engine it is given, so a real
    component from a teammate can be tested inside this flow.
    """

    def __init__(self, retriever, evaluator, llm, game_engine):
        self.retriever, self.evaluator, self.llm, self.game = retriever, evaluator, llm, game_engine

    def run(self, state: dict, emit: Optional[Callable[[dict], None]] = None) -> dict:
        trace = state.setdefault("execution_trace", [])

        def step(node: str, fn: Callable[[], tuple[str, dict]]):
            emit and emit({"type": "node_start", "node": node, "timestamp": now_iso()})
            t0 = time.perf_counter()
            summary, data = fn()
            entry = {
                "step": len(trace) + 1, "node": node, "status": "completed", "timestamp": now_iso(),
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2), "summary": summary, "data": data,
            }
            trace.append(entry)
            emit and emit({"type": "node_end", **entry})

        query = state["query"]

        def router():
            # a question ("how can I open the cabinet?") is a retrieval request, not a command
            is_question = query.strip().endswith("?") or re.match(
                r"^\s*(how|what|where|why|when|which|who|can|could|should|is|are|do|does)\b", query.lower())
            action = None if is_question else self.game.parse_action(query)
            if action:
                state["route"], state["proposed_action"] = "game_action", action
            elif set(tokenize(query) or query.lower().split()) <= _GREETINGS:
                state["route"] = "direct"
            else:
                state["route"] = "retrieval"
            return f"route = {state['route']}", {"route": state["route"]}

        step("router", router)

        if state["route"] == "game_action":
            def propose():
                a = state["proposed_action"]
                state["response"] = f"I want to perform: {a['type']} → {a['target']}" + (
                    f" ({a['value']})" if a.get("value") else "") + ". Do you approve?"
                return "action proposed, waiting for human approval", {"proposed_action": a}
            step("propose_action", propose)
            return state

        if state["route"] == "direct":
            def direct():
                state["response"] = "Hello, detective! Ask me about anything you see in the room."
                return "direct answer", {}
            step("respond", direct)
            return state

        state["refined_query"] = state.get("refined_query") or query
        while True:
            def retrieve():
                docs = self.retriever.retrieve(state["refined_query"], state["room_id"], top_k=3)
                state["retrieved_documents"] = docs
                return f"{len(docs)} documents", {"query": state["refined_query"], "document_ids": [d["document_id"] for d in docs]}
            step("retrieve", retrieve)

            def evaluate():
                ev = self.evaluator.evaluate(state["refined_query"], state["retrieved_documents"])
                state["evaluation_result"] = ev
                return f"relevance={ev['relevance_score']} sufficient={ev['is_sufficient']}", {"evaluation": ev}
            step("evaluate", evaluate)

            ev = state["evaluation_result"]
            if ev["is_sufficient"] or state["retry_count"] >= state["max_retries"] or not ev.get("refined_query"):
                break

            def rewrite():
                state["retry_count"] += 1
                state["refined_query"] = ev["refined_query"]
                return f"retry {state['retry_count']}: '{state['refined_query']}'", {"refined_query": state["refined_query"]}
            step("rewrite_query", rewrite)

        def generate():
            text, usage = self.llm.generate(query, state["retrieved_documents"])
            state["response"] = text
            # final evaluation including faithfulness of the generated answer
            state["evaluation_result"] = self.evaluator.evaluate(state["refined_query"], state["retrieved_documents"], text)
            return f"answer generated ({usage['completion_tokens']} tokens)", {
                "tokens_in": usage["prompt_tokens"], "tokens_out": usage["completion_tokens"]}
        step("generate", generate)
        return state

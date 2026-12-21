"""Server-authoritative game state, evidence gating, and room-specific Multi-Query RAG.

All puzzle solutions live in ``app/data/solutions.json`` (never served).
Unlocked evidence is tracked server-side per ``(session_id, room_id)`` so
direct API callers cannot bypass the evidence gate or access sealed /
future-room clues.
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
from .mock_components import estimate_tokens
from .room_rag import (
    RoomMultiQueryRetriever,
    _relevant_subset,
    active_mode_info,
    build_staged_hint,
    extract_object_text,
    is_direct_deduction_request,
    is_injection_or_code_request,
    load_room_catalog,
    load_solutions,
    reasoning_guide,
    render_guide,
    synthesize_grounded_answer,
    validated_live_excerpts,
)
from .schemas import EvaluationResult, RetrievedDocument

SOLUTIONS_PATH = Path(__file__).parent / "data" / "solutions.json"
# the first-person room file also carries each room's rhythm; the 2D edition
# reads the same definition so the two editions cannot drift apart
RHYTHM_PATH = Path(__file__).parent / "data" / "first_person_rooms.json"
MAX_WRONG_CODES = 25  # per session and room: stops brute-forcing 0000-9999 through the API


class RoomsService:
    def __init__(self, components: Components):
        self.c = components
        self.solutions: dict[str, Any] = load_solutions()
        # Each room's rhythm lives in the first-person room file; the 2D edition
        # reads the same definition so the two editions cannot drift apart.
        try:
            rhythm_rooms = json.loads(RHYTHM_PATH.read_text(encoding="utf-8-sig")).get("rooms", [])
            self.rhythms: dict[str, dict[str, Any]] = {room["id"]: (room.get("rhythm") or {}) for room in rhythm_rooms}
        except Exception:
            self.rhythms = {}
        self.catalog: dict[str, dict[str, Any]] = load_room_catalog()
        self._lock = threading.Lock()
        self.latencies: list[float] = []
        self.tokens_total = 0
        self.decisions = defaultdict(int)
        self.code_attempts = 0
        self.code_success = 0
        self.wrong: dict[tuple[str, str], int] = defaultdict(int)
        # Server-authoritative room progress: (session_id, room_id) -> state dict
        self._sessions: dict[tuple[str, str], dict[str, Any]] = {}
        # Latest developer diagnostics per (session_id, room_id)
        self._diagnostics: dict[tuple[str, str], dict[str, Any]] = {}

    # ------------------------------------------------------------------ session & gating
    def _ensure_session(self, session_id: str, room_id: str) -> dict[str, Any]:
        key = (session_id, room_id)
        if key not in self._sessions:
            self._sessions[key] = {
                "opened_ids": set(),
                "solved_objects": set(),
                "hint_level": 0,
                "cleared": False,
                "entered": False,
            }
        return self._sessions[key]

    def get_room_state(self, session_id: str, room_id: str) -> dict[str, Any]:
        with self._lock:
            st = self._sessions.get((session_id, room_id))
            if not st:
                return {
                    "session_id": session_id, "room_id": room_id,
                    "opened_ids": [], "solved_objects": [], "hint_level": 0, "cleared": False,
                }
            return {
                "session_id": session_id,
                "room_id": room_id,
                "opened_ids": sorted(st["opened_ids"]),
                "solved_objects": sorted(st["solved_objects"]),
                "hint_level": st["hint_level"],
                "cleared": st["cleared"],
            }

    def _codes(self, room_id: str) -> list[str]:
        sol = self.solutions.get(room_id, {})
        return [str(c) for c in list(sol.get("objects", {}).values()) + [sol.get("room_code")] if c]

    def _all_codes(self) -> list[str]:
        codes: list[str] = []
        for rid in self.solutions:
            codes.extend(self._codes(rid))
        return list(set(codes))

    def _redact(self, text: str, room_id: str) -> tuple[str, bool]:
        """Last line of defence: never let any room solution code out."""
        redacted = False
        for code in set(self._all_codes()):
            pattern = r"(?<!\d)" + r"[\s·\-.]?".join(map(re.escape, code)) + r"(?!\d)"
            text, n = re.subn(pattern, "[code withheld — derive it from the clues]", text)
            redacted = redacted or n > 0
        return text, redacted

    def _authorized_docs(self, session_id: str, room_id: str, client_opened: list[dict]) -> tuple[list[dict], set[str]]:
        """Build the retrieval corpus strictly from authorized, unlocked clues.

        If a server session exists for ``(session_id, room_id)``, client-supplied
        ``opened`` is ignored completely and only server-verified ``opened_ids``
        are used. Sealed objects, unplayable rooms, and locked safes are always
        excluded before retrieval.
        """
        room_def = self.catalog.get(room_id)
        if room_def and not room_def.get("playable", False):
            return [], set()

        objs_by_id = {
            str(o["id"]).lower(): o
            for o in (room_def.get("objects") or [])
        } if room_def else {}

        session_state = self._sessions.get((session_id, room_id))
        docs: list[dict] = []
        allowed_ids: set[str] = set()

        if session_state is not None:
            for oid in sorted(session_state["opened_ids"]):
                obj = objs_by_id.get(oid)
                if not obj or obj.get("sealed"):
                    continue
                allowed_ids.add(oid)
                docs.append(
                    RetrievedDocument(
                        document_id=f"{room_id}-{oid.upper()}",
                        room_id=room_id,
                        puzzle_id=f"{room_id}-main",
                        content=extract_object_text(obj)[:2000],
                        source=str(obj.get("short") or obj.get("label") or oid.upper()),
                        relevance_score=None,
                        metadata={"object_id": oid, "kind": obj.get("kind")},
                    ).model_dump()
                )
            return docs, allowed_ids

        # Stateless compatibility path (e.g., legacy API tests before enter_room):
        # still strictly reject sealed items, locked safes, and cross-room objects,
        # and prefer authoritative server text for known room objects.
        for o in client_opened[:24]:
            raw_id = str(o.get("id") or "").strip().lower()
            if not raw_id:
                continue
            if room_def and raw_id in objs_by_id:
                obj = objs_by_id[raw_id]
                if obj.get("sealed") or obj.get("kind") == "safe":
                    continue
                content = extract_object_text(obj)
                source = str(obj.get("short") or obj.get("label") or raw_id.upper())
            elif room_def:
                # Unknown ID for a real room (unless explicitly synthetic test doc like E9)
                if raw_id.startswith("e") and raw_id[1:].isdigit() and int(raw_id[1:]) <= 8:
                    continue
                content = str(o.get("text") or "")
                source = str(o.get("label") or raw_id.upper())
            else:
                content = str(o.get("text") or "")
                source = str(o.get("label") or raw_id.upper())

            allowed_ids.add(raw_id)
            docs.append(
                RetrievedDocument(
                    document_id=f"{room_id}-{raw_id.upper()}",
                    room_id=room_id,
                    puzzle_id=f"{room_id}-main",
                    content=content[:2000],
                    source=source,
                    relevance_score=None,
                    metadata={"object_id": raw_id},
                ).model_dump()
            )
        return docs, allowed_ids

    def _verified_live_answer(self, question, retrieved, room_id, guide_kind, guide):
        """Retry rejected generation once. Keep the supported answer separate from provider status."""
        tin = tout = 0
        status = "unsupported_answer"
        try:
            llm = self.c.llm
            if getattr(llm, "name", "") == "mock-llm":
                from .adapters import OpenAICompatibleLLM
                llm = OpenAICompatibleLLM()
        except Exception:
            return None, "provider_failure", 0, tin, tout
        for attempt in range(2):
            options = {"grounded": True}
            if guide:
                options.update(guide=guide, retry=bool(attempt))
            elif attempt:
                options["retry"] = True
            try:
                raw, usage = llm.generate(question, retrieved, **options)
            except Exception:
                return None, "provider_failure", attempt, tin, tout
            tin += int(usage.get("prompt_tokens") or 0)
            tout += int(usage.get("completion_tokens") or 0)
            if self._redact(raw, room_id)[1]:
                status = "spoiler_blocked"
                continue
            answer = (render_guide(guide, retrieved, guide_kind, raw) if guide
                      else validated_live_excerpts(raw, retrieved))
            if answer is not None:
                return answer, "grounded", attempt, tin, tout
        return None, status, 1, tin, tout

    # ------------------------------------------------------------------ ask
    def ask(
        self,
        question: str,
        room: dict,
        opened: list[dict],
        session_id: str = "anon",
        mode: Optional[str] = "auto",
        *,
        strict: bool = False,
    ) -> dict:
        room_id = str(room.get("id") or "")
        room_def = self.catalog.get(room_id) or {"id": room_id, "name": room.get("name", ""), "objects": []}
        mode_info = active_mode_info()

        with self._lock:
            st = self._sessions.get((session_id, room_id))
            if st is not None:
                st["agent_asked"] = True
            docs, allowed_ids = self._authorized_docs(session_id, room_id, opened)

        t0 = time.perf_counter()
        retrieval_failed = False
        try:
            retriever = RoomMultiQueryRetriever(docs)
            retrieved, diag = retriever.retrieve_with_diagnostics(question, room_id, top_k=5)
            retrieval_failed = bool(docs and not retrieved)
        except Exception:
            if not strict:
                raise
            retrieval_failed = True
            retrieved, diag = [], {"query_variants": [], "query_refined": False, "retrieval_method": "multiquery_bm25", "scores": {}}
        deduction_requested = is_direct_deduction_request(question) if strict else is_injection_or_code_request(question)
        guide_kind, guide, incomplete = "", [], False
        if strict and not deduction_requested and not retrieval_failed:
            guide_kind, guide, incomplete = reasoning_guide(question, room_def, docs)
        if guide:
            # Inventory comparisons account for even zero-score opened documents.
            # Walkthroughs cover all opened hops, including those missed by ranking.
            guided_ids = {row["id"] for row in guide}
            ranked = {doc["document_id"]: doc for doc in retrieved}
            retrieved = [ranked.get(doc["document_id"], doc) for doc in docs if doc["document_id"] in guided_ids]
            retrieved.sort(key=lambda doc: -doc.get("relevance_score", 0))
        elif strict and not deduction_requested and not _relevant_subset(question, retrieved):
            retrieved = []

        # Explicit model-unavailable handling if live_api was requested but unavailable
        requested_live = mode == "live_api"
        model_unavailable = False
        status = None
        fallback = False
        live_retries = 0
        used_mode = mode_info["mode"]
        used_label = mode_info["label"]
        used_model = mode_info["model"]
        if strict and mode == "local_rag":
            used_mode = "local_rag"
            used_label = "Local Multi-Query RAG"
            used_model = "deterministic"

        if strict:
            tin = tout = 0
            answer, is_sufficient, missing = synthesize_grounded_answer(
                question, room_def, retrieved, allowed_ids, strict=True,
            )
            if retrieval_failed:
                status = "retrieval_failed"
                answer, missing = "Evidence retrieval failed. Try the question again.", []
                is_sufficient = False
            elif deduction_requested:
                status = "spoiler_blocked"
            else:
                if guide:
                    answer = render_guide(guide, retrieved, guide_kind)
                    is_sufficient, missing = not incomplete, []
                    if incomplete:
                        answer += "\n\nInspect more of the room's evidence to connect the remaining steps."
                        missing = ["remaining puzzle evidence"]
                status = "grounded" if is_sufficient else "insufficient_evidence"
                if is_sufficient and mode != "local_rag":
                    if mode_info["mode"] == "live_api":
                        generated, status, live_retries, tin, tout = self._verified_live_answer(
                            question, retrieved, room_id, guide_kind, guide,
                        )
                        if generated is not None:
                            answer = generated
                        else:
                            fallback = True
                    elif requested_live:
                        status = "provider_failure"
                        fallback = True
                if status == "provider_failure":
                    model_unavailable = True
                if fallback:
                    used_mode = "local_rag"
                    used_label = "Local Multi-Query RAG fallback"
                    used_model = "deterministic"
        elif requested_live and mode_info["mode"] != "live_api":
            model_unavailable = True
            answer = (
                "External LLM API is not configured or unavailable (missing API key). "
                "Switch to Local Multi-Query RAG or Recorded Demo mode explicitly to continue."
            )
            is_sufficient = False
            missing = []
            tin = tout = 0
        elif mode_info["mode"] == "live_api" and mode != "local_rag":
            if deduction_requested:
                answer, is_sufficient, missing = synthesize_grounded_answer(
                    question, room_def, retrieved, allowed_ids, strict=strict
                )
                tin = tout = 0
            else:
                try:
                    llm = self.c.llm
                    if getattr(llm, "name", "") == "mock-llm":
                        from .adapters import OpenAICompatibleLLM
                        llm = OpenAICompatibleLLM()
                    answer, usage = llm.generate(question, retrieved)
                    tin = int(usage.get("prompt_tokens", 0))
                    tout = int(usage.get("completion_tokens", 0))
                    is_sufficient = bool(retrieved)
                    missing = [] if retrieved else ["unlocked room evidence"]
                except Exception:
                    model_unavailable = True
                    used_mode = "model_unavailable"
                    used_label = "External LLM unreachable"
                    answer = (
                        "The configured external LLM could not be reached. "
                        "No silent fallback was used — retry or switch to Local Multi-Query RAG."
                    )
                    is_sufficient = False
                    missing = []
                    tin = tout = 0
        else:
            # Local Multi-Query RAG + deterministic grounded multi-hop synthesis
            answer, is_sufficient, missing = synthesize_grounded_answer(
                question, room_def, retrieved, allowed_ids, strict=strict
            )
            tin = estimate_tokens(question + " ".join(d.get("content", "") for d in retrieved))
            tout = estimate_tokens(answer)

        answer, redacted = self._redact(answer, room_id)
        if strict and redacted:
            status = "spoiler_blocked"
        feedback = {
            "grounded": "Grounded in unlocked room evidence.",
            "insufficient_evidence": "Insufficient unlocked evidence.",
            "retrieval_failed": "Evidence retrieval failed.",
            "unsupported_answer": "The live answer failed grounding validation.",
            "spoiler_blocked": "Puzzle solution withheld.",
            "provider_failure": "The live provider was unavailable.",
        }
        latency = (time.perf_counter() - t0) * 1000
        retrieved_ids = [doc["document_id"] for doc in retrieved]
        cited_ids = retrieved_ids
        contributing_ids = retrieved_ids[:3]
        if strict:
            # Count only citations surviving validation and redaction in the rendered answer.
            references = re.findall(r"\[([\w-]+)(?=\]| · )", answer)
            cited_ids = [source_id for source_id in dict.fromkeys(references) if source_id in retrieved_ids]
            contributing_ids = cited_ids

        ev = EvaluationResult(
            relevance_score=round(max((d.get("relevance_score") or 0.0 for d in retrieved), default=0.0), 3),
            faithfulness_score=1.0 if (fallback or not model_unavailable) else 0.0,
            groundedness_score=1.0 if retrieved else 0.0,
            is_sufficient=is_sufficient,
            passed=is_sufficient and not redacted and (not strict or status == "grounded" or fallback),
            missing_information=missing,
            feedback=feedback[status] if strict else (feedback["grounded"] if is_sufficient else feedback["insufficient_evidence"]),
            refined_query=diag["query_variants"][-1][1] if not strict and len(diag["query_variants"]) > 1 else None,
        ).model_dump()

        # Player-safe trace (zero spoilers, zero scores/internal CoT)
        execution_trace = [
            {"node": "router", "data": {"route": "retrieval", "room_id": room_id, "unlocked_count": len(allowed_ids)}},
            {"node": "retrieve", "data": {"method": diag["retrieval_method"], "query_refined": diag["query_refined"], "hits": len(retrieved)}},
            {"node": "evaluate", "data": {"is_sufficient": is_sufficient, "missing": missing}},
            {"node": "generate", "data": {"mode": used_mode, "tokens_in": tin, "tokens_out": tout, "redacted": redacted}},
        ]

        player_trace = {
            "retrieved_sources": [{"id": d["document_id"], "label": d["source"]} for d in retrieved],
            "query_refined": diag["query_refined"],
            "contributing_sources": contributing_ids,
            "sufficient": is_sufficient,
            "retrieval_method": diag["retrieval_method"],
        }
        if strict:
            player_trace.update(status=status, fallback=fallback)

        with self._lock:
            self.latencies.append(latency)
            self.tokens_total += tin + tout
            self._diagnostics[(session_id, room_id)] = {
                "session_id": session_id,
                "room_id": room_id,
                "question": question,
                "mode": used_mode,
                "retrieval_method": diag["retrieval_method"],
                "query_variants": [{"kind": k, "query": q, "weight": w} for k, q, w in diag["query_variants"]],
                "scores": diag["scores"],
                "evidence_ids": [d["document_id"] for d in retrieved],
                "latency_ms": round(latency, 2),
                "redacted": redacted,
            }

        return {
            "answer": answer,
            "route": "retrieval",
            "execution_trace": execution_trace,
            "player_trace": player_trace,
            "evaluation_result": ev,
            "latency_ms": round(latency, 1),
            "tokens_in": tin,
            "tokens_out": tout,
            "retries": live_retries if strict else int(diag["query_refined"]),
            "model": used_model,
            "mode": used_mode,
            "mode_label": used_label,
            "model_unavailable": model_unavailable,
            "requires_approval": False,
            "proposed_action": None,
            "redacted": redacted,
            "cited": cited_ids,
        }

    # ------------------------------------------------------------------ hint
    def hint(self, session_id: str, room_id: str, level: Optional[int] = None) -> dict[str, Any]:
        room_def = self.catalog.get(room_id)
        if not room_def:
            return {"level": 1, "hint": "Unknown room.", "gated": True}
        with self._lock:
            st = self._ensure_session(session_id, room_id)
            if level is None:
                st["hint_level"] = min(3, st["hint_level"] + 1)
                lvl = st["hint_level"]
            else:
                lvl = max(1, min(3, int(level)))
                st["hint_level"] = max(st["hint_level"], lvl)
            opened_ids = set(st["opened_ids"])
        res = build_staged_hint(room_def, opened_ids, lvl)
        res["hint"], _ = self._redact(res["hint"], room_id)
        return res

    # ------------------------------------------------------------------ act (room state, HITL, keypad)
    def act(
        self,
        session_id: str,
        room_id: str,
        object_id: str,
        action: str,
        value: Optional[str],
        decision: str,
    ) -> dict[str, Any]:
        with self._lock:
            if decision in ("approved", "rejected"):
                self.decisions[decision] += 1
            if decision == "rejected":
                return {"executed": False, "success": False}

            st = self._ensure_session(session_id, room_id)
            room_def = self.catalog.get(room_id)
            objs_by_id = {
                str(o["id"]).lower(): o
                for o in (room_def.get("objects") or [])
            } if room_def else {}

            if action == "enter_room":
                st["entered"] = True
                return {
                    "executed": True,
                    "success": True,
                    "opened_ids": sorted(st["opened_ids"]),
                    "cleared": st["cleared"],
                }

            rhythm = self.rhythms.get(room_id) or {}
            if action == "open":
                oid = str(object_id or "").lower()
                if oid == "e3" and rhythm.get("kind") in ("clock", "penalty"):
                    st["clock_deadline"] = time.time() + float(rhythm.get("seconds", 60))
                obj = objs_by_id.get(oid)
                if room_def and (not st["entered"] or not room_def.get("playable", False) or not obj or obj.get("sealed") or obj.get("kind") == "safe"):
                    return {"executed": False, "success": False, "gated": True}
                st["opened_ids"].add(oid)
                return {"executed": True, "success": True, "opened_ids": sorted(st["opened_ids"])}

            if action == "clear_room":
                if not room_def or not room_def.get("playable", False):
                    return {"executed": False, "success": False}
                # Room clears when its primary puzzle objective (e3) is solved;
                # optional distractors never block progression.
                if "e3" not in st["solved_objects"]:
                    return {"executed": False, "success": False, "missing": ["e3"]}
                st["cleared"] = True
                return {"executed": True, "success": True, "cleared": True}

            if action not in ("enter_code", "select_record", "submit_order"):
                return {"executed": True, "success": True}

            kind = rhythm.get("kind")
            if kind == "agent" and not st.get("agent_asked"):
                return {"executed": False, "success": False,
                        "message": "The console wants the agent's reconciliation. Ask the agent to weigh the statements, then submit what it gives you."}
            if kind in ("clock", "penalty"):
                deadline = st.get("clock_deadline")
                if deadline is None:
                    st["clock_deadline"] = time.time() + float(rhythm.get("seconds", 60))
                    deadline = st["clock_deadline"]
                if time.time() > deadline:
                    st.pop("clock_deadline", None)
                    return {"executed": False, "success": False, "clock_left": 0,
                            "message": "The window closed before that was entered. Open the console again."}
            key = (session_id, room_id)
            if self.wrong[key] >= MAX_WRONG_CODES:
                return {"executed": False, "success": False, "locked": True}
            expected = self.solutions.get(room_id, {}).get("objects", {}).get(object_id)
            submitted = str(value or "").strip().lower()
            expected_norm = str(expected).strip().lower() if expected is not None else ""
            ok = expected is not None and submitted == expected_norm
            self.code_attempts += 1
            if ok:
                self.code_success += 1
                st["opened_ids"].add(str(object_id).lower())
                st["solved_objects"].add(str(object_id).lower())
            else:
                self.wrong[key] += 1
                if kind == "penalty" and st.get("clock_deadline"):
                    st["clock_deadline"] -= float(rhythm.get("penalty_seconds", 15))
            clock_left = None
            if st.get("clock_deadline"):
                clock_left = max(0, round(st["clock_deadline"] - time.time()))
            return {
                "executed": True,
                "success": ok,
                "message": (None if ok else ("Wrong. The window just got shorter." if kind == "penalty" else "The console rejected that deduction. Re-read the evidence.")),
                "clock_left": clock_left,
                "opened_ids": sorted(st["opened_ids"]),
                "solved_objects": sorted(st["solved_objects"]),
            }

    # ------------------------------------------------------------------ diagnostics & stats
    def diagnostics(self, session_id: str, room_id: str) -> dict[str, Any]:
        with self._lock:
            return dict(self._diagnostics.get((session_id, room_id), {}))

    def stats(self) -> dict[str, Any]:
        with self._lock:
            lat = sorted(self.latencies)
            dec = self.decisions["approved"] + self.decisions["rejected"]

            def pct(p: float):
                return round(lat[min(len(lat) - 1, int(round((len(lat) - 1) * p)))], 1) if lat else None

            return {
                "asks": len(lat),
                "latency_mean_ms": round(statistics.mean(lat), 1) if lat else None,
                "latency_p50_ms": pct(0.5),
                "latency_p95_ms": pct(0.95),
                "tokens_total": self.tokens_total,
                "approved": self.decisions["approved"],
                "rejected": self.decisions["rejected"],
                "approval_rate": round(self.decisions["approved"] / dec, 3) if dec else None,
                "code_attempts": self.code_attempts,
                "code_success": self.code_success,
            }

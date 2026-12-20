"""Pydantic models that mirror docs/interfaces.md exactly.

If a teammate changes a field in docs/interfaces.md, change it here too
(after the team agrees) — these models are the contract the API enforces.
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


# ---------- 1. Retrieved Document (owner: Mohamed) ----------
class RetrievedDocument(BaseModel):
    document_id: str
    room_id: str
    puzzle_id: str
    content: str
    source: str
    relevance_score: Optional[float] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------- 3. Evaluation Result (owner: Menna) ----------
class EvaluationResult(BaseModel):
    relevance_score: float = Field(ge=0, le=1)
    faithfulness_score: Optional[float] = Field(default=None, ge=0, le=1)
    groundedness_score: Optional[float] = Field(default=None, ge=0, le=1)
    is_sufficient: bool
    passed: bool
    missing_information: list[str] = Field(default_factory=list)
    feedback: str = ""
    refined_query: Optional[str] = None


# ---------- 4. Game State (owner: Ramy) ----------
class GameState(BaseModel):
    session_id: str
    room_id: str
    inventory: list[Any] = Field(default_factory=list)
    discovered_clues: list[Any] = Field(default_factory=list)
    solved_puzzles: list[Any] = Field(default_factory=list)
    available_actions: list[Any] = Field(default_factory=list)
    hint_level: int = 0
    game_status: str = "in_progress"


# ---------- 5. API Response (owner: Marwan) ----------
class APIResponse(BaseModel):
    session_id: str
    response: str
    route: str
    game_state: dict[str, Any]
    execution_trace: list[dict[str, Any]]
    requires_approval: bool
    proposed_action: Optional[dict[str, Any]] = None
    evaluation_result: Optional[dict[str, Any]] = None


# ---------- Request bodies (API-only, not part of shared interfaces) ----------
class CreateSessionRequest(BaseModel):
    room_id: str = "room_1"


class QueryRequest(BaseModel):
    session_id: str
    query: str = Field(min_length=1, max_length=1000)


class DecisionRequest(BaseModel):
    session_id: str
    decision: Literal["approved", "rejected"]
    feedback: Optional[str] = None


class BenchmarkRunRequest(BaseModel):
    runs: int = Field(default=1, ge=1, le=10)
    systems: list[Literal["llm", "rag", "agentic_rag"]] = ["llm", "rag", "agentic_rag"]


# ---------- game front end bridge ----------
class OpenedClue(BaseModel):
    id: str = Field(max_length=40)
    label: str = Field(default="", max_length=200)
    text: str = Field(default="", max_length=2000)


class GameAskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=400)
    room: dict[str, Any] = Field(default_factory=dict)
    opened: list[OpenedClue] = Field(default_factory=list, max_length=24)
    session_id: str = Field(default="anon", max_length=64)
    mode: Optional[Literal["auto", "local_rag", "live_api", "recorded_demo"]] = "auto"


class GameHintRequest(BaseModel):
    session_id: str = Field(default="anon", max_length=64)
    room_id: str = Field(max_length=20)
    level: Optional[int] = Field(default=None, ge=1, le=3)


class NotebookSearchRequest(BaseModel):
    dataset: Literal["escape_bench", "agent_escape_bench", "musique"]
    scope_id: str = Field(min_length=1, max_length=160)
    query: str = Field(min_length=1, max_length=400)
    top_k: int = Field(default=5, ge=1, le=10)
    ranker: Literal[
        "bm25", "semantic", "hybrid", "semantic_rerank", "hybrid_rerank",
        "multiquery", "multiquery_rerank", "iterative_multiquery",
    ] = "bm25"


class GameActRequest(BaseModel):
    session_id: str = Field(default="anon", max_length=64)
    room_id: str = Field(max_length=20)
    object_id: str = Field(default="", max_length=40)
    action: Literal["enter_code", "select_record", "submit_order", "open", "needs_code", "enter_room", "clear_room"] = "enter_code"
    value: Optional[str] = Field(default=None, max_length=64)
    decision: Literal["approved", "rejected", "player"] = "player"

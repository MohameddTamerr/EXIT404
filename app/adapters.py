"""Plug-in point for teammates' real components.

Every component is chosen by an environment variable of the form
"python.module.path:ObjectName". If the variable is empty, the mock is used.

    EXIT404_RETRIEVER   -> Mohamed  : .retrieve(query, room_id, top_k=3) -> list[RetrievedDocument dict]
    EXIT404_EVALUATOR   -> Menna    : .evaluate(query, documents, response=None) -> EvaluationResult dict
    EXIT404_GAME_ENGINE -> Ramy     : .new_session(session_id, room_id) -> GameState dict
                                      .get_state(session_id) -> GameState dict
                                      .parse_action(text) -> dict | None
                                      .apply_action(session_id, action) -> {"success", "message", "game_state"}
                                      (optional) .record_clues(session_id, document_ids)
    EXIT404_AGENT       -> Farida   : .run(agent_state: dict, emit=None) -> agent_state dict
                                      (a class is called with (retriever, evaluator, llm, game_engine))
    EXIT404_LLM         -> "mock" (default) or "openai" (any OpenAI-compatible API: OpenAI, Groq, Together...)

If a teammate's function has a different signature, they (or you) add a tiny
wrapper class in their module that matches the methods above.
"""
from __future__ import annotations

import importlib
import inspect
import os
from dataclasses import dataclass
from typing import Any

from .mock_components import MockAgent, MockEvaluator, MockGameEngine, MockLLM, MockRetriever, estimate_tokens


def _load(env_name: str) -> Any | None:
    path = os.getenv(env_name, "").strip()
    if not path:
        return None
    module_name, _, attr = path.partition(":")
    obj = getattr(importlib.import_module(module_name), attr)
    return obj


class OpenAICompatibleLLM:
    """Real LLM through any OpenAI-compatible endpoint.

    .env:  LLM_API_KEY=...   LLM_MODEL=llama-3.1-8b-instant
           LLM_BASE_URL=https://api.groq.com/openai/v1   (leave empty for OpenAI)
    """

    SYSTEM = ("You are the in-game assistant of an escape room. Answer ONLY from the clues provided. "
              "Never state, guess or construct a door code, safe combination, password or PIN, even when "
              "the clues make it derivable: the player must work it out. If the clues are not enough, say so "
              "and suggest what to examine. At most three short sentences, plain text.")

    def __init__(self):
        from openai import OpenAI  # imported lazily so the mock path needs no extra package

        self.client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.getenv("LLM_BASE_URL") or None)
        self.name = os.getenv("LLM_MODEL", "gpt-4o-mini")

    def generate(self, question: str, documents: list[dict]) -> tuple[str, dict]:
        context = "\n".join(f"- [{d['document_id']}] {d['content']}" for d in documents) or "(no clues retrieved)"
        resp = self.client.chat.completions.create(
            model=self.name, temperature=0,
            messages=[{"role": "system", "content": self.SYSTEM},
                      {"role": "user", "content": f"Clues:\n{context}\n\nPlayer question: {question}"}],
        )
        text = resp.choices[0].message.content or ""
        u = resp.usage
        usage = ({"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens} if u else
                 {"prompt_tokens": estimate_tokens(context + question), "completion_tokens": estimate_tokens(text)})
        return text, usage


def _instantiate(obj: Any, *args) -> Any:
    if inspect.isclass(obj):
        return obj(*args) if args else obj()
    return obj


@dataclass
class Components:
    retriever: Any
    evaluator: Any
    game_engine: Any
    llm: Any
    agent: Any
    sources: dict[str, str]


def build_components() -> Components:
    sources = {}

    def pick(env: str, mock_cls):
        obj = _load(env)
        sources[env] = os.getenv(env) if obj is not None else "mock"
        return _instantiate(obj) if obj is not None else mock_cls()

    retriever = pick("EXIT404_RETRIEVER", MockRetriever)
    evaluator = pick("EXIT404_EVALUATOR", MockEvaluator)
    game_engine = pick("EXIT404_GAME_ENGINE", MockGameEngine)

    if os.getenv("EXIT404_LLM", "mock").lower() == "openai":
        llm, sources["EXIT404_LLM"] = OpenAICompatibleLLM(), "openai"
    else:
        llm, sources["EXIT404_LLM"] = MockLLM(), "mock"

    agent_obj = _load("EXIT404_AGENT")
    if agent_obj is None:
        agent, sources["EXIT404_AGENT"] = MockAgent(retriever, evaluator, llm, game_engine), "mock"
    else:
        agent = _instantiate(agent_obj, retriever, evaluator, llm, game_engine)
        sources["EXIT404_AGENT"] = os.getenv("EXIT404_AGENT")

    return Components(retriever, evaluator, game_engine, llm, agent, sources)

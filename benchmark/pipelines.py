"""The three systems we compare. All use the SAME components so the comparison is fair.

    llm          : question -> LLM (no retrieval)
    rag          : question -> retrieve once (top-3) -> LLM
    agentic_rag  : full agent graph (router, evaluate, rewrite/retry up to 3, generate)

Each returns a uniform dict so metrics can be computed the same way.
"""
from __future__ import annotations

import time

from app.adapters import Components
from app.service import new_agent_state


def _result(answer, docs, tokens_in, tokens_out, latency_ms, retries=0, trace=None, route="retrieval", llm_calls=1):
    return {"answer": answer, "documents": docs, "tokens_in": tokens_in, "tokens_out": tokens_out,
            "latency_ms": round(latency_ms, 2), "retries": retries, "trace": trace or [], "route": route,
            "llm_calls": llm_calls}


def run_llm_only(c: Components, question: str, room_id: str) -> dict:
    t0 = time.perf_counter()
    answer, usage = c.llm.generate(question, [])
    return _result(answer, [], usage["prompt_tokens"], usage["completion_tokens"], (time.perf_counter() - t0) * 1000)


def run_rag(c: Components, question: str, room_id: str) -> dict:
    t0 = time.perf_counter()
    docs = c.retriever.retrieve(question, room_id, top_k=3)
    answer, usage = c.llm.generate(question, docs)
    return _result(answer, docs, usage["prompt_tokens"], usage["completion_tokens"], (time.perf_counter() - t0) * 1000)


def run_agentic_rag(c: Components, question: str, room_id: str) -> dict:
    session_id = f"bench_{time.time_ns()}"
    c.game_engine.new_session(session_id, room_id)
    state = new_agent_state(session_id, room_id, question, c.game_engine.get_state(session_id))
    t0 = time.perf_counter()
    state = c.agent.run(state)
    latency = (time.perf_counter() - t0) * 1000
    trace = state.get("execution_trace", [])
    # tokens are reported by every node that called the LLM (data.tokens_in / data.tokens_out)
    tin = sum(int(t.get("data", {}).get("tokens_in", 0)) for t in trace)
    tout = sum(int(t.get("data", {}).get("tokens_out", 0)) for t in trace)
    calls = sum(1 for t in trace if "tokens_in" in t.get("data", {}))
    return _result(state.get("response", ""), state.get("retrieved_documents", []), tin, tout, latency,
                   retries=state.get("retry_count", 0), trace=trace, route=state.get("route", ""), llm_calls=calls)


SYSTEMS = {"llm": run_llm_only, "rag": run_rag, "agentic_rag": run_agentic_rag}

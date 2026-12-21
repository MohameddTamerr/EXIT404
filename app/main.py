"""EXIT404 FastAPI backend.

Run:   uvicorn app.main:app --reload --port 8000
Docs:  http://localhost:8000/docs     UI: http://localhost:8000/
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

try:  # load .env if python-dotenv is installed (optional)
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from backend.retrieval.notebook_retriever import NotebookRetriever
from benchmark.run_benchmark import RESULTS_DIR, run_benchmark

from .first_person import first_person_router
from .leaderboard import leaderboard
from .room_rag import active_mode_info
from .rooms_service import RoomsService
from .schemas import (APIResponse, BenchmarkRunRequest, CreateSessionRequest, DecisionRequest, GameActRequest,
                      GameAskRequest, GameHintRequest, NotebookSearchRequest, QueryRequest)
from .service import AppService, SessionNotFound
from .stats import telemetry

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="EXIT404 API", version="0.1.0",
              description="Agentic RAG escape-room game — application layer (Member 5)")
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
                   allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

service = AppService()
rooms = RoomsService(service.c)
app.include_router(first_person_router(service.c, rooms))
notebook_retriever = NotebookRetriever()
_bench = {"status": "idle", "progress": 0, "total": 0, "error": None}


@app.exception_handler(SessionNotFound)
async def _session_not_found(_, exc):
    return JSONResponse(status_code=404, content={"detail": f"Session {exc} not found"})


# ---------------- pages ----------------
@app.get("/console", include_in_schema=False)
def console():
    """Developer console: raw agent monitor on the mock server-room game + Chart.js dashboard."""
    return FileResponse(STATIC_DIR / "console.html")


# ---------------- game front end bridge (used by app/static/ext.js) ----------------
@app.get("/api/health")
def api_health():
    m = active_mode_info()
    return {"ok": True, "backend": "exit404-fastapi", "model": m["model"],
            "mode": m["mode"], "mode_label": m["label"], "offline": m["offline"],
            "components": service.c.sources, "public_url": os.getenv("PUBLIC_URL") or None}


@app.post("/api/ask")
async def api_ask(body: GameAskRequest):
    return await run_in_threadpool(rooms.ask, body.question, body.room, [o.model_dump() for o in body.opened],
                                   body.session_id, body.mode)


@app.post("/api/hint")
def api_hint(body: GameHintRequest):
    return rooms.hint(body.session_id, body.room_id, body.level)


@app.get("/api/state/{session_id}/{room_id}")
def api_room_state(session_id: str, room_id: str):
    return rooms.get_room_state(session_id, room_id)


@app.get("/api/dev/diagnostics")
def api_dev_diagnostics(request: Request, session_id: str = "anon", room_id: str = "001"):
    expected = os.getenv("EXIT404_DEV_KEY", "exit404-dev")
    provided = request.headers.get("X-EXIT404-DEV-KEY", "")
    if not provided or provided != expected:
        raise HTTPException(status_code=403, detail="Developer diagnostics require a valid X-EXIT404-DEV-KEY header.")
    return rooms.diagnostics(session_id, room_id)


@app.post("/api/act")
def api_act(body: GameActRequest):
    return rooms.act(body.session_id, body.room_id, body.object_id, body.action, body.value, body.decision)


@app.get("/api/notebooks/collections")
def notebook_collections():
    return {"collections": notebook_retriever.collections()}


@app.get("/api/notebooks/scopes")
def notebook_scopes(dataset: str, q: str = ""):
    if len(q) > 160:
        raise HTTPException(422, "Scope filter must be 160 characters or fewer.")
    try:
        scopes = notebook_retriever.scopes(dataset, query=q, limit=20)
    except FileNotFoundError:
        raise HTTPException(503, "Run notebooks 05 and 06 to generate the required data.") from None
    except ValueError:
        raise HTTPException(422, "Unknown notebook dataset.") from None
    return {"dataset": dataset, "scopes": scopes}


@app.post("/api/notebooks/search")
def notebook_search(body: NotebookSearchRequest):
    try:
        documents = notebook_retriever.search(dataset=body.dataset, scope_id=body.scope_id,
                                             query=body.query, top_k=body.top_k, ranker=body.ranker)
    except FileNotFoundError:
        raise HTTPException(503, "Run notebooks 05 and 06 to generate the required data.") from None
    except LookupError:
        raise HTTPException(404, "Scope not found in this dataset.") from None
    except (ValueError, RuntimeError) as exc:
        message = str(exc) if isinstance(exc, RuntimeError) else "Use a valid dataset, scope, question and ranker."
        raise HTTPException(422 if isinstance(exc, ValueError) else 503, message) from None
    return {"dataset": body.dataset, "scope_id": body.scope_id, "ranker": body.ranker, "documents": documents}


@app.get("/api/stats")
def api_stats():
    return rooms.stats()


# ---------------- finishing leaderboard ----------------
@app.post("/api/runs")
async def api_run(request: Request):
    """Record a finished run: name, device id, total seconds, rooms cleared."""
    try:
        payload = await request.json()
    except Exception:
        payload = None
    if not isinstance(payload, dict):
        return JSONResponse(status_code=400, content={"ok": False, "detail": "Unreadable run payload."})
    run = await run_in_threadpool(leaderboard.record, payload)
    return {"ok": True, "run": run, **leaderboard.status()}


@app.get("/api/leaderboard")
def api_leaderboard(limit: int = 50):
    return {"runs": leaderboard.top(limit), **leaderboard.status()}


@app.get("/leaderboard", include_in_schema=False)
def leaderboard_page():
    """Ranking page: fastest finishing runs first."""
    return FileResponse(STATIC_DIR / "leaderboard.html")


@app.get("/health")
def health():
    return {"status": "ok", "components": service.c.sources, "llm_model": getattr(service.c.llm, "name", "?")}


# ---------------- game sessions ----------------
@app.post("/sessions")
def create_session(body: CreateSessionRequest):
    return service.create_session(body.room_id)


@app.get("/sessions/{session_id}/state")
def game_state(session_id: str):
    return service.get_game_state(session_id)


@app.get("/sessions/{session_id}/history")
def history(session_id: str):
    return service.get_history(session_id)


# ---------------- agent ----------------
@app.post("/query", response_model=APIResponse, response_model_exclude_none=False)
async def query(body: QueryRequest):
    service._session(body.session_id)
    return await run_in_threadpool(service.handle_query, body.session_id, body.query)


@app.post("/query/stream")
async def query_stream(body: QueryRequest):
    """Server-Sent Events: node_start / node_end per LangGraph node, then final. Feeds the Agent Monitor."""
    service._session(body.session_id)
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def emit(event: dict):
        loop.call_soon_threadsafe(queue.put_nowait, event)

    async def runner():
        try:
            result = await run_in_threadpool(service.handle_query, body.session_id, body.query, emit)
            await queue.put({"type": "final", "data": result})
        except Exception as e:  # surface errors to the UI instead of hanging the stream
            await queue.put({"type": "error", "detail": str(e)})

    task = asyncio.create_task(runner())

    async def events():
        while True:
            ev = await queue.get()
            yield f"data: {json.dumps(ev, default=str)}\n\n"
            if ev["type"] in ("final", "error"):
                break
        await task

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------------- HITL ----------------
@app.post("/decision")
def decision(body: DecisionRequest):
    try:
        return service.handle_decision(body.session_id, body.decision, body.feedback)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))


# ---------------- benchmark ----------------
@app.get("/benchmark/summary")
def benchmark_summary():
    path = RESULTS_DIR / "benchmark_summary.json"
    if not path.exists():
        return {"meta": None, "summary": [], "status": _bench}
    return {**json.loads(path.read_text()), "status": _bench}


@app.post("/benchmark/run")
def benchmark_run(body: BenchmarkRunRequest):
    if _bench["status"] == "running":
        raise HTTPException(status_code=409, detail="Benchmark already running")

    def job():
        _bench.update(status="running", progress=0, error=None)
        try:
            run_benchmark(body.systems, body.runs, components=service.c,
                          progress=lambda d, t: _bench.update(progress=d, total=t))
            _bench["status"] = "done"
        except Exception as e:
            _bench.update(status="error", error=str(e))

    threading.Thread(target=job, daemon=True).start()
    return {"started": True}


@app.get("/benchmark/runs.csv")
def benchmark_csv():
    path = RESULTS_DIR / "benchmark_runs.csv"
    if not path.exists():
        raise HTTPException(404, "Run the benchmark first")
    return FileResponse(path, media_type="text/csv", filename="benchmark_runs.csv")


# ---------------- QR access ----------------
@app.get("/qr")
def qr(request: Request, url: Optional[str] = None):
    """PNG QR code that opens the game on a phone. Uses PUBLIC_URL (e.g. your tunnel / deploy URL) if set."""
    import qrcode

    target = url or os.getenv("PUBLIC_URL") or str(request.base_url)
    buf = io.BytesIO()
    qrcode.make(target, box_size=8, border=2).save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png", headers={"X-QR-Target": target})


@app.get("/qr/target")
def qr_target(request: Request):
    return {"url": os.getenv("PUBLIC_URL") or str(request.base_url)}


# ---------------- player telemetry (fair build) ----------------
@app.post("/api/telemetry")
async def api_telemetry(request: Request):
    try:
        payload = await request.json()
    except Exception:
        return {"ok": False, "detail": "Unreadable telemetry payload."}
    if isinstance(payload, dict):
        telemetry.record(payload)
    return {"ok": True}


@app.get("/api/first-person/stats")
def first_person_stats():
    return telemetry.summary()


@app.get("/stats", include_in_schema=False)
def stats_page():
    return FileResponse(STATIC_DIR / "stats.html")


# The game front end (index.html, style.css, app.js, rooms.json, ...) is served from "/".
# Mounted LAST so every API route above wins. app/data/ (solutions) is NOT under static/.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="game")

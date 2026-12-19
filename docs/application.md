# EXIT404 — Application & Benchmarking (Member 5: Marwan)

## What's here

```
app/
  static/             THE GAME (team design) + Member-5 additions
    index.html, style.css, app.js     original design engine (3 bug fixes, see below)
    rooms.json        PUBLIC rooms: codes replaced by salted hashes (generated, don't edit)
    ext.js, ext.css   backend link, HITL, live run monitor, evidence board, case report, QR, best times
    vendor/qrcode.js  QR generator (MIT)
    console.html      developer console: raw agent monitor + Chart.js dashboard (/console)
  data/solutions.json PRIVATE codes, read only by the server (generated, never served)
  rooms_service.py    /api/ask (gated agent run + code redaction), /api/act (server-side code check), /api/stats
  schemas.py          Pydantic models = docs/interfaces.md
  mock_components.py  mocks of retriever / evaluator / game engine / agent / LLM
  adapters.py         swap mocks for real components via env vars
  service.py, main.py interfaces-compliant API (/sessions, /query, /decision) + benchmark endpoints
data/rooms.source.json  AUTHORED rooms (with codes) — edit this one, then run tools/split_solutions.py
tools/split_solutions.py
benchmark/, notebooks/13_*, notebooks/14_*, tests/, Dockerfile
```

### Editing rooms

```bash
# edit data/rooms.source.json, then:
python tools/split_solutions.py     # writes app/static/rooms.json (hashed) + app/data/solutions.json
```

### Two ways the game runs

| | Static host (Netlify / GitHub Pages: upload `app/static/`) | FastAPI (`uvicorn app.main:app`) |
|---|---|---|
| Agent answers | recorded answers from opened clues | **live agent pipeline** on opened clues |
| Agent monitor | recorded walkthrough | **LIVE RUN**: real nodes, ms, tokens, retries, scores |
| Code check | salted SHA-256 hash in the browser | **server only** (`/api/act`), 25 wrong tries max |
| HITL | works (local) | works + logged (approval rate in `/api/stats`) |
| Case report | needs `results/benchmark_summary.json` copied next to index.html | reads `/benchmark/summary`, can re-run |

### Fixes made to the original design

1. Every playable room used `id="exit"` → only room 001's exit worked; **rooms 002/003 could not be cleared**. Now one exit per room.
2. Room 001's exit could light up while you were in another room (same cause).
3. Corridor dossier showed the last-entered room's "Opened x/y" on every door.
4. Safe codes were in the browser's `rooms.json` and the agent stated the code once two clues were open → codes moved server-side; agent now says the chain is complete and lets the player derive it.
5. Corkboard "pins" were fixed-size white discs that showed as white blobs (worst on phones).
6. Phone header was cramped (label wrapped to 3 lines); BACK/timer unreadable on light rooms (007).

## Run locally

```bash
pip install -r requirements-app.txt
pytest -q tests/test_app.py
python -m benchmark.run_benchmark --runs 3
uvicorn app.main:app --reload --port 8000     # game: http://localhost:8000  console: /console  API docs: /docs
```

## API

Open **Agent → Notebook data** in a room to search the generated datasets. Run
notebook 05 to generate the processed data and notebook 06 to generate MuSiQue’s
SQLite lookup. The app looks in `data/processed` by default. Set
`EXIT404_DATA_DIR` to use a different local directory. Restart the server after
rebuilding the data to refresh the cached scope lists.

Notebook Data returns ranked evidence from the selected real scope with BM25.
EscapeBench shows scene descriptions, AgentEscapeBench shows visible nodes,
and MuSiQue shows question-scoped paragraphs. The game’s regular Ask panel
continues to use the authored room’s opened clues. The benchmark of retrieval
quality is in notebook 13 and its interpretation is in notebook 14.

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | the game |
| GET | `/api/health` | game ↔ backend handshake: model, components, `public_url` |
| POST | `/api/ask` `{question, room, opened[], session_id}` | agent run on the OPENED clues only → answer + execution_trace + evaluation + latency + tokens |
| POST | `/api/act` `{room_id, object_id, action, value, decision}` | HITL / keypad: server checks the code, logs approve/reject |
| GET | `/api/stats` | live usage: runs, p50/p95 latency, tokens, HITL approval rate, code attempts |
| GET | `/api/notebooks/collections` | dataset availability |
| GET | `/api/notebooks/scopes?dataset=musique&q=...` | find questions or scenarios |
| POST | `/api/notebooks/search` | ranked evidence for `{dataset, scope_id, query, top_k}` |
| GET | `/health` | status + which components are mock/real |
| POST | `/sessions` `{room_id}` | start a game → `session_id`, `game_state` |
| GET | `/sessions/{id}/state` | current Game State |
| GET | `/sessions/{id}/history` | all turns |
| POST | `/query` `{session_id, query}` | run the agent → **API Response** (interfaces.md §5) |
| POST | `/query/stream` | same, as Server-Sent Events (`node_start`, `node_end`, `final`) for the Agent Monitor |
| POST | `/decision` `{session_id, decision: approved\|rejected, feedback?}` | HITL approve / reject the proposed action |
| GET | `/benchmark/summary` | latest benchmark results (dashboard) |
| POST | `/benchmark/run` `{runs, systems}` | run benchmark in background |
| GET | `/benchmark/runs.csv` | raw results |
| GET | `/qr` | QR PNG pointing to `PUBLIC_URL` (or current host) |

## Plugging in teammates' components

Set in `.env` (format `module.path:ClassName`). Empty = mock.

```
EXIT404_RETRIEVER=     # Mohamed: .retrieve(query, room_id, top_k=3) -> list[dict]
EXIT404_EVALUATOR=     # Menna:   .evaluate(query, documents, response=None) -> dict
EXIT404_GAME_ENGINE=   # Ramy:    .new_session(sid, room_id) .get_state(sid) .parse_action(text) .apply_action(sid, action)
EXIT404_AGENT=         # Farida:  .run(agent_state, emit=None) -> agent_state   (class gets retriever, evaluator, llm, game_engine)
EXIT404_LLM=mock       # or "openai" (any OpenAI-compatible API — Gemini too, see below)
LLM_API_KEY=
LLM_BASE_URL=          # Groq: https://api.groq.com/openai/v1 · Gemini: https://generativelanguage.googleapis.com/v1beta/openai/ · empty = OpenAI
LLM_MODEL=
PUBLIC_URL=            # deployed / tunnel URL, used by the QR code
```

### Proposed additions to discuss with the team (not yet in interfaces.md)

1. **`execution_trace` entry format** (the Agent Monitor and notebook 14 read it):
   `{"step": int, "node": str, "status": str, "timestamp": iso str, "duration_ms": float, "summary": str, "data": dict}`
   Nodes that call the LLM put `data.tokens_in` / `data.tokens_out` → this is how token usage is measured.
2. **`emit` callback** in the agent's `run()` so the UI can show nodes live (with LangGraph: call `emit` inside each node, or iterate `graph.stream(...)`).
3. **`human_decision` values**: `"approved"` / `"rejected"`.
4. **`proposed_action` shape**: `{"type": str, "target": str, "value": str | None}`.

## Run the app from Google Colab (demo / phone access)

```python
!git clone -b feature/application-benchmark https://github.com/<ORG>/EXIT404.git /content/EXIT404
%cd /content/EXIT404
!pip install -q -r requirements-app.txt
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared && chmod +x cloudflared
import subprocess, time, re
subprocess.Popen("uvicorn app.main:app --host 0.0.0.0 --port 8000 > server.log 2>&1", shell=True)
tunnel = subprocess.Popen("./cloudflared tunnel --url http://localhost:8000 > tunnel.log 2>&1", shell=True)
time.sleep(8)
print(re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open("tunnel.log").read()).group(0))
```
Open the printed URL → click **📱 QR** → scan with a phone. The QR uses the URL you opened the page from.
The tunnel dies when the Colab runtime stops — fine for a demo, not for final hosting.

## Deploy (permanent)

Any Docker host works (Render, Railway, Hugging Face Spaces – Docker SDK):

```bash
docker build -t exit404 .
docker run -p 8000:8000 --env-file .env exit404
```
On the host, set the same env vars as `.env` (never commit `.env`) and `PUBLIC_URL` to the public address.
Note: sessions are kept in memory → run a single instance/worker.

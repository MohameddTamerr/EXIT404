"""Player telemetry for the fair build.

Records what real players do: attempts per room, time to solve, the clue opened
last before a solve, and give-ups. The free host has an ephemeral filesystem, so
every event is also appended to a JSONL mirror and, when ``EXIT404_STATS_REMOTE``
is set, the aggregate is pushed to that endpoint.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path

DATA_DIR = Path(os.getenv("EXIT404_DATA_DIR", Path(__file__).parent / "data"))
LOG_PATH = DATA_DIR / "telemetry.jsonl"
REMOTE_URL = os.getenv("EXIT404_STATS_REMOTE", "").strip()
DATABASE_URL = os.getenv("EXIT404_DATABASE_URL", "").strip()
MAX_LOG_LINES = 4000

SCHEMA = """
CREATE TABLE IF NOT EXISTS telemetry_events (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    event TEXT NOT NULL,
    room TEXT NOT NULL,
    seconds DOUBLE PRECISION,
    payload JSONB NOT NULL
)
"""

INSERT = ("INSERT INTO telemetry_events (event, room, seconds, payload) "
          "VALUES (%s, %s, %s, %s::jsonb)")


def _room() -> dict:
    return {
        "starts": 0,
        "solves": 0,
        "giveups": 0,
        "attempts": 0,
        "times": [],
        "last_clue": Counter(),
        "codes": Counter(),
        "tries": [],
    }


class Telemetry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rooms: dict[str, dict] = {}
        self._events = 0
        self._since_push = 0
        self._last_push = 0.0
        self._db = None
        self._db_ready = False
        self._retry_after = 0.0
        if DATABASE_URL:
            self._db_ready = self._open_database()
        if not self._db_ready:
            self._load()

    # ---------------------------------------------------------------- ingest
    def _room_state(self, room_id: str) -> dict:
        return self._rooms.setdefault(room_id, _room())

    def record(self, payload: dict) -> None:
        event = str(payload.get("event") or "")[:24]
        room_id = str(payload.get("room") or "")[:8]
        if not event or not room_id:
            return
        seconds = payload.get("seconds")
        try:
            seconds = max(0.0, min(86400.0, float(seconds)))
        except (TypeError, ValueError):
            seconds = None
        with self._lock:
            self._apply(payload, event, room_id, seconds)
            self._events += 1
            self._append(payload)
            self._store(payload, event, room_id, seconds)
            self._since_push += 1
        if REMOTE_URL and (self._since_push >= 12 or time.time() - self._last_push > 25):
            self._push()

    def _apply(self, payload: dict, event: str, room_id: str, seconds: float | None) -> None:
        room = self._room_state(room_id)
        if event == "room_start":
            room["starts"] += 1
            room.pop("_pending_clue", None)
        elif event == "clue":
            clue = str(payload.get("object") or "")[:8]
            if clue:
                room["last_clue"][clue] += 1
                room["_last_opened"] = clue
        elif event == "attempt":
            room["attempts"] += 1
        elif event == "solve":
            room["solves"] += 1
            if seconds is not None:
                room["times"].append(round(seconds, 1))
                room["tries"].append(int(payload.get("tries") or 0))
            code = str(payload.get("code") or "")[:32]
            if code:
                room["codes"][code] += 1
            room["_last_opened"] = ""
        elif event == "giveup":
            room["giveups"] += 1
        elif event == "exit":
            room["_exits"] = room.get("_exits", 0) + 1

    # ------------------------------------------------------------- database
    def _connect(self) -> bool:
        """Open the connection and make sure the table exists. Never replays."""
        if time.time() < self._retry_after:
            return False
        try:
            import psycopg2  # imported here so a host without it still boots
        except Exception:
            return False
        try:
            self._db = psycopg2.connect(DATABASE_URL, connect_timeout=6)
            self._db.autocommit = True
            with self._db.cursor() as cursor:
                cursor.execute(SCHEMA)
            self._db_ready = True
            return True
        except Exception:
            self._db = None
            self._db_ready = False
            # A wrong or unreachable DSN must not stall every event: back off briefly.
            self._retry_after = time.time() + 30
            return False

    def _open_database(self) -> bool:
        """Startup only: connect, then replay what is already stored."""
        if not self._connect():
            return False
        try:
            with self._db.cursor() as cursor:
                cursor.execute("SELECT payload FROM telemetry_events ORDER BY id")
                rows = cursor.fetchall()
        except Exception:
            # Keep the connection for new events even if the replay read failed.
            return True
        for (payload,) in rows:
            if not isinstance(payload, dict):
                continue
            event = str(payload.get("event") or "")[:24]
            room_id = str(payload.get("room") or "")[:8]
            if not event or not room_id:
                continue
            seconds = payload.get("seconds")
            try:
                seconds = max(0.0, min(86400.0, float(seconds)))
            except (TypeError, ValueError):
                seconds = None
            with self._lock:
                self._apply(payload, event, room_id, seconds)
                self._events += 1
        return True

    def _store(self, payload: dict, event: str, room_id: str, seconds: float | None) -> None:
        if not DATABASE_URL:
            return
        for _ in range(2):
            if self._db is None and not self._connect():
                return
            try:
                with self._db.cursor() as cursor:
                    cursor.execute(INSERT, (event, room_id, seconds, json.dumps(payload)))
                return
            except Exception:
                # Neon's free compute sleeps after five idle minutes and drops the
                # socket, so reconnect once and retry before losing the event.
                try:
                    self._db.close()
                except Exception:
                    pass
                self._db = None
                self._db_ready = False

    def _append(self, payload: dict) -> None:
        try:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"at": round(time.time(), 1), **payload}) + "\n")
        except OSError:
            pass

    def _load(self) -> None:
        if not LOG_PATH.is_file():
            return
        try:
            lines = LOG_PATH.read_text(encoding="utf-8").splitlines()[-MAX_LOG_LINES:]
        except OSError:
            return
        for line in lines:
            try:
                payload = json.loads(line)
            except ValueError:
                continue
            payload.pop("at", None)
            event = str(payload.get("event") or "")[:24]
            room_id = str(payload.get("room") or "")[:8]
            if not event or not room_id:
                continue
            seconds = payload.get("seconds")
            try:
                seconds = max(0.0, min(86400.0, float(seconds)))
            except (TypeError, ValueError):
                seconds = None
            self._apply(payload, event, room_id, seconds)

    # ---------------------------------------------------------------- output
    def summary(self) -> dict:
        with self._lock:
            rooms = []
            for room_id in sorted(self._rooms):
                room = self._rooms[room_id]
                times = sorted(room["times"])
                median = times[len(times) // 2] if times else None
                last = room.get("_last_opened") or (room["last_clue"].most_common(1)[0][0] if room["last_clue"] else "")
                rooms.append({
                    "room": room_id,
                    "starts": room["starts"],
                    "solves": room["solves"],
                    "giveups": room["giveups"],
                    "attempts": room["attempts"],
                    "median_seconds": median,
                    "best_seconds": times[0] if times else None,
                    "last_clue": last,
                    "clue_counts": dict(room["last_clue"]),
                    "codes": dict(room["codes"]),
                })
            totals = {
                "starts": sum(room["starts"] for room in self._rooms.values()),
                "solves": sum(room["solves"] for room in self._rooms.values()),
                "giveups": sum(room["giveups"] for room in self._rooms.values()),
                "attempts": sum(room["attempts"] for room in self._rooms.values()),
                "events": self._events,
            }
            totals["solve_rate"] = round(totals["solves"] / totals["starts"], 3) if totals["starts"] else None
            return {"totals": totals, "rooms": rooms, "remote": bool(REMOTE_URL),
                    "database": bool(self._db_ready)}

    def _push(self) -> None:
        snapshot = json.dumps(self.summary(), separators=(",", ":"))
        self._last_push = time.time()
        self._since_push = 0

        def send() -> None:
            try:
                request = urllib.request.Request(
                    REMOTE_URL, data=snapshot.encode("utf-8"), method="PUT",
                    headers={"Content-Type": "application/json", "User-Agent": "exit404-telemetry/1"},
                )
                urllib.request.urlopen(request, timeout=8).read()
            except Exception:
                pass

        threading.Thread(target=send, daemon=True).start()


telemetry = Telemetry()

"""Finishing leaderboard for EXIT404.

A run is recorded once a player finishes: their name, a device id generated on
the device (a browser cannot read a MAC address), how many rooms they cleared
and the total seconds the run took. The free host has an ephemeral filesystem,
so the same pattern as ``stats.py`` applies: Postgres when
``EXIT404_DATABASE_URL`` is set, a JSONL mirror on disk otherwise, and an
in-memory list that always answers.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

DATA_DIR = Path(os.getenv("EXIT404_DATA_DIR", Path(__file__).parent / "data"))
LOG_PATH = DATA_DIR / "runs.jsonl"
DATABASE_URL = os.getenv("EXIT404_DATABASE_URL", "").strip()
MAX_KEEP = 5000
NAME_MAX = 24

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    name TEXT NOT NULL,
    device_id TEXT NOT NULL,
    total_seconds INTEGER NOT NULL,
    rooms_cleared INTEGER NOT NULL
)
"""

INSERT = ("INSERT INTO runs (name, device_id, total_seconds, rooms_cleared) "
          "VALUES (%s, %s, %s, %s)")

SELECT_TOP = ("SELECT name, device_id, total_seconds, rooms_cleared, created_at "
              "FROM runs WHERE rooms_cleared >= 8 AND total_seconds >= 60 "
              "ORDER BY total_seconds ASC, created_at ASC LIMIT %s")


def _clean_name(value: object) -> str:
    name = " ".join(str(value or "").split())
    return name[:NAME_MAX]


def _clean_int(value: object, low: int, high: int) -> int:
    try:
        number = int(float(value))  # noqa: S307 - bounded immediately below
    except (TypeError, ValueError):
        return low
    return max(low, min(high, number))


class Leaderboard:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: list[dict] = []
        self._db = None
        self._retry_after = 0.0
        if DATABASE_URL:
            self._open_database()
        else:
            self._load()

    # ---------------------------------------------------------------- write
    def record(self, payload: dict) -> dict:
        run = {
            "name": _clean_name(payload.get("name")) or "Anonymous",
            "device_id": str(payload.get("device_id") or "")[:64] or "unknown",
            "total_seconds": _clean_int(payload.get("total_seconds"), 0, 86400),
            "rooms_cleared": _clean_int(payload.get("rooms_cleared"), 0, 8),
            "at": round(time.time(), 1),
        }
        with self._lock:
            self._runs.append(run)
            del self._runs[:-MAX_KEEP]
            self._append(run)
            self._store(run)
        return run

    # ----------------------------------------------------------------- read
    def top(self, limit: int = 50) -> list[dict]:
        limit = max(1, min(200, limit))
        if self._db is not None:
            rows = self._select_db(limit)
            if rows is not None:
                return self._decorate(rows)
        with self._lock:
            # Only a finished campaign is ranked, and nothing under a minute can be one.
            ranked = [r for r in self._runs if int(r.get("rooms_cleared") or 0) >= 8 and int(r.get("total_seconds") or 0) >= 60]
            rows = sorted(ranked, key=lambda r: (r["total_seconds"], r["at"]))[:limit]
        return self._decorate([dict(row) for row in rows])

    def status(self) -> dict:
        return {
            "database": self._db is not None,
            "stored": len(self._runs),
        }

    @staticmethod
    def _decorate(rows: list[dict]) -> list[dict]:
        out = []
        for index, row in enumerate(rows, start=1):
            out.append({
                "rank": index,
                "name": row.get("name") or "Anonymous",
                "total_seconds": int(row.get("total_seconds") or 0),
                "rooms_cleared": int(row.get("rooms_cleared") or 0),
            })
        return out

    # ------------------------------------------------------------- database
    def _connect(self) -> bool:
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
            return True
        except Exception:
            self._db = None
            self._retry_after = time.time() + 30
            return False

    def _open_database(self) -> bool:
        if not self._connect():
            self._load()
            return False
        try:
            with self._db.cursor() as cursor:
                cursor.execute(SELECT_TOP, (MAX_KEEP,))
                for name, device_id, seconds, rooms_cleared, created in cursor.fetchall():
                    self._runs.append({
                        "name": name,
                        "device_id": device_id,
                        "total_seconds": int(seconds or 0),
                        "rooms_cleared": int(rooms_cleared or 0),
                        "at": created.timestamp() if hasattr(created, "timestamp") else time.time(),
                    })
        except Exception:
            pass
        return True

    def _select_db(self, limit: int) -> list[dict] | None:
        for _ in range(2):
            if self._db is None and not self._connect():
                return None
            try:
                with self._db.cursor() as cursor:
                    cursor.execute(SELECT_TOP, (limit,))
                    return [{"name": n, "device_id": d, "total_seconds": int(s or 0), "rooms_cleared": int(c or 0)}
                            for n, d, s, c, _created in cursor.fetchall()]
            except Exception:
                try:
                    self._db.close()
                except Exception:
                    pass
                self._db = None
        return None

    def _store(self, run: dict) -> None:
        if not DATABASE_URL:
            return
        for _ in range(2):
            if self._db is None and not self._connect():
                return
            try:
                with self._db.cursor() as cursor:
                    cursor.execute(INSERT, (run["name"], run["device_id"], run["total_seconds"], run["rooms_cleared"]))
                return
            except Exception:
                # Neon's free compute sleeps and drops the socket: reconnect once.
                try:
                    self._db.close()
                except Exception:
                    pass
                self._db = None

    def _append(self, run: dict) -> None:
        try:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(run) + "\n")
        except OSError:
            pass

    def _load(self) -> None:
        if not LOG_PATH.is_file():
            return
        try:
            lines = LOG_PATH.read_text(encoding="utf-8").splitlines()[-MAX_KEEP:]
        except OSError:
            return
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                self._runs.append(row)


leaderboard = Leaderboard()

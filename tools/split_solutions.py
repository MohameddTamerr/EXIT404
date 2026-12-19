"""Split the authored rooms file into a PUBLIC file (browser) and a PRIVATE solutions file (server).

Why: interfaces.md says reference solutions must never reach the player-facing side.
The original design kept every safe code in rooms.json, which the browser downloads,
so anyone could read the answers in DevTools.

    data/rooms.source.json   <- edit THIS (has the codes)
    app/static/rooms.json    <- generated: codes replaced by salted SHA-256 hashes
    app/data/solutions.json  <- generated: codes, read only by the FastAPI server

Run after every room edit:
    python tools/split_solutions.py
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "rooms.source.json"
PUBLIC = ROOT / "app" / "static" / "rooms.json"
PRIVATE = ROOT / "app" / "data" / "solutions.json"


def code_hash(room_id: str, obj_id: str, code: str) -> str:
    """Must match codeHash() in app/static/ext.js."""
    return hashlib.sha256(f"exit404:{room_id}:{obj_id}:{code}".encode()).hexdigest()


def main() -> None:
    src = json.loads(SRC.read_text(encoding="utf-8"))
    public = copy.deepcopy(src)
    solutions: dict[str, dict] = {}
    for room in public["rooms"]:
        rid = room["id"]
        for obj in room.get("objects", []):
            if "code" in obj:
                code = str(obj.pop("code"))
                obj["codeHash"] = code_hash(rid, obj["id"], code)
                solutions.setdefault(rid, {"objects": {}})["objects"][obj["id"]] = code
        if room.get("code") and "value" in room["code"]:
            solutions.setdefault(rid, {"objects": {}})["room_code"] = str(room["code"].pop("value"))
    text = json.dumps(public, ensure_ascii=False)
    for rid, sol in solutions.items():  # paranoia: no plain code may survive in the public file
        for c in list(sol["objects"].values()) + [sol.get("room_code", "")]:
            if c and f'"{c}"' in text:
                sys.exit(f"Refusing to write: code {c} of room {rid} still appears in the public file")
    PUBLIC.write_text(json.dumps(public, ensure_ascii=False, indent=1), encoding="utf-8")
    PRIVATE.parent.mkdir(parents=True, exist_ok=True)
    PRIVATE.write_text(json.dumps(solutions, indent=1), encoding="utf-8")
    print(f"public  -> {PUBLIC.relative_to(ROOT)}  ({len(public['rooms'])} rooms, codes hashed)")
    print(f"private -> {PRIVATE.relative_to(ROOT)}  ({len(solutions)} rooms with solutions)")


if __name__ == "__main__":
    main()

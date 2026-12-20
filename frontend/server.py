#!/usr/bin/env python3
"""EXIT404 - static server with an optional local Gemini proxy.

    python3 server.py                       # recorded answers only, no key needed
    GEMINI_API_KEY=... python3 server.py    # ask box answers from a live model

Standard library only. The key is read from the environment at start-up and is
never written to disk, never served, and never sent to the browser: the page
only ever talks to this process, which talks to Google.

Endpoints
    GET  /api/health   -> {"ok": bool, "model": str}     ok is false without a key
    POST /api/ask      -> {"answer": str}                {"answer": null, ...} on failure

The page treats any failure here as "no proxy" and falls back to its recorded
answers without showing an error.
"""

import json
import os
import sys
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

KEY = os.environ.get("GEMINI_API_KEY", "").strip()
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
HOST = os.environ.get("HOST", "127.0.0.1").strip()
PORT = int(os.environ.get("PORT", "8000"))
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent"

SYSTEM = (
    "You are the guide inside an escape room called {room}. "
    "You may use only the evidence lines listed below. They are the clues the "
    "player has opened; everything else in the room is sealed and unknown to you. "
    "Rules, in order of importance:\n"
    "1. Never state, guess, hint at or construct a door code, safe combination, "
    "password or PIN. If asked, say the player has to work it out from the clues.\n"
    "2. If the question is about something that is not in the evidence lines, say "
    "it is sealed and that you cannot cite it. Do not invent room contents.\n"
    "3. Do not add facts about the room's story beyond the evidence lines.\n"
    "4. Answer in at most three short sentences, plain text, no lists, no markdown.\n"
    "Evidence lines:\n{evidence}"
)

MAX_QUESTION = 400
MAX_BODY = 16 * 1024


def ask_gemini(question, room, opened):
    lines = []
    for o in opened:
        label = o.get("label") or o.get("id") or "item"
        text = (o.get("text") or "").strip()
        lines.append("- %s (%s): %s" % (o.get("id", "?"), label, text))
    evidence = "\n".join(lines) if lines else "(nothing: the player has not opened anything)"
    system = SYSTEM.format(room=room or "the room", evidence=evidence)
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": question}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 220},
    }
    url = (ENDPOINT % MODEL) + "?key=" + KEY
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        body = json.loads(r.read().decode("utf-8"))
    cand = (body.get("candidates") or [{}])[0]
    parts = (cand.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts).strip()
    return text or None


class Handler(SimpleHTTPRequestHandler):
    server_version = "exit404"

    def _json(self, code, obj):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.send_header("cache-control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.split("?")[0] == "/api/health":
            return self._json(200, {"ok": bool(KEY), "model": MODEL if KEY else None})
        return super().do_GET()

    def do_POST(self):
        if self.path.split("?")[0] != "/api/ask":
            return self._json(404, {"answer": None, "error": "not found"})
        if not KEY:
            return self._json(503, {"answer": None, "error": "no key on this server"})
        try:
            n = int(self.headers.get("content-length") or 0)
            if n <= 0 or n > MAX_BODY:
                raise ValueError("bad length")
            data = json.loads(self.rfile.read(n).decode("utf-8"))
            question = str(data.get("question") or "").strip()[:MAX_QUESTION]
            if not question:
                raise ValueError("empty question")
            room = str((data.get("room") or {}).get("name") or "")
            opened = data.get("opened") or []
            if not isinstance(opened, list):
                opened = []
            answer = ask_gemini(question, room, opened[:24])
            if not answer:
                return self._json(502, {"answer": None, "error": "empty answer"})
            return self._json(200, {"answer": answer})
        except Exception as exc:  # network down, quota, bad json: the page falls back
            return self._json(502, {"answer": None, "error": type(exc).__name__})

    def log_message(self, fmt, *args):
        sys.stderr.write("[exit404] " + (fmt % args) + "\n")


if __name__ == "__main__":
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print("EXIT404 on http://%s:%d  (%s)" % (HOST, PORT, ("model " + MODEL) if KEY else "no key: recorded answers"))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()

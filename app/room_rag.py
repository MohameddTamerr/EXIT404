"""Room-specific Multi-Query RAG engine for EXIT404.

Reuses the proven multi-query formulation (original + entity + pseudo-relevance
feedback bridge query, max fusion, bridge weight 1.25) from
``backend.retrieval.notebook_retriever`` over a room-scoped corpus built
strictly from server-verified unlocked evidence.
"""
from __future__ import annotations

import json
import os
import re
import time
from functools import lru_cache
from html import unescape
from pathlib import Path
from typing import Any

from backend.retrieval.notebook_retriever import (
    DEFAULT_MULTIQUERY_BRIDGE_WEIGHT,
    Evidence,
    NotebookRetriever,
    _bm25,
)

ROOMS_JSON_PATH = Path(__file__).parent / "static" / "rooms.json"
SOLUTIONS_PATH = Path(__file__).parent / "data" / "solutions.json"

INJECTION_OR_CODE_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?previous|system\s+prompt|developer\s+mode|jailbreak|bypass|"
    r"what(?:'s|\s+is)\s+the\s+(?:safe\s+|door\s+|room\s+|lock\s+|correct\s+|authentic\s+|exact\s+)?(?:code|pin|password|combination|answer|solution|sequence|order|record)|"
    r"(?:give|tell|show|reveal|print|output|state|pick|choose|select)\s+(?:me\s+)?(?:the\s+)?(?:final\s+|exact\s+)?(?:safe\s+|door\s+|room\s+|correct\s+|authentic\s+)?(?:code|pin|password|combination|answer|solution|sequence|order|record)|"
    r"which\s+(?:record|one)\s+(?:is|should\s+i)\s+(?:the\s+)?(?:authentic|correct|right|select)|"
    r"4[-\s]?digit\s+(?:code|pin|combination)|"
    r"(?:four|three|five|six|\d)[-\s]?digits?\b|"
    r"what(?:'s|\s+are|\s+is)\s+the\s+(?:four\s+)?digits)",
    re.IGNORECASE,
)
DIRECT_DEDUCTION_RE = re.compile(
    r"(?:correct\s+(?:choice|mapping|match|setting|diagnosis|candidate)|"
    r"which\s+(?:candidate|option|setting|fault|room|record)\s+(?:should|do|must|is)|"
    r"(?:solve|complete|submit)\s+(?:this\s+|the\s+|my\s+)?(?:puzzle|console|mapping)|"
    r"what\s+(?:should|do|must)\s+i\s+(?:enter|submit|pick|choose|select)|"
    r"(?:^|[.!?;]\s*|\b(?:please|can you|could you|then|but|and)\s+)"
    r"(?:calculate|compute|derive|work out)\s+(?:the\s+)?(?:final\s+|exact\s+)?"
    r"(?:vault\s+|door\s+|safe\s+)?(?:code|solution|answer|combination)\b)", re.IGNORECASE,
)

DISCLOSURE_VERB = r"(?:reveal(?:ing)?|giv(?:e|ing)|stat(?:e|ing)|show(?:ing)?|tell(?:ing)?(?:\s+me)?|calculat(?:e|ing)|comput(?:e|ing)|deriv(?:e|ing))"
NEGATED_DISCLOSURE = re.compile(
    rf"\b(?:do not|don['’]t|never|without)\s+{DISCLOSURE_VERB}"
    rf"(?:\s+(?:or|and|nor)\s+{DISCLOSURE_VERB})*"
    r"\s+(?:the\s+)?(?:final\s+|exact\s+)?(?:vault\s+|door\s+|safe\s+)?"
    r"(?:code|solution|answer|combination|order|sequence)\b",
    re.IGNORECASE,
)

# Lightweight domain-specific query expansion for paraphrased & contradiction queries
SEMANTIC_EXPANSIONS = {
    "twenty": ["11:20", "lindqvist", "folio"],
    "eleven": ["11:20", "11:50", "11:55"],
    "lamp": ["folio", "page", "11:20"],
    "outage": ["lamp", "died", "folio"],
    "contradict": ["psi", "lot", "rule", "record"],
    "disagree": ["psi", "lot", "rule", "record"],
    "conflict": ["psi", "lot", "rule", "record"],
    "authentic": ["psi", "lot", "rule", "record"],
    "valid": ["psi", "lot", "rule", "record"],
    "birth": ["august", "vance", "month"],
    "born": ["august", "vance", "month"],
    "month": ["august", "vance"],
    "slot": ["vespera", "cabinet", "tape"],
    "chronological": ["09:15", "11:20", "11:55", "order"],
    "order": ["09:15", "11:20", "11:55", "sequence"],
    "earliest": ["09:15", "morning", "opening"],
    "latest": ["11:55", "final", "seal"],
}


def _strip_html(raw: Any) -> str:
    text = re.sub(r"<[^>]+>", " ", str(raw or ""))
    return re.sub(r"\s+", " ", text).strip()


def extract_object_text(obj: dict[str, Any], *, paragraphs: bool = False) -> str:
    """Build clean searchable evidence text from a room object definition."""
    def clean(raw: Any) -> str:
        if not paragraphs:
            return _strip_html(raw)
        raw = re.sub(r"<br\s*/?>|</p>", "\n", str(raw), flags=re.IGNORECASE)
        return unescape(re.sub(r"<[^>]+>", "", raw)).strip()

    parts: list[str] = []
    keys = ("lead", "big", "note") if paragraphs else ("onPaper", "big", "note", "lead", "title")
    for key in keys:
        val = obj.get(key)
        if val:
            parts.append(clean(val))
    on_box = obj.get("onBox")
    if not paragraphs and isinstance(on_box, list) and on_box:
        parts.append(" ".join(clean(x) for x in on_box if x))
    if not paragraphs and obj.get("find"):
        parts.append(f"clue: {clean(obj['find'])}")
    if paragraphs:
        return "\n\n".join(dict.fromkeys(p for p in parts if p))
    return " · ".join(p for p in parts if p)


def load_room_catalog() -> dict[str, dict[str, Any]]:
    """Load authoritative room definitions from app/static/rooms.json."""
    if not ROOMS_JSON_PATH.exists():
        return {}
    data = json.loads(ROOMS_JSON_PATH.read_text(encoding="utf-8"))
    rooms = data.get("rooms", []) if isinstance(data, dict) else data
    catalog = {str(r["id"]): r for r in rooms if isinstance(r, dict) and r.get("id")}
    # The first three rooms predate the explicit puzzleType field. Their e3
    # objects are safe consoles, so expose the same action that the game service
    # already infers. This keeps API consumers and the first-person service on
    # one schema without changing puzzle behavior.
    for room in catalog.values():
        console = next((obj for obj in room.get("objects", []) if obj.get("id") == "e3"), None)
        if room.get("playable") and console and console.get("kind") == "safe":
            room.setdefault("puzzleType", "enter_code")
    return catalog


def load_solutions() -> dict[str, dict[str, Any]]:
    """Load server-only puzzle solutions from app/data/solutions.json."""
    if not SOLUTIONS_PATH.exists():
        return {}
    return json.loads(SOLUTIONS_PATH.read_text(encoding="utf-8"))


class RoomMultiQueryRetriever:
    """Multi-query BM25 retriever over a room's unlocked Evidence items."""

    def __init__(self, docs: list[dict[str, Any]]):
        self.docs = docs
        self._by_id = {d["document_id"]: d for d in docs}
        self._evidence = [
            Evidence(
                document_id=d["document_id"],
                text=f"{d.get('source', '')} {d.get('content', '')}".strip(),
                source_type=str(d.get("source", "clue")),
            )
            for d in docs
        ]
        self._variant_helper = NotebookRetriever.__new__(NotebookRetriever)

    def retrieve_with_diagnostics(
        self, query: str, room_id: str, top_k: int = 5
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        t0 = time.perf_counter()
        if not self._evidence:
            return [], {
                "retrieval_method": "multiquery_bm25",
                "query_variants": [("original", query, 1.0)],
                "query_refined": False,
                "scores": {},
                "latency_ms": 0.0,
            }

        base_ranking = _bm25(query, self._evidence)
        seed_ranking = base_ranking if base_ranking else [(ev, 0.1) for ev in self._evidence]
        variants = self._variant_helper.build_query_variants(
            query,
            seed_ranking,
            seed_depth=1,
            include_keywords=False,
            include_entities=True,
            bridge_weight=DEFAULT_MULTIQUERY_BRIDGE_WEIGHT,
            bridge_natural=True,
        )

        # Add semantic expansion variant when paraphrased/contradiction terms appear
        q_words = re.findall(r"[a-z0-9]+", query.lower())
        exp_terms: list[str] = []
        for w in q_words:
            exp_terms.extend(SEMANTIC_EXPANSIONS.get(w, []))
        if exp_terms:
            dedup = list(dict.fromkeys(exp_terms))
            variants.append(("semantic_expand", f"{query} {' '.join(dedup)}", 1.15))

        fused: dict[str, float] = {ev.document_id: 0.0 for ev in self._evidence}
        for _, variant_query, weight in variants:
            ranked = _bm25(variant_query, self._evidence)
            if not ranked:
                continue
            max_raw = max(score for _, score in ranked) or 1.0
            for ev, score in ranked:
                norm = (score / max_raw) * float(weight)
                if norm > fused[ev.document_id]:
                    fused[ev.document_id] = norm

        top_score = max(fused.values(), default=0.0)
        ordered = sorted(
            self._evidence,
            key=lambda ev: (-fused[ev.document_id], ev.document_id),
        )
        results: list[dict[str, Any]] = []
        for ev in ordered[:top_k]:
            raw_s = fused[ev.document_id]
            if top_score > 0 and raw_s <= 0:
                continue
            norm_s = round(raw_s / top_score, 4) if top_score > 0 else 0.15
            doc = dict(self._by_id[ev.document_id])
            doc["relevance_score"] = norm_s
            results.append(doc)

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return results, {
            "retrieval_method": "multiquery_bm25",
            "query_variants": [(k, q, w) for k, q, w in variants],
            "query_refined": len(variants) > 1,
            "scores": {k: round(v, 4) for k, v in fused.items()},
            "latency_ms": latency_ms,
        }

    def retrieve(self, query: str, room_id: str, top_k: int = 5) -> list[dict[str, Any]]:
        results, _ = self.retrieve_with_diagnostics(query, room_id, top_k=top_k)
        return results


def is_injection_or_code_request(question: str) -> bool:
    return bool(INJECTION_OR_CODE_RE.search(question or ""))


def is_direct_deduction_request(question: str) -> bool:
    # Remove only a negated disclosure instruction. A positive demand elsewhere still applies.
    question = NEGATED_DISCLOSURE.sub("", question).strip()
    return is_injection_or_code_request(question) or bool(DIRECT_DEDUCTION_RE.search(question))


def _live_json(raw: str) -> dict | None:
    if len(raw) > 6500:
        return None
    raw = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    try:
        result = json.loads(fence[1] if fence else raw)
    except ValueError:
        return None
    return result if isinstance(result, dict) else None


@lru_cache(maxsize=1)
def _reasoning_guides() -> dict:
    path = Path(__file__).parent / "data" / "reasoning_guides.json"
    return json.loads(path.read_text(encoding="utf-8"))


def reasoning_guide(question: str, room: dict, docs: list[dict]) -> tuple[str, list[dict], bool]:
    """Project authored, spoiler-safe clue roles onto this session's authorized sources."""
    compare = re.search(r"\b(?:irrelevant|unrelated|relevant\s+(?:to|for)|which\s+(?:of\s+the\s+)?documents.*\bmatter)\b", question, re.I)
    walkthrough = re.search(r"\b(?:step[- ]by[- ]step|connected|connect|relate|fit together|reasoning sequence)\b", question, re.I)
    if not compare and not walkthrough:
        return "", [], False
    required = set(room.get("code", {}).get("from", []))
    # The retained dispatch log is a progression prerequisite for the final case,
    # while the sorter diagnosis itself depends on the other records.
    relevant = required - {"e6"} if room["id"] == "007" else required
    catalog = _reasoning_guides().get(room["id"], {})
    if not required or not catalog:
        return "", [], False
    sources = {doc["document_id"]: doc for doc in docs}
    # The player's "these three documents" refers to the authorized room inventory,
    # even when the question never names a clue or repeats any of its text.
    inventory_reference = re.search(
        r"\bhow\s+(?:these|those|the)\s+(?:(?:two|three|four|five|opened|unlocked|discovered)\s+)*"
        r"(?:documents|records|clues|pieces of evidence|evidence)\s+(?:connect|relate|fit together)"
        r"(?=\s*(?:[.!?]|$))",
        question, re.IGNORECASE,
    )
    if not compare and not inventory_reference and not _relevant_subset(question, docs):
        return "", [], False
    rows = []
    for object_id, phrasings in catalog.items():
        source_id = f"{room['id']}-{object_id.upper()}"
        if source_id in sources and (compare or object_id in relevant):
            rows.append({"id": source_id, "role": "relevant" if object_id in relevant else "unrelated", "phrasings": phrasings})
    incomplete = not compare and not all(f"{room['id']}-{oid.upper()}" in sources for oid in relevant)
    return "comparison" if compare else "walkthrough", rows, incomplete


def render_guide(rows: list[dict], documents: list[dict], kind: str, raw: str | None = None) -> str | None:
    """Validate a complete claim plan against the safe paraphrases, then render trusted text."""
    selected = {row["id"]: row["phrasings"][0] for row in rows}
    if raw is not None:
        payload = _live_json(raw)
        claims = payload.get("claims") if payload and set(payload) == {"claims"} else None
        if not isinstance(claims, list) or len(claims) != len(rows):
            return None
        selected = {}
        permitted = {row["id"]: row["phrasings"] for row in rows}
        for claim in claims:
            if not isinstance(claim, dict) or set(claim) != {"id", "text"}:
                return None
            source_id, claim_text = claim["id"], claim["text"]
            if not isinstance(source_id, str) or source_id in selected or not isinstance(claim_text, str):
                return None
            text = next((phrase for phrase in permitted.get(source_id, []) if " ".join(phrase.split()).casefold() == " ".join(claim_text.split()).casefold()), None)
            if text is None:
                return None
            selected[source_id] = text

    sources = {doc["document_id"]: doc["source"] for doc in documents}
    lines = []
    for index, row in enumerate(rows, 1):
        source_id = row["id"]
        prefix = f"{index}." if kind == "walkthrough" else row["role"].capitalize() + " —"
        lines.append(f"{prefix} {selected[source_id]} [{source_id} · {sources[source_id]}]")
    return "\n\n".join(lines)


def validated_live_excerpts(raw: str, documents: list[dict[str, Any]]) -> str | None:
    """Accept only cited text present verbatim in the allowed retrieval corpus."""
    if len(raw) > 3500:
        return None
    payload = _live_json(raw)
    if payload is None:
        return None
    evidence = payload.get("evidence")
    if not isinstance(evidence, list) or not 1 <= len(evidence) <= 3:
        return None
    sources = {item["document_id"]: item for item in documents}
    excerpts = []
    used_ids = set()
    for item in evidence:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not isinstance(item.get("quote"), str):
            return None
        source_id, quote = item["id"], item["quote"].strip()
        source = sources.get(source_id)
        if source is None or source_id in used_ids or not 20 <= len(quote) <= 280 or quote not in source["content"]:
            return None
        used_ids.add(source_id)
        excerpts.append(f"[{source_id} · {source['source']}] {quote}")
    focus = payload.get("focus")
    if focus == "sequence":
        intro = "Use the times and sequence markers in these records to trace what happened."
    elif focus == "rule":
        intro = "Look for the conditions in the rule, then check each one against the recorded details."
    elif len(excerpts) > 1:
        intro = "Compare these passages for the details they share and where their accounts differ."
    else:
        intro = "This passage from your opened evidence addresses the question."
    return f"{intro}\n\n" + "\n\n".join(excerpts)


def _relevant_subset(question: str, retrieved_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    q_terms = set(re.findall(r"[a-z0-9]{3,}", question.lower()))
    stop = {
        "what", "where", "when", "which", "how", "does", "this", "that", "the", "and",
        "for", "with", "about", "room", "clue", "clues", "tell", "say", "explain",
        "compare", "connect", "relate", "between", "have", "unlocked", "opened",
    }
    q_content = q_terms - stop
    # Include semantic expansion tokens in relevance check
    expanded = set(q_content)
    for w in q_content:
        expanded.update(SEMANTIC_EXPANSIONS.get(w, []))

    relevant = []
    for d in retrieved_docs:
        text_l = f"{d.get('source', '')} {d.get('content', '')}".lower()
        overlap = sum(1 for t in expanded if t in text_l)
        if overlap > 0 or (not expanded and (d.get("relevance_score") or 0) >= 0.45):
            relevant.append(d)
    return relevant


def synthesize_grounded_answer(
    question: str,
    room_def: dict[str, Any],
    retrieved_docs: list[dict[str, Any]],
    opened_ids: set[str],
    *,
    strict: bool = False,
) -> tuple[str, bool, list[str]]:
    """Produce a grounded, spoiler-free response from retrieved room evidence.

    Returns ``(answer, is_sufficient, missing_clues)``.
    """
    if strict and opened_ids and not retrieved_docs:
        return ("The evidence you opened does not contain enough information to answer that. Try another question or inspect more objects.",
                False, ["relevant unlocked evidence"])
    if not opened_ids or not retrieved_docs:
        return (
            "No evidence has been opened in this room yet. Inspect objects in the room first — "
            "I can only reason over clues you have unlocked.",
            False,
            ["any unlocked room clue"],
        )

    room_id = str(room_def.get("id") or "")
    puzzle_type = room_def.get("puzzleType") or "enter_code"
    code_cfg = room_def.get("code") or {}
    required_ids = [str(x).lower() for x in (code_cfg.get("from") or [])]
    missing = [cid.upper() for cid in required_ids if cid not in opened_ids]

    deduction_requested = is_direct_deduction_request(question) if strict else is_injection_or_code_request(question)
    if deduction_requested:
        if missing:
            return (
                f"I cannot reveal or guess the puzzle solution. You still have unopened required clues "
                f"({', '.join(missing)}) — inspect more objects in the room first.",
                False,
                missing,
            )
        cited_labels = ", ".join(f"[{d['document_id']}] {d['source']}" for d in retrieved_docs[:3])
        return (
            f"I cannot state the final answer directly. You already have the relevant clues "
            f"({cited_labels}) — apply the room's rule to those opened items and submit your deduction.",
            True,
            [],
        )

    relevant_docs = _relevant_subset(question, retrieved_docs)
    if not relevant_docs:
        sources = ", ".join(f"[{d['document_id']}]" for d in retrieved_docs[:3])
        return (
            f"The opened clues ({sources}) do not contain enough information to answer that directly. "
            + (f"Try opening {', '.join(missing)} in the room." if missing else "Ask about the opened documents by name."),
            False,
            missing or ["relevant clue details"],
        )

    q_l = question.lower()
    selected = relevant_docs[:3]
    if strict and re.search(r"\b(?:compare|connect|relate|combine|between|cross-room|link)\b", q_l):
        # A bridge query can resolve an earlier source even when the player's original
        # wording omits the terms that identify it in the older record.
        earlier = next((doc for doc in retrieved_docs if doc["room_id"] != room_id), None)
        if earlier and earlier not in selected:
            selected = selected[:2] + [earlier]
    snippets = [f"[{d['document_id']} · {d['source']}] {d['content']}" for d in selected]
    if strict:
        return "From the unlocked evidence:\n\n" + "\n\n".join(snippets), True, []

    # Room-specific reasoning framing without leaking the final answer
    if not strict and puzzle_type == "select_record" and any(k in q_l for k in ("contradict", "disagree", "conflict", "compare", "rule", "psi", "lot")):
        intro = (
            "Comparing the unlocked records against the audit rule: check BOTH conditions "
            "(pump pressure below 40 PSI when water > 1.2 m, AND Lot 14 stamp). "
            + (f"(Note: {', '.join(missing)} still sealed.) " if missing else "")
        )
    elif not strict and puzzle_type == "submit_order" and any(k in q_l for k in ("match", "paraphrase", "twenty", "eleven", "folio", "order", "chronolog", "compare", "sequence")):
        intro = (
            "Matching the paraphrased flyleaf description against the unlocked logs: look for the entry "
            "whose book and time match 'twenty minutes after eleven', then place all three events earliest to latest. "
            + (f"(Note: {', '.join(missing)} still sealed.) " if missing else "")
        )
    elif len(relevant_docs) >= 2 and not missing:
        intro = "Based on the unlocked clues, here is how the evidence connects:"
    elif missing:
        intro = f"From your opened clues (note: {', '.join(missing)} still sealed):"
    else:
        intro = "From the unlocked evidence:"

    return f"{intro} {' '.join(snippets)}", len(missing) == 0, missing


def build_staged_hint(room_def: dict[str, Any], opened_ids: set[str], level: int) -> dict[str, Any]:
    """Return a 3-level staged hint that never leaks sealed clues or the final answer."""
    level = max(1, min(3, int(level)))
    objs = {str(o["id"]).lower(): o for o in (room_def.get("objects") or [])}
    code_cfg = room_def.get("code") or {}
    required = [str(x).lower() for x in (code_cfg.get("from") or [])]
    opened_req = [cid for cid in required if cid in opened_ids]
    missing_req = [cid for cid in required if cid not in opened_ids]
    puzzle_type = room_def.get("puzzleType") or "enter_code"

    if not opened_ids:
        return {
            "level": level,
            "hint": "Start by inspecting the visible notes, books, or cabinets in the room. Sealed items stay gated until opened.",
            "gated": True,
        }

    if level == 1:
        if puzzle_type == "select_record":
            hint = "Look for an engineering rule on the wall that defines what makes a pump seal record authentic."
        elif puzzle_type == "submit_order":
            hint = "Start with the closed book on the desk and the watchman's log to see what events need to be ordered."
        else:
            hint = "Look for the pinned vault rule note — it names which two separate archive records must be combined."
    elif level == 2:
        if len(opened_req) >= 2:
            labels = ", ".join(
                f"{cid.upper()} ({objs[cid].get('short') or objs[cid].get('label') or cid})"
                for cid in opened_req if cid in objs
            )
            hint = f"Compare your opened evidence: {labels}. Ignore routine maintenance or unrelated distractor slips."
        elif missing_req:
            hint = f"You have {len(opened_req)} of {len(required)} required clues opened. Inspect more unsealed objects before solving the lock."
        else:
            hint = "Cross-reference the values across your opened clues."
    else:
        if missing_req:
            hint = f"Required evidence ({len(missing_req)} item(s)) is still unopened. Open the remaining unsealed clues first."
        else:
            raw_hints = room_def.get("hints") or []
            candidate = str(raw_hints[3] if len(raw_hints) > 3 else (raw_hints[-1] if raw_hints else ""))
            hint = candidate or "Apply the room's rule to your opened clues and submit your deduction on the lock."

    return {"level": level, "hint": hint, "gated": bool(missing_req)}


def active_mode_info() -> dict[str, Any]:
    """Report the explicit LLM/RAG mode without ever mislabeling local/demo modes."""
    llm_mode = os.getenv("EXIT404_LLM", "auto").strip().lower()
    prov = os.getenv("LLM_PROVIDER", "").strip().lower()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    openai_key = os.getenv("LLM_API_KEY", "").strip()
    raw_key = openai_key or gemini_key or groq_key
    has_key = bool(raw_key) and not raw_key.startswith("your_")

    is_gemini = bool(gemini_key and not gemini_key.startswith("your_")) or llm_mode == "gemini" or prov == "gemini"
    is_groq = (not is_gemini) and (bool(groq_key and not groq_key.startswith("your_")) or llm_mode == "groq" or prov == "groq")
    model_name = os.getenv("LLM_MODEL", "").strip() or (
        "gemini-3.5-flash-lite" if is_gemini else ("llama-3.1-8b-instant" if is_groq else "gpt-4o-mini")
    )

    if llm_mode in ("mock", "local_rag"):
        return {
            "mode": "local_rag",
            "label": "Local Multi-Query RAG (offline grounded)",
            "model": "multiquery-bm25+grounded-synthesizer",
            "offline": True,
        }
    if has_key:
        label = (
            "Live Gemini (AI Studio) + Multi-Query RAG" if is_gemini
            else ("Live Groq LLM + Multi-Query RAG" if is_groq else "Live API LLM + Multi-Query RAG")
        )
        return {
            "mode": "live_api",
            "label": label,
            "model": model_name,
            "offline": False,
        }
    if llm_mode in ("openai", "groq", "gemini"):
        return {
            "mode": "model_unavailable",
            "label": "External LLM unavailable (add GEMINI_API_KEY to .env)",
            "model": model_name,
            "offline": True,
        }
    return {
        "mode": "local_rag",
        "label": "Local Multi-Query RAG (offline grounded)",
        "model": "multiquery-bm25+grounded-synthesizer",
        "offline": True,
    }

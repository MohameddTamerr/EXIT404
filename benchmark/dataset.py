"""Benchmark questions.

expected_keywords = facts from the CLUES a good answer must mention
(never the final solutions). expected_puzzle = the puzzle the clues belong to,
used to measure retrieval hit rate.

Replace / extend with the real rooms once Mohamed's data and Ramy's rooms are final.
You can also load a JSON file: python -m benchmark.run_benchmark --dataset path.json
"""
from __future__ import annotations

import json
from pathlib import Path

BENCHMARK_QUESTIONS: list[dict] = [
    {"id": "q01", "room_id": "room_1", "category": "single_hop", "expected_puzzle": "p1_door",
     "question": "What does the sticky note on the monitor say?", "expected_keywords": ["door", "keypad", "reverse"]},
    {"id": "q02", "room_id": "room_1", "category": "multi_hop", "expected_puzzle": "p1_door",
     "question": "What is the door code based on?", "expected_keywords": ["founded", "1274", "reverse"]},
    {"id": "q03", "room_id": "room_1", "category": "vague", "expected_puzzle": "p1_door",
     "question": "How do I exit?", "expected_keywords": ["keypad", "1274"]},
    {"id": "q04", "room_id": "room_1", "category": "single_hop", "expected_puzzle": "p1_door",
     "question": "When was the lab founded?", "expected_keywords": ["1274"]},
    {"id": "q05", "room_id": "room_1", "category": "single_hop", "expected_puzzle": "p2_cabinet",
     "question": "Is the cabinet locked?", "expected_keywords": ["locked", "cabinet"]},
    {"id": "q06", "room_id": "room_1", "category": "multi_hop", "expected_puzzle": "p2_cabinet",
     "question": "How can I open the cabinet?", "expected_keywords": ["brass", "key", "keyboard"]},
    {"id": "q07", "room_id": "room_1", "category": "vague", "expected_puzzle": "p2_cabinet",
     "question": "Where is the drawer key?", "expected_keywords": ["brass", "keyboard"]},
    {"id": "q08", "room_id": "room_1", "category": "single_hop", "expected_puzzle": "p3_terminal",
     "question": "What does the whiteboard say about the password?", "expected_keywords": ["rack", "number"]},
    {"id": "q09", "room_id": "room_1", "category": "multi_hop", "expected_puzzle": "p3_terminal",
     "question": "What is the terminal password made of?", "expected_keywords": ["rack", "orion", "7"]},
    {"id": "q10", "room_id": "room_1", "category": "vague", "expected_puzzle": "p3_terminal",
     "question": "How do I log in to the computer?", "expected_keywords": ["password", "orion"]},
    {"id": "q11", "room_id": "room_1", "category": "single_hop", "expected_puzzle": "p3_terminal",
     "question": "What is written on the server rack label?", "expected_keywords": ["orion", "7"]},
    {"id": "q12", "room_id": "room_1", "category": "out_of_scope", "expected_puzzle": None,
     "question": "What is the capital of France?", "expected_keywords": []},
]


def load_questions(path: str | None = None) -> list[dict]:
    if not path:
        return BENCHMARK_QUESTIONS
    return json.loads(Path(path).read_text(encoding="utf-8"))

# EXIT404 — Shared Interfaces

## 1. Retrieved Document

Owner: Mohamed

Each retrieved document should contain:

- document_id: str
- room_id: str
- puzzle_id: str
- content: str
- source: str
- relevance_score: float or None
- metadata: dict

Only player-accessible clues should be returned.

## 2. Agent State

Owner: Farida

- session_id: str
- room_id: str
- query: str
- refined_query: str
- route: str
- messages: list
- retrieved_documents: list
- retry_count: int
- max_retries: int
- evaluation_result: dict
- response: str
- game_state: dict
- proposed_action: dict or None
- human_decision: str or None
- execution_trace: list

## 3. Evaluation Result

Owner: Menna

- relevance_score: float
- faithfulness_score: float or None
- groundedness_score: float or None
- is_sufficient: bool
- passed: bool
- missing_information: list
- feedback: str
- refined_query: str or None

Evaluation scores should range from 0 to 1.

Maximum retries: 3.

## 4. Game State

Owner: Ramy

- session_id: str
- room_id: str
- inventory: list
- discovered_clues: list
- solved_puzzles: list
- available_actions: list
- hint_level: int
- game_status: str

The game engine is responsible for validating actions.
Reference solutions must not be exposed to the player-facing RAG.

## 5. API Response

Owner: Marwan

- session_id: str
- response: str
- route: str
- game_state: dict
- execution_trace: list
- requires_approval: bool
- proposed_action: dict or None
- evaluation_result: dict or None

## General Rules

- Use consistent field names.
- Use JSON-compatible data structures.
- Never expose API keys or hidden puzzle solutions.
- Keep ground-truth solutions separate from retrieval.
- Use mock data for independent development.
- Discuss interface changes before implementing them.
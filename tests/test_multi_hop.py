
# Test EXIT404 multi-hop reasoning

from backend.reasoning.multi_hop import (
    run_reasoning, get_hint, validate_answer
)

# Sample documents
documents = [
    {"document_id": "D01", "content": "The year of the first experiment."},
    {"document_id": "D02", "content": "The first experiment was called Project Orion."},
    {"document_id": "D03", "content": "Project Orion took place in 1987."}
]

# Run reasoning
result = run_reasoning("year of the", documents)

# Check reasoning
assert result["answer"] == "1987"
assert result["hops"] == 3
assert validate_answer(result["answer"], result["evidence"])

# Check hints
for attempt in range(1, 4):
    hint = get_hint(result, attempt)
    assert "1987" not in hint

print("EXIT404 multi-hop backend test passed!")

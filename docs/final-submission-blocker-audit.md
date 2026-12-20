# Final submission blocker audit

Updated: 2026-12-20. Project interpreter: `.venv\Scripts\python.exe`.

## Final test result

The final full suite passed: **91 passed in 87.48 seconds**. The focused game
suite passed **25 tests**. The requested focused reasoning command passed **3
tests in 81.69 seconds**. Run tests with `scripts/test_windows.ps1` so pytest
plugin autoload does not precede FAISS initialization.

## Disposition of the 15 previously failing cases

| Failure group | Tests | What the old check expected | What the current room contract provides | Resolution |
|---|---|---|---|---|
| Stale room 001 fixture | `test_archive_gives_useful_grounded_guidance_offline` (2), `test_live_model_accepts_grounded_paraphrases_for_original_questions` (2), `test_unsupported_live_comparison_retries_once_and_preserves_citations`, `test_live_comparison_uses_grounded_fallback_after_two_invalid_responses` (2), `test_provider_failure_and_retrieval_failure_are_distinct` | Old Vance/Vespera evidence E5/E6 and three required clues. | Room 001 exposes E1 date note, E2 archive box, E3 safe, and E4 exit key. | Updated fixtures, prompts, and assertions to current evidence; retained citation, model retry, grounding, and anti-spoiler checks. |
| Room action schema | `test_cold_storage_comparison_explains_rules_with_player_visible_sources`, `test_reading_room_timeline_guidance_does_not_submit_the_order`, `test_single_room_launch_preserves_same_room_evidence_without_changing_campaign` | `puzzleType` exists for rooms 001–003. | Those original rooms predate the explicit field, and their E3 objects are four-digit safes. | Catalog adapter now exposes `puzzleType="enter_code"`; solution metadata for 002/003 now matches their safe UI. |
| E1 source behavior | `test_live_model_only_gets_opened_sources_and_cannot_forge_a_citation` | A query about an old sequence rule should cite E1. | Current E1 contains the exact note digits, so a generated answer may include the private solution and gets redacted. | Updated the fixture to ask about the archive box (E2), while preserving opened-source and forged-citation checks. |
| Retrieval expectations | `test_distinct_retrieval_for_different_questions` | Vance and Vespera facts map to E2 and E4. | Those entities are absent from current room 001. | Replaced with date-note and tape-box questions and verified E1/E2 rank first. |
| Room progression plan | `test_full_room_progression_001_002_003_and_distractors_optional` | Rooms 002/003 use select/order puzzles and require legacy E4/E5 evidence. | All first three current console objects are safes, with two required clue IDs each. | Updated the test to current code actions/answers and verified optional evidence does not block progress. |
| Formatted solution redaction | Room 003 guidance regression | Stored answer `1120` must not leak as formatted time `11:20`. | Redactor previously did not treat colon as a separator. | Fixed the separator check and added a test that requires `[solution withheld]`. |

## FAISS and Windows environment

The suite uses Python 3.13.15 from `.venv`, NumPy 2.5.5, FAISS CPU 1.16.1,
and CPU Torch 2.15.0. FAISS imported successfully on its own but intermittently
failed in pytest with `_swigfaiss` DLL initialization errors when third-party
pytest plugins loaded first. The repeatable Windows test wrapper disables
plugin autoload before launching pytest, sets the FAISS AVX2 path and one-thread
native runtime settings, and uses the project interpreter. This does not alter
the retrieval algorithm. `pip check` reported **No broken requirements found**.

## PEFT

Official Hugging Face PEFT is used: LoRA configuration, adapter save/load,
deterministic inference, Notebook 10 handoff, Notebook 15, and PEFT tests are
covered by the saved practical experiment and the passing suite. The practical
run used 96 train and 96 separate dev questions; it is not the full 2,417-row
dev evaluation. CUDA is unavailable here. The reproducible GPU command is in
[peft-results.md](peft-results.md). The adapter archive is separately packaged
under `outputs/` because generated outputs are gitignored.

## Groq

Notebook imports, environment key name (`GROQ_API_KEY`), initialization paths,
error handling, and offline modes were validated. No paid API call was made.
Live Groq generation remains unverified until a key is configured and an
approved live request is run.

## Remaining submission inputs

A clean checkout does not contain ignored datasets, processed MuSiQue files,
vector indexes, Hugging Face model cache, or PEFT outputs. The dataset and PEFT
artifact setup is listed in [submission-artifacts.md](submission-artifacts.md).
Notebook 10 and 15 now skip the optional PEFT handoff clearly when these inputs
are absent. All 16 notebooks have prior recorded offline/full/smoke validation.
After clean-checkout guards were added, all 47 Notebook 10 code cells and all
7 Notebook 15 code cells passed syntax parsing. Notebook 10's PEFT handoff cell
and all Notebook 15 cells executed using the saved practical artifacts.

No live Groq run or full PEFT evaluation is part of the current validation.

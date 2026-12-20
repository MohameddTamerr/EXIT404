# EXIT404 first person

## Run locally

```powershell
python -m pip install -r requirements-app.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [the first-person game](http://127.0.0.1:8000/first-person/) in a browser with WebGL 2. The [original 2D edition](http://127.0.0.1:8000/) also has a link to the first-person game. The first-person game needs FastAPI. The bundled Three.js modules and fonts are served locally.

Use **First person** inside any playable 2D room to open its 3D version. All eight rooms support this switch. The room session carries over clues that FastAPI recorded in 2D and resumes the 3D discoveries from earlier visits. Use **2D view** to return to the matching room. The **First-person campaign** link opens the separate eight-room expedition. A clue's marker disappears after discovery, and the clue stays available to inspect and review.

## Controls

| Action | Keyboard and mouse | Xbox | PlayStation |
| --- | --- | --- | --- |
| Move | WASD | Left stick | Left stick |
| Look | Click the room to capture the mouse, drag, or use the arrow keys | Right stick | Right stick |
| Interact | E or click the interaction prompt | A | Cross |
| Back | B or Esc | B | Circle |
| Evidence | I | X | Square |
| AI Agent | Y | Y | Triangle |
| Previous / next evidence | Q / R | LB / RB | L1 / R1 |
| Pause | Esc | Start | Options |
| Hints | H | View | Share / Create |
| Navigate panels | Tab / Shift+Tab and Enter | D-pad or left stick, A to select | D-pad or left stick, Cross to select |

Press any controller button while the browser tab is focused to activate its prompts. Open **Pause → Input settings** to adjust stick dead zone, stick and mouse sensitivity, invert vertical look, or remap controller buttons. Settings persist in the browser. The AI Agent has an on-screen keyboard and the code console has a numeric keypad. On a touch screen, use the thumb pad, drag the scene to look, and tap the interaction prompt. Ambient audio is available through Pause.

## Rooms and original mechanics

| Room | Exit puzzle | How to uncover the gated evidence |
| --- | --- | --- |
| 001 · The Analog Archive | Archive file selection and multi-hop code construction | Match the cabinet’s transfer tag to the pinned filing note before retrieving the tape |
| 002 · Cold Storage | Code construction | Reproduce two indicator settings from the pump log to open the silted crate |
| 003 · The Reading Room | Code construction | Align the drawer stamp with the bookmark sketch to retrieve the borrower’s card |
| 004 · The Silent Archive | Semantic matching | Look up the work jacket in the card index to retrieve its docket register |
| 005 · Obsidian & Ivory | Message reconstruction | Make a rubbing from the raised patches to recover the press copy |
| 006 · The Forgotten Room | Entity linking | Turn over wrappers and compare both parts of their stamps |
| 007 · Industrial Lockdown | Technical diagnosis | Trace the live route on the fictional sorter to open its test drawer |
| 008 · The Case File | Cross-room investigation | Pin the docket and custody sources to release the objection folder |

All eight rooms share the same movement controls. Furniture variations, room lighting, signs, and evidence props reflect each theme. Aim at a prop within 2.45 meters to inspect it. Solve the room console and then use the transit door. The final room can use documents retained in the evidence inventory.

In room 001, read the pinned filing note and inspect the cabinet’s transfer tag before searching the archive box. You can review both clues from the file picker. Picking a different file leaves the original tape undiscovered and lets you try again.

Every room can also be played on its own. In a standalone room 008 session, the case brief includes copies of the earlier records. In the campaign, use the originals retained in the evidence inventory.

## Runtime and boundaries

The Sumus tool investigated was **Sumus AI Game Maker** at `sumus.ai`. Sumus documents generating 3D games and uploading code, then downloading a single HTML file for self-hosting. Its published workflow describes Three.js output and first-person browser examples. A developer can edit exported HTML and JavaScript for a self-hosted build. The public material does not establish a supported integration contract for a hosted Sumus sandbox with custom FastAPI calls, pointer lock, or Xbox/PlayStation Gamepad input. No Sumus account or private game material was used. Sumus remains an option for offline visual prototyping. [AI Game Maker](https://sumus.ai/tools/ai-game-maker), [browser and Blender workflows](https://sumus.ai/blog/astra-6-3-game), [first-person examples](https://sumus.ai/models/gpt-6-3-astra)

The game uses **Three.js r184** vendored under its MIT license. The renderer uses shared geometry, instanced scenery, procedural textures, a capped pixel ratio and a single active room. The browser handles collision, aim, line of sight and range. FastAPI checks the session, active room, object, required evidence, answer, and progression. Evidence content is returned after the server records the discovery. The first-person routes live under `/api/first-person/session`. [Three.js r184 source](https://github.com/mrdoob/three.js/tree/r184)

The AI Agent uses the existing room-scoped multi-query RAG pipeline. Offline mode uses deterministic grounded synthesis. In Live LLM mode, FastAPI sends retrieved opened evidence to the configured OpenAI-compatible provider. For clue walkthroughs and evidence comparisons, the server supplies equivalent spoiler-safe phrasings from `app/data/reasoning_guides.json`. The model chooses among those phrasings, and validation requires every expected claim and source exactly once. Factual questions can use verified source excerpts. The server accepts a bare JSON object or a single fenced JSON object. It retries a rejected answer once, then uses a cited deterministic fallback when enough evidence is available. The chat reports insufficient evidence, retrieval errors, rejected answers, spoiler blocks, and provider failures separately. Provider configuration is server-side. See `.env.example` for supported variables.

First-person sessions live in the FastAPI process. A server restart clears them. The legacy 2D edition still serves its existing public room catalog. First-person content for rooms 004–008 and puzzle solution files are outside the static mount. Controller support uses browser-standard mappings, with other mappings dependent on the browser and device.

## Verification

The backend suite passed 69 tests in offline mode, including eight-room progression, evidence gating, staged hints, cross-room retrieval, server-side validation, rejection of forged live citations, and the two Room 001 answer-quality regressions. The configured Gemini provider answered the exact walkthrough with three validated citations and the comparison with five. Across 60 offline asks to FastAPI's test client, request latency was 3.81 ms median and 7.92 ms at the 95th percentile.

Two continuous Chromium runs cleared all eight rooms through physical navigation, raycast interactions, and server validation. One used keyboard and mouse. The other used a simulated standard Gamepad API device with Xbox and DualSense identities, and exercised gated hints, evidence navigation, and the AI Agent's on-screen keyboard and citations. Physical controllers were unavailable. Mobile touch entry and inventory passed at 393 CSS pixels, with reflow checked at 320 and 768 CSS pixels.

In a local 1440 × 900 Chromium sample using software WebGL, the briefing became interactive in 706 ms. During active camera movement over 2.5 seconds, rendering averaged 60.2 fps with a 16.8 ms 95th-percentile frame interval. Chrome DevTools reported about 7 MiB of JavaScript heap in that sample. The vendored renderer totals about 0.75 MB uncompressed.

## Changed files

| Path | Purpose |
| --- | --- |
| `app/static/first-person/` | Browser entry point, room renderer, input manager, HUD, evidence and puzzle interfaces |
| `app/static/vendor/three.*` | Pinned Three.js browser modules and upstream license |
| `app/static/index.html` | First-person link in the 2D edition |
| `app/first_person.py`, `app/main.py` | First-person routes, room session state, interactions, puzzle validation and advancement |
| `app/room_rag.py`, `app/rooms_service.py`, `app/adapters.py` | Evidence-gated agent integration, spoiler filtering and live citation verification |
| `app/data/first_person_rooms.json` | Server-only playable content for rooms 004–008 |
| `tests/test_first_person.py` | First-person regression tests |

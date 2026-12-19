# EXIT404 — playable sample build

Static site. No build step, no dependencies. The whole game runs from the
folder with nothing but a file server; an optional small Python script adds a
local model behind the agent's ask box, and the game is complete without it.

## Run it locally

    python3 -m http.server 8000 --directory exit404-app

Then open http://localhost:8000

The page reads `rooms.json` with `fetch`, so it has to be served over http.
Opening `index.html` straight off the disk will show a note telling you this.

### With the local model (optional)

    GEMINI_API_KEY=... python3 server.py

`server.py` is Python standard library only: it serves the same folder and
proxies `/api/ask` to Gemini. The key is read from the environment at start-up,
never written to a file, never served, and never sent to the browser. Without
the variable it just serves the folder and the ask box stays on its recorded
answers. Optional `GEMINI_MODEL` (default `gemini-2.5-flash`), `PORT`
(default 8000) and `HOST` (default 127.0.0.1).

## Deploy

Drop the folder on Netlify (drag and drop) or push it to a repo and turn on
GitHub Pages. Nothing to compile.

## What is in this build

- Corridor with eight doors, one per room in `rooms.json`. Arrows or the arrow
  keys move the selection; the dossier under the corridor reads the selected
  room.
- Room 001, The Analog Archive, is playable: four clickable objects, a safe that
  takes a four digit code, an inventory, and an exit that unseals when all four
  are open.
- Rooms 002 and 003 are playable too, smaller than 001: three objects, two
  clues, one chain, one code. Cold Storage (002) chains a pump log against a
  crate docket; the Reading Room (003) chains a closed book against a
  borrower's card. All of it lives in `rooms.json`.
- Rooms 004 to 008 are styled rooms with set dressing and one clickable object
  that shows a sealed notice. Each has its own palette, camera label and year.
- Each room has its own sound identity, synthesised in the browser with Web
  Audio on the click that opens its door: a hinge creak for the archive rooms,
  steel and a water drip for cold storage, paper for the reading room, a stone
  chime, thunder for the horror room (which also flashes lightning across the
  doorway), a shutter for the industrial room, a lock for the case file. No
  audio files ship with the build and there is nothing to license.
- Every room lights from one key light, placed and coloured in `rooms.json`.
  The props take their gradients, rim light and cast shadow from it, so the
  safe, the crates, the chairs and the tables read as objects in a lit room
  rather than flat rectangles.
- BACK in the room header returns to the corridor from any room, sealed ones
  included, with the door closing behind you. Opened clues stay open and the
  clock keeps its remaining time instead of restarting.
- The EXIT404 wordmark wears the current room's accent inside a room and goes
  back to the neutral shell green in the corridor.
- A working countdown timer per room, in the room header. It ticks only while
  you are inside a room, pauses in the corridor, and resets the room at zero.
  Durations live in `rooms.json`.
- Agent panel, two tabs. TRACE is the default: the evidence gate, the pipeline
  steps as a written trace, and a staged hint. PIPELINE is the architecture
  diagram: the six stages of the run, with the stage this run currently sits in
  lit and the rest marked done or waiting. The panel only ever cites objects you
  have actually opened; sealed items are listed as sealed and never referenced
  in the trace.
- The corridor dossier and the room header carry one quiet line saying the
  rooms follow the same schema as EscapeBench: a room of clickable objects, a
  chain of clues, one code, staged hints. That is a structural comparison, not
  a claim of provenance. The rooms are written for this build; no room here is
  an EscapeBench entry and no benchmark scores are claimed.
- The header clock (REC) is a recording timecode that counts up from load. The
  room clock in the room header is the only countdown.
- Every room is a place, not a backdrop: a floor plane in perspective meeting
  the wall on a skirting board, a key light with a window in the rooms that have
  one (rain on the glass, rain in the room's ambience, light falling in), and
  every prop resting on something. Objects carry `rest: wall | floor | shelf |
  desk`; the engine draws the shelf where the data asks for one, so nothing
  floats.
- The agent lives in the room. A CRT terminal stands on a desk in every room,
  powered and humming; clicking it pushes the camera in and the terminal screen
  becomes the agent interface: the same gate, trace, pipeline and ask box, in
  phosphor with scanlines and a bezel. Close returns to the room.
- Ask box in the agent interface. Type a question and the agent answers from
  the clues you have opened and nothing else: a sealed clue is refused, a hint
  request escalates the staged hint, a code request before the chain exists is
  refused and says what is missing. With `server.py` running and a key set, the
  open-ended questions go to the model instead, which is given only the opened
  clue text.
- Per-room music, synthesised with Web Audio: a soft bed heard through a small
  speaker, detuned so it beats, band-limited, with a static bed and the odd
  crackle. Each room names its mood (`hum`, `water`, `string`, `uneasy`,
  `drone`) in `rooms.json`. It starts on entry, crossfades on a change of room
  and stops in the corridor. SOUND ON / MUTED in the header silences music,
  ambience and door sounds in one click.
- Boot screen: tape static, the mark assembles, START. Once per load, any click
  skips it, and deep links bypass it.
- The trace types itself in, word by word with a cursor, then settles. Same
  content, delivered the way a model answers.
- The room has depth: on a mouse the wall, the props and the foreground move at
  three different rates by a few pixels. Touch gets a still frame.
- Clearing a room fires a short VHS tear before the corridor.
- Door accents are sampled from the eight concept images, one per room, and
  drive the door frame, the light pool, the wordmark tint and the prop accents.

## Honesty notes

The trace is a **recorded run**. It replays fixed, authored text for the room
you are in, and it branches on which objects are open, which is why it can
demonstrate the gating rule without pretending to be an LLM.

The ask box answers from the same opened set. With `server.py` running and a key
in the environment, a question that the recorded answers cannot settle goes to
the model instead, with the opened clue text as its only context; the proxy
never sees a sealed clue and is instructed to refuse anything outside the set.
With no proxy, nothing leaves the page.

All room text is sample copy for fictional rooms. No benchmarks, no measured
results, no real archive.

## Files

    index.html      shell: corridor, doorway, room, inventory, agent interface
    style.css       all styling, including the phone layout
    app.js          engine + component library (no room content)
    rooms.json      every room: palette, dressing, objects, code, hints
    server.py       optional: stdlib file server + Gemini proxy for the ask box
    assets/fonts/   JetBrains Mono + Archivo Black (self hosted)

## Adding a room

Adding a room is adding one entry to `rooms.json`. Nothing in `app.js` needs to
change.

### Schema

    benchmark                    string       the quiet schema line shown in the dossier and
                                 the room header, e.g. "Same room schema as EscapeBench"
    pipeline[]                   array of the six stages shown in the PIPELINE tab,
                                 each { id, n, name, note }; the lit stage follows the
                                 evidence gate, so the diagram moves as you play
    rooms[]                      array of rooms, in corridor order
      id            string       door number, shown on the door and in the dossier ("009")
      name          string       room name
      year          number       the year in the fiction (used in the camera label you write)
      cam           string       camera label printed in the room and the HUD
      desc          string       one line, shown in the corridor dossier
      theme         string       class suffix: the scene gets sc-<theme>, the view t-<theme>
      playable      boolean      true = objects are evidence and the puzzle runs; false = objects show a sealed notice
      timer         number       seconds on the room clock
      sound         string       door sound recipe: creak | metal | paper | chime | thunder | heavy | lock
      music         string       room mood: hum | water | string | uneasy | drone
      stage         object       the room as a place: { floor: 56, window?: { x, y, w, h, rain }, term?: { x, y, desk } }
                                 floor is the horizon in percent from the top; window is optional;
                                 term places the CRT terminal and its desk
      flash         boolean      optional: flash lightning across the doorway as the door opens
      light         object       key light for this room: { x: 34, y: 12, color: "#A6B477" } (x/y in percent)
      tokens        object       palette: bg, bg2 (floor), surface, accent, muted, text
      dressing[]    array        inert set dressing, each { kind, style, text? }
      objects[]     array        clickable objects, each { id, kind, label, short, style, aria, rest, ... }
      code          object?      only for playable rooms: { value, from[], label }
      hints[]       array        staged hint text, index 0 is the "no hint yet" line

### Dressing kinds

Inert. Nothing here is clickable.

    tile glow cab frame rug desk lamp tlamp crate stack board hazard
    hatch wheel pipe water shelf chair debris books win spill label

`style` is plain CSS on the element: `left`, `right`, `top`, `bottom`, `width`,
`height`, `opacity`. A `label` also takes `text`.

### Object kinds

    note    pinned paper; `onPaper` is the inner HTML of the note
    box     archive box; `onBox` is [title, subtitle]
    drawer  filing cabinet with a sliding drawer
    safe    keypad safe; needs `code` and optional `stencil`, `tag`
    crate   slatted crate; optional `stencil`
    book    closed book
    prop    plain labelled object

Every object also takes `title`, `lead`, `big`, `note` (the card it opens) and
`sealed: true` to show the sealed notice instead of logging evidence.

`rest` says how the prop meets the room: `wall` (hangs on the wall, shadow on
the wall), `floor` (stands on the floor), `shelf` (the engine draws a shelf under
it), `desk` (rests on furniture the room already has). Defaults by kind, so an
existing room still works.

### Top level

    version        number
    note           string
    benchmark      string       the quiet schema line
    chat           object       the ask box: { placeholder, send, modes, intent, say }
                               modes = the three mode labels, intent = keyword lists per
                               question kind, say = the answer templates ({label}, {code},
                               {chain}, {missing}, {list} are filled at runtime)
    pipeline[]     array        the six stages
    rooms[]        array        the rooms

### Filled example

    {
      "id": "009",
      "name": "The Boiler Deck",
      "year": 1996,
      "cam": "Cam 11 · interior · rec 1996",
      "desc": "Steam and brass, 1996. The pressure was never released.",
      "theme": "boiler",
      "playable": false,
      "timer": 420,
      "sound": "heavy",
      "light": { "x": 46, "y": 10, "color": "#C98B3E" },
      "tokens": { "bg": "#1C1512", "bg2": "#0A0706", "surface": "#3A2A20",
                  "accent": "#C98B3E", "muted": "#7A6553", "text": "#EDE0C8" },
      "dressing": [
        { "kind": "tile",  "style": "opacity:.4" },
        { "kind": "glow",  "style": "left:46%;top:0;width:460px;height:420px" },
        { "kind": "lamp",  "style": "left:50%;top:2%" },
        { "kind": "cab",   "style": "left:4%;bottom:20%;width:180px;height:300px" },
        { "kind": "crate", "style": "left:56%;bottom:22%;width:160px;height:100px" },
        { "kind": "label", "style": "right:24px;top:74px", "text": "Boiler deck · pressure 4 bar" }
      ],
      "objects": [
        {
          "id": "x1", "kind": "crate", "short": "Tool chest", "label": "Tool chest",
          "style": "left:30%;bottom:24%;width:150px;height:100px",
          "aria": "Tool chest", "sealed": true, "stencil": "DECK · 09",
          "title": "The Boiler Deck",
          "lead": "A tool chest under the pressure gauge, padlocked shut.",
          "big": "SEALED",
          "note": "Room 009 · one object logged · no puzzle in this build"
        }
      ],
      "hints": ["No hint issued for a sealed room. The puzzle in this room is not built yet."]
    }

Paste that after the last room, reload, and door 009 is in the corridor with
its own palette, its own set, its own clock, its own door sound and its own key
light. Nothing in `app.js` changed.

## Review deep links

Handy while marking or demoing:

    ?room=2                 open room 003 directly (0 based)
    ?idx=4                  start the corridor on door 005
    ?open=e1,e2&panel=1     open those clues and the agent panel with it
    ?tab=pipe               open the panel on the PIPELINE tab
    ?view=door&still=1      hold the doorway open, mid-swing
    ?secs=30                shorten the room clock to 30 seconds
    ?bolt=1                 replay the lightning flash
    ?term=1                 push the camera in on the terminal
    ?vhs=1                  fire the solve transition
    ?ask=what+is+the+code   send a question to the ask box
    ?tab=pipe&panel=1       the pipeline view

## Hooking up a real agent later

`trace()` in app.js returns the list of steps the panel renders. Replace it
with a call to your retrieval pipeline and keep the same shape
({t, d, tag, chain}). Keep passing only the opened object ids as the retrieval
scope and the gating stays true.

The ask box already has that path, and it is optional. `server.py` runs the
same folder and answers `/api/ask`; the page probes `/api/health` at load and
switches to the model only if a proxy answers. The proxy is given the question,
the room name and the text of the clues you have opened, nothing else, and its
system instruction refuses codes and anything outside that set. No key is ever
in a file here or in the page. With no proxy the ask box answers from the
recorded set, and nothing leaves the browser.

For a hosted live build the same thing belongs in a Netlify function holding the
key in an environment variable, with the page posting to
`/.netlify/functions/agent` instead of `/api/ask`.

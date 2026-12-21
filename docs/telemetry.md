# Player telemetry (fair build)

What the game records, so the numbers quoted at the fair are real.

## Events

| Event | When | Fields |
|---|---|---|
| `room_start` | the player enters a room | `room`, `session`, `t` |
| `clue` | a clue is opened | `room`, `object`, `index`, `t` |
| `attempt` | a code/order/selection is rejected | `room`, `tries`, `t` |
| `solve` | the room puzzle is accepted | `room`, `seconds`, `tries`, `t` |
| `giveup` | the player leaves the room without solving | `room`, `seconds`, `t` |
| `exit` | the door sequence finishes | `room`, `seconds`, `code`, `t` |

## Aggregates shown on /stats

- attempts per room (rejected submissions before the solve)
- median and best time to solve per room
- the clue opened last before a solve, per room
- give-ups per room and the share of starts that end in a solve

## Where it is stored

The free Render instance has an ephemeral filesystem, so the store is a remote
key-value snapshot with a local JSONL mirror:

- every event is appended to `data/telemetry.jsonl` (survives until the next deploy)
- the aggregate is pushed to the remote store every few seconds
- `/stats` reads the remote snapshot when it answers, and the local mirror otherwise

The remote store needs no account. It is a public key-value bucket: anyone who
knows the bucket key can read the numbers and could overwrite them. Nothing
personal is stored, only room ids, timings and counts.

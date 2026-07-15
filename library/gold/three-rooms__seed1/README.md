# three rooms connected by doorways leading to the goal

- **substrate**: grid  ·  **seed**: 1  ·  **category**: multi-room
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** structural multi-room navigation

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, doors_keys
- **oracle solution length**: 30
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `multi_room` | ✅ load-bearing | presence | structural |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
.....D.......
..#.#.......@
..#.#k.......
..###########
.............
..#.#........
..#.#........
.######.#####
..#.#........
..#.#........
..#.#..G.....
....#........
..#.#........
```
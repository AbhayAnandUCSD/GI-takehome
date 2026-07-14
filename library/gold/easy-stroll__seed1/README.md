# an easy gentle stroll through a small room to the exit

- **substrate**: grid  ·  **seed**: 1  ·  **category**: difficulty
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** easy tier: small, low clutter, short witness

- **shipped**: True (attempts: 0)
- **mechanics present**: walls
- **oracle solution length**: 16
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
....#..G..
..#.#.....
..#.......
..#.#.....
.######.##
@...#.....
```
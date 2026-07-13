# a room full of deadly lava you must cross to reach the goal

- **substrate**: grid  ·  **seed**: 0  ·  **category**: semantic-mismatch
- **theme skin**: 👾 enemy  🌋 lava  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** lethal lava can't be 'crossed' (semantic mismatch) and off-spine hazards are always avoidable (cosmetic)

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, hazards
- **oracle solution length**: 17
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `hazard_present` | 🟡 semantic-mismatch | presence | intent wants CROSSING a lethal hazard (unsatisfiable in grid) — hazards can only force a detour |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
...^........
####.#######
.......#.^.@
.G.....#....
.......#....
^......#....
............
.^.....#..^.
.......#....
.......#...^
```
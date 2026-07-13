# dodge the deadly lava between you and the exit

- **substrate**: grid  ·  **seed**: 0  ·  **category**: hazard-avoid
- **theme skin**: 👾 enemy  🌋 lava  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** the optimal path must detour around the lava — NOW load-bearing (hazard blocks every shortest path)

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, hazards
- **oracle solution length**: 13
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `hazard_present` | ✅ load-bearing | ablation | forces a detour (13->11 when removed) |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
............
...^.......^
..........G.
.^....#.^...
.@^...#.....
.#.......^..
...#...#....
............
......#.....
............
```
# gather every gem, slog through the mud, then reach the goal

- **substrate**: grid  ·  **seed**: 0  ·  **category**: combo
- **theme skin**: 👾 enemy  ☠️ hazard  💎 gem  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** collect tour + forced mud crossing + goal

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, pickups, mud
- **oracle solution length**: 35
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `mud_present` | ✅ load-bearing | ablation-ticks | terrain changes ticks-to-win (38->35 as floor) |
| `collect_n` | ✅ load-bearing | presence | objective-enforced |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |
| `stage_order` | ✅ load-bearing | permute | multi-stage quest; order enforced by the win predicate |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
..........#*
.........#..
........#...
......#%%%.G
......#.#...
.#..*....#..
...#...#..#.
...........#
......#.....
............
........#...
.....#....#.
.#.#...@#...
...........*
```
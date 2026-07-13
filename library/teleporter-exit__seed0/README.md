# use the teleporter to reach the exit

- **substrate**: grid  ·  **seed**: 0  ·  **category**: teleporter
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** a portal is only load-bearing if it's the shortest route — usually cosmetic in a connected grid

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, hazards, teleporters
- **oracle solution length**: 10
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `teleporter_used` | ✅ load-bearing | ablation | a real shortcut: optimal path 10->11 when removed |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
............
............
..........G.
......#O....
.@....#.....
.#..........
...#...#....
..^....^....
......#.....
O...........
```
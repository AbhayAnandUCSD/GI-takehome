# use the teleporter to reach the exit

- **substrate**: grid  ·  **seed**: 0  ·  **category**: teleporter
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** a portal is only load-bearing if it's the shortest route — usually cosmetic in a connected grid

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, hazards, teleporters
- **oracle solution length**: 15
- **agent**: False (timeout)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `teleporter_used` | ✅ load-bearing | ablation | the shortcut was the only route |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
O...........
............
............
......#.....
......#.....
.#......^@..
...#...#.^..
............
.#....#.....
#.#.........
OG.#....#...
#.#.........
```
# a maze where the teleporter is the only way through the walls to the goal

- **substrate**: grid  ·  **seed**: 0  ·  **category**: adversarial-cosmetic
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** here the portal IS the only route -> load-bearing

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, teleporters
- **oracle solution length**: 25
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
O#.......#.....
.#.#####.###.##
.#.....#.....#O
.###.#.#######G
...#.#.....#.#.
##.#.#####.#.##
.#.#.#.....#.#.
.#.#.#.#####.#.
...#.#.....#...
.###.#####.###.
.#...#@....#.#.
.#####.#####.#.
.......#.......
```
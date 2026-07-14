# use the teleporter to reach the sealed exit

- **substrate**: grid  ·  **seed**: 1  ·  **category**: teleporter
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** the goal is walled in a pocket whose only entrance is the portal

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, teleporters
- **oracle solution length**: 10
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
O...........#..
..#..#.....#.#.
.#........#OG#.
......#....#.#.
.........##.#..
...............
.##@......#....
...#...........
.....##....#...
..##...#.......
......#.....#..
...............
```
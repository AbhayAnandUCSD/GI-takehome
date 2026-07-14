# push the crate box out of the way to reach the exit

- **substrate**: grid  ·  **seed**: 0  ·  **category**: sokoban
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** a box sits on a 1-wide cut with a shove-pocket; box->wall ablation -> unsolvable

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, boxes
- **oracle solution length**: 13
- **agent**: False (timeout)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `box_push` | ✅ load-bearing | ablation | removing the affordance makes it unsolvable |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
................
................
............#..#
........#....##.
...........#.#..
.#..........#...
......#....#....
.....@....#...#.
.......#.#..#...
.#....#.$....##.
.......#.#.....G
........#.......
```
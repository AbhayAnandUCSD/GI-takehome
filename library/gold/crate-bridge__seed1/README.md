# shove the block onto the plate, then cross to the goal

- **substrate**: grid  ·  **seed**: 1  ·  **category**: sokoban
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** sokoban gate is load-bearing by construction

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, doors_keys, buttons, boxes
- **oracle solution length**: 49
- **agent**: False (timeout)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `button_gates_door` | ✅ load-bearing | witness-usage | affordance is a sub-goal; event fired=True |
| `box_push` | ✅ load-bearing | ablation | removing the affordance makes it unsolvable |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |
| `stage_order` | ✅ load-bearing | permute | multi-stage quest; order enforced by the win predicate |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
.............bk
..#.##........k
.#...........#.
......#........
......#..##.#..
........#.##.#.
.##....#..#...#
...#..$..D..G..
.#...#.#..##..#
..###.###.##.#.
......#..#..#..
.....##........
...#...........
.@DD..#...#.#..
...............
```
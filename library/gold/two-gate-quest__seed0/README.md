# a locked-door puzzle: two keys and two locked doors, then reach the exit

- **substrate**: grid  ·  **seed**: 0  ·  **category**: multi-gate
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** both gates jointly separate agent from exit, so both keys are required

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, doors_keys
- **oracle solution length**: 32
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `key_gates_door` | ✅ load-bearing | witness-usage | affordance is a sub-goal; event fired=True |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |
| `stage_order` | ✅ load-bearing | permute | multi-stage quest; order enforced by the win predicate |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
k..#.....#....
..D...G...#...
...#.....#....
..#.#...#...#.
.....#.#......
.....##..#....
..............
....#.........
..............
..#...........
..#..#....#...
.....##.......
.#.#......##.@
..............
```
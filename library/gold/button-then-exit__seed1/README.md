# step on the button to open the gate, then reach the goal

- **substrate**: grid  ·  **seed**: 1  ·  **category**: staged-quest
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** the button-door gates the exit AND the order (button THEN goal) holds

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, buttons
- **oracle solution length**: 54
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `button_gates_door` | ✅ load-bearing | witness-usage | affordance is a sub-goal; event fired=True |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |
| `stage_order` | ✅ load-bearing | permute | multi-stage quest; order enforced by the win predicate |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
.#..........b
#.#..#.......
...#.#.......
...G#.#...#..
.......#.....
D...###......
.#...#.....#.
.##.#....#...
...##........
....#...##...
...#...##..#.
.#...#.......
..#.....#....
.....@.......
```
# step on the button to open the gate, then reach the goal

- **substrate**: grid  ·  **seed**: 0  ·  **category**: staged-quest
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** the button-door must gate the exit AND the stage order (button THEN goal) must hold

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, hazards, buttons, enemies
- **oracle solution length**: 65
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
...........E...
.......#.......
.......#.......
.......#.......
.......#......G
.......#.......
.......#.......
.##############
D......#......b
.......#.......
.......#.......
.......#.......
..^............
.^@....#.......
.......#.......
```
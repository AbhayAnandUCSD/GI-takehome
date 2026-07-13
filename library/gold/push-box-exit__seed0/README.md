# push the boxes out of the way to reach the exit

- **substrate**: grid  ·  **seed**: 0  ·  **category**: sokoban
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** a box must block the only path so pushing is required — NOW load-bearing by construction (shove-into-pocket sokoban gate)

- **shipped**: True (attempts: 1)
- **mechanics present**: walls, boxes
- **oracle solution length**: 11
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
..............
..##.@........
.######.######
.$.#..........
#G##..........
.###....$.....
..##..........
..##..........
..##$.........
..#...........
```
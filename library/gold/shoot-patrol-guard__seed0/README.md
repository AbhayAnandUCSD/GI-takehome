# shoot the patrolling guard, then reach the exit

- **substrate**: grid  ·  **seed**: 0  ·  **category**: aim-shoot
- **theme skin**: 💂 guard  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** a MOVING shootable guard needs a timed lead shot; the complete oracle certifies the hit

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, enemies, ranged
- **oracle solution length**: 9
- **agent**: False (dead)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `shoot_target` | ✅ load-bearing | ablation | removing the affordance makes it unsolvable |
| `patrol_enemy` | ❓ unknown | ablation | ablated status unsolvable |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |
| `stage_order` | ✅ load-bearing | permute | multi-stage quest; order enforced by the win predicate |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
##########
#........#
#@.......#
#.......G#
#..E.....#
#........#
##########
```
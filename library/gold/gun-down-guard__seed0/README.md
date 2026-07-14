# gun down the guard blocking the corridor, then reach the exit

- **substrate**: grid  ·  **seed**: 0  ·  **category**: aim-shoot
- **theme skin**: 💂 guard  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** a stationary guard seals the only corridor (contact = death) until shot; no shooting -> unsolvable

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, hazards, enemies, ranged
- **oracle solution length**: 14
- **agent**: False (timeout)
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
############
#.....#....#
#.....#....#
#.....#....#
#.....#....#
#@....#...G#
#.....#....#
#.....E....#
#.....#^...#
#.....#...^#
############
```
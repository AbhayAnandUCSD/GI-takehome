# shoot the switch across the lava, then reach the exit

- **substrate**: grid  ·  **seed**: 0  ·  **category**: aim-shoot
- **theme skin**: 👾 enemy  🌋 lava  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** the switch is walk-unreachable behind lava and hittable only by an OBLIQUE mouse-aim; ablate all shooting -> unsolvable -> the aim channel is load-bearing

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, hazards, doors_keys, ranged
- **oracle solution length**: 15
- **agent**: False (timeout)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `shoot_target` | ✅ load-bearing | ablation | removing the affordance makes it unsolvable |
| `hazard_present` | 🟡 semantic-mismatch | presence | intent wants CROSSING a lethal hazard (unsatisfiable in grid) — hazards can only force a detour |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |
| `stage_order` | ✅ load-bearing | permute | multi-stage quest; order enforced by the win predicate |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
###########
##S#.#....#
#.^..#....#
#....#....#
#@...D...G#
#....#....#
#....#....#
#....#....#
###########
```
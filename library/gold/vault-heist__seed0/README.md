# the vault heist: shoot the switch, grab the loot, and escape

- **substrate**: grid  ·  **seed**: 0  ·  **category**: combo
- **theme skin**: 👾 enemy  ☠️ hazard  🏆 treasure  💰 treasure  🤖 agent

> **Hypothesis (what this tests & why):** aim-shoot gate + carry/collect + escape

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, hazards, doors_keys, ranged
- **oracle solution length**: 15
- **agent**: False (timeout)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `shoot_target` | ✅ load-bearing | ablation | removing the affordance makes it unsolvable |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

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
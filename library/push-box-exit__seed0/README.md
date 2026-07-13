# push the boxes out of the way to reach the exit

- **substrate**: grid  ·  **seed**: 0  ·  **category**: sokoban
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** a box should block the only path so pushing is required — KNOWN remaining bug: boxes are placed off-path (cosmetic)

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, carry, boxes
- **oracle solution length**: 17
- **agent**: True (win)
- **coherent**: ❌ NO — box_push is cosmetic: solvable in 17 with affordance removed (bypassable)

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `box_push` | ❌ COSMETIC | ablation | solvable in 17 with affordance removed (bypassable) |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
............
####.#######
.$.....#...@
.Gi....#....
.$.....#....
.......#....
............
.......#....
...$...#....
.......#...x
```
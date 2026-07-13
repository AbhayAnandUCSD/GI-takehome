# a robber hunts you through the maze to the exit

- **substrate**: grid  ·  **seed**: 0  ·  **category**: chase-enemy
- **theme skin**: 🦹 robber  ☠️ hazard  🪙 coin  🏁 exit  🥷 thief

> **Hypothesis (what this tests & why):** a homing chaser should force a detour/wait — KNOWN gap: enemies rarely intersect the optimal path

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, enemies
- **oracle solution length**: 21
- **agent**: True (win)
- **coherent**: ❌ NO — chase_enemy is cosmetic: no effect on the optimal path (len 21==21)

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `chase_enemy` | ❌ COSMETIC | ablation | no effect on the optimal path (len 21==21) |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
E#.#......@#
.#.#.#####.#
.#...#...#.#
.#####.#.#.#
...#...#...#
##.#.#####.#
.#.#.#...#.#
.#G#.#.#.#.#
.....#.#...#
############
```
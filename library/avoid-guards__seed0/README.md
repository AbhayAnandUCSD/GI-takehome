# navigate the corridors avoiding the patrolling guards to the exit

- **substrate**: grid  ·  **seed**: 0  ·  **category**: patrol-enemy
- **theme skin**: 💂 guard  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** a patrol should threaten the solution in space-time

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, enemies
- **oracle solution length**: 10
- **agent**: True (win)
- **coherent**: ❌ NO — patrol_enemy is cosmetic: no effect on the optimal path (len 10==10)

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `patrol_enemy` | ❌ COSMETIC | ablation | no effect on the optimal path (len 10==10) |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
.E.E..........
.#.#.#.#.#.#.#
.........@....
.#.#.#.#.#.#.#
..............
.#.#.#.#.#.#.#
..............
.#.#.#.#.#.#.#
..E..G........
.#.#.#.#.#.#.#
```
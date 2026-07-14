# navigate the corridors avoiding the patrolling guards to the exit

- **substrate**: grid  ·  **seed**: 0  ·  **category**: patrol-enemy
- **theme skin**: 💂 guard  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** a patrol paces a chokepoint in space-time, forcing a wait/detour

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, enemies
- **oracle solution length**: 14
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `patrol_enemy` | ✅ load-bearing | ablation | forces a detour (14->13 when removed) |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
................
.#.#.#.#.#.#.#.#
................
.#.#.#.#.#.#.#.#
................
.#.#.#.#.#.#.#.#
................
.#.#.#.#.#.#.#.#
G..E............
.#.#.#.#.#.#@#.#
................
.#.#.#.#.#.#.#.#
................
.#.#.#.#.#.#.#.#
```
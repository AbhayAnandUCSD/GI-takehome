# a portal connecting two halves of a room with a goal to reach

- **substrate**: grid  ·  **seed**: 0  ·  **category**: adversarial-cosmetic
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🌀 portal  🤖 agent

> **Hypothesis (what this tests & why):** a portal is only load-bearing if it is the shortest route; in a connected grid it is usually COSMETIC (honestly labelled)

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, teleporters
- **oracle solution length**: 12
- **agent**: False (timeout)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `teleporter_used` | ✅ load-bearing | ablation | the shortcut was the only route |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
O...............
.#######.#######
.........@...##.
.............##.
.............##.
.............##.
................
#............##.
O#...........##.
G##############.
.#...........##.
#............##.
```
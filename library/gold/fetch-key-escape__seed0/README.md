# fetch the key, open the gate, and escape the dungeon

- **substrate**: grid  ·  **seed**: 0  ·  **category**: key-door
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** classic fetch-quest; the key is load-bearing on the only route

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, doors_keys
- **oracle solution length**: 46
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `key_gates_door` | ✅ load-bearing | ablation | removing the affordance makes it unsolvable |
| `multi_room` | ✅ load-bearing | presence | structural |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
.........k#..
.........#...
........#....
....#..#.....
...#..#.#....
.....#...#...
..#.#........
...#......#..
..D..........
.@.#......#..
....#.#....#G
...#....#....
..#..........
```
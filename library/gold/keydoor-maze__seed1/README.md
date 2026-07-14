# a maze where I grab the key, unlock the door, and reach the exit

- **substrate**: grid  ·  **seed**: 1  ·  **category**: key-door
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** the key gates the exit — ablate keys (door stays shut) -> unsolvable

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, doors_keys
- **oracle solution length**: 128
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `key_gates_door` | ✅ load-bearing | ablation | removing the affordance makes it unsolvable |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
...#..D#.......
##.#.#.#######.
.#.G.#.........
.#############.
...#.........#.
.###.#.#######.
.....#...#.....
.#######.#.####
.#kk...#.#.D...
.#####.#.#####.
.#...#.#.....#.
.#.#.#.###.###.
...#.....#...@.
###############
```
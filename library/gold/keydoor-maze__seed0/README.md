# a maze where I grab the key, unlock the door, and reach the exit

- **substrate**: grid  ·  **seed**: 0  ·  **category**: key-door
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** the key must gate the exit — ablating it must make the goal unreachable, else it's a cosmetic key (this is the fix)

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, hazards, doors_keys
- **oracle solution length**: 85
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `key_gates_door` | ✅ load-bearing | witness-usage | affordance is a sub-goal; event fired=True |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
.#....k#.....#
.#.#####.###.#
.#...#...^.#.#
.###.#D#####.#
G..#.#.#.#...#
##.#.#.#.#.###
.#.#.#.@^#...#
.#.#.#.#####.#
...#...#.....#
.#######.###.#
.........#...#
##############
```
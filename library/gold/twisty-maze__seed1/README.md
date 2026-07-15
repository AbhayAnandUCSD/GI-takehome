# a big twisty maze with dead ends, find the way out to the exit

- **substrate**: grid  ·  **seed**: 1  ·  **category**: reach-goal
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** a perfect maze has exactly one path (non-trivial witness)

- **shipped**: True (attempts: 0)
- **mechanics present**: walls
- **oracle solution length**: 111
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
...#...#...@.....#
##.#.#.#########.#
.#...#......G..#.#
.#############.#.#
.....#.......#.#.#
.#####.#.#####.#.#
.#.....#.......#.#
.#.#############.#
.#.....#.........#
.#####.#########.#
.......#.....#...#
.#######.###.#.###
.....#...#...#...#
####.#.###.#####.#
.....#...#.....#.#
.#######.#####.#.#
.........#.......#
##################
```
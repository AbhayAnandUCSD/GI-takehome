# cross the icy frozen maze, sliding across the slippery ice to the exit

- **substrate**: grid  ·  **seed**: 0  ·  **category**: floor-ice
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** ice must force a slide the solution rides — ablate ice->wall and the forced crossing is unsolvable

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, ice
- **oracle solution length**: 17
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `ice_present` | ✅ load-bearing | ablation | removing the affordance makes it unsolvable |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
.#...........#
##.#######.###
.#...#.~~#...#
.#####.#~###.#
...#...#~~...#
##.#.#######.#
.#.#.#...#...#
.#.#G#.#.#@###
.....#.#.....#
##############
```
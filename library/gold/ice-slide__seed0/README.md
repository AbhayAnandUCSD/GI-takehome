# cross the icy frozen maze, sliding across the slippery ice to the exit

- **substrate**: grid  ·  **seed**: 0  ·  **category**: floor-ice
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** an ice slide-shortcut (1 tick vs N walked); ablate ice->floor and ticks-to-win changes -> load-bearing

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, ice
- **oracle solution length**: 38
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `ice_present` | ✅ load-bearing | ablation-ticks | terrain changes ticks-to-win (38->40 as floor) |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
.#.......#...
.#.#####.###.
.#..@..#.....
.###.#.#####.
...#.#.....#.
##.#.#####.#.
G#.#.#.....#.
.#.#.#.#####.
...#.#.~~..#.
.###.#####.#.
.#...#.....#.
.#####.#####.
.......#.....
#############
```
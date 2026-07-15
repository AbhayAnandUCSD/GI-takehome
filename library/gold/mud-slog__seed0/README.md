# slog through the muddy swamp bog to reach the exit

- **substrate**: grid  ·  **seed**: 0  ·  **category**: floor-mud
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** a forced mud crossing costs extra ticks; ablate mud->floor and the clock drops

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, mud
- **oracle solution length**: 31
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `mud_present` | ✅ load-bearing | ablation-ticks | terrain changes ticks-to-win (34->31 as floor) |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
.%%%..........G.
..#.............
...#............
....#...#....#..
.....#.....#....
......#.........
......##........
........#.....#.
.........#......
.#....#...#..##.
.......#.@.#.#..
............#.#.
```
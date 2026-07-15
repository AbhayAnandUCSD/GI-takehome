# cross a big open arena dotted with hazards to the far goal

- **substrate**: grid  ·  **seed**: 1  ·  **category**: hazard-avoid
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** the detour layer forces a longer safe route

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, hazards
- **oracle solution length**: 34
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `hazard_present` | 🟡 semantic-mismatch | presence | intent wants CROSSING a lethal hazard (unsatisfiable in grid) — hazards can only force a detour |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
...................
..#..#........#...@
.........#.....#...
..............##.^.
...............##.^
.......#.....#.....
.......#...##....#.
....##...#...#.....
....#.....#......#.
......^...#........
.........#...#.#...
..........#.#......
........##....#....
.#..#.......##.....
...#...............
..#.....#..........
.............##....
..G................
```
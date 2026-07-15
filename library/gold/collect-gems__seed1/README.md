# collect all the gems scattered around the rooms

- **substrate**: grid  ·  **seed**: 1  ·  **category**: collect-all
- **theme skin**: 👾 enemy  ☠️ hazard  💎 gem  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** collect_all is objective-enforced: every pickup is load-bearing

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, pickups
- **oracle solution length**: 49
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `collect_n` | ✅ load-bearing | presence | objective-enforced |
| `multi_room` | ✅ load-bearing | presence | structural |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
*...........
..#.#......*
..#.#.......
..##########
............
..#.#.......
..#.#.......
.######.####
..#.#.......
..#.#...*...
..#.#.......
....#.@.....
*.#.#.......
```
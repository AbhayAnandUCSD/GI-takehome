# carry the package to the drop point across the room

- **substrate**: grid  ·  **seed**: 0  ·  **category**: pick-and-place
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** pick-and-place is objective-enforced (item must reach target)

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, carry
- **oracle solution length**: 42
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `carry_item` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
x..............
.......#.......
.......#.......
.......#.......
..@....#.......
.#######.######
.......#.......
.......#.......
.......#.......
.......#...i...
.......#.......
.......#.......
.......#.......
```
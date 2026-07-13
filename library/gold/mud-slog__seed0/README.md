# slog through the muddy swamp to reach the exit

- **substrate**: grid  ·  **seed**: 0  ·  **category**: floor-mud
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** mud must be a forced crossing on the only path; each step into mud costs 2 ticks (slow)

- **shipped**: True (attempts: 0)
- **mechanics present**: walls, mud
- **oracle solution length**: 18
- **agent**: True (win)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `mud_present` | ✅ load-bearing | ablation | removing the affordance makes it unsolvable |
| `reach_goal` | ✅ load-bearing | presence | objective-enforced |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

## Layout
```
.#............
..#...........
G..#........@.
%.#.........#.
%#...#........
%....#........
..............
....#.........
..............
..............
```
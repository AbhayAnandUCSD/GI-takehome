# jump over the lava pit to reach the flag

- **substrate**: platformer  ·  **seed**: 0  ·  **category**: reach-goal
- **theme skin**: 👾 enemy  🌋 lava  🪙 coin  🚩 flag  🤖 agent

> **Hypothesis (what this tests & why):** positive-only physics; KNOWN bug: platformer lava sits in gaps that already kill (inert)

- **shipped**: True (attempts: 1)
- **mechanics present**: —
- **oracle solution length**: 56
- **agent**: False (timeout)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `hazard_present` | ❓ unknown | positive-only | positive-only substrate; coherence not audited |
| `reach_goal` | ❓ unknown | positive-only | positive-only substrate; coherence not audited |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

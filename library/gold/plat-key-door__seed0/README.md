# grab the key to open the locked door before the flag

- **substrate**: platformer  ·  **seed**: 0  ·  **category**: key-door
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🚩 flag  🤖 agent

> **Hypothesis (what this tests & why):** positive-only: coherence necessity is reported unknown, never a false proof

- **shipped**: True (attempts: 2)
- **mechanics present**: —
- **oracle solution length**: 97
- **agent**: False (timeout)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `key_gates_door` | ❓ unknown | positive-only | positive-only substrate; coherence not audited |
| `reach_goal` | ❓ unknown | positive-only | positive-only substrate; coherence not audited |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

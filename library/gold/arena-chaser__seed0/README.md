# a chaser hunts you while you line up the shot on the enemy

- **substrate**: heading  ·  **seed**: 0  ·  **category**: twin-stick
- **theme skin**: 👾 enemy  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** the chaser should pressure the agent while it repositions to fire

- **shipped**: True (attempts: 0)
- **mechanics present**: —
- **oracle solution length**: 49
- **agent**: False (timeout)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `hit_target` | ❓ unknown | positive-only | present; necessity not provable on a positive-only oracle (ablation can only prove cosmetic here) |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

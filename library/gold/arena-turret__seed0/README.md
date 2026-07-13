# navigate around the cover and shoot the turret in the arena

- **substrate**: heading  ·  **seed**: 0  ·  **category**: twin-stick
- **theme skin**: 🛸 drone  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** a mobile agent must steer around cover, then fire — cover should be load-bearing

- **shipped**: True (attempts: 0)
- **mechanics present**: —
- **oracle solution length**: 59
- **agent**: False (timeout)
- **coherent**: ✅ yes

## Coherence verdicts (is each requested mechanic load-bearing?)

| requirement | verdict | method | detail |
|---|---|---|---|
| `arena_navigate` | ❓ unknown | positive-only | present; necessity not provable on a positive-only oracle (ablation can only prove cosmetic here) |
| `hit_target` | ❓ unknown | positive-only | present; necessity not provable on a positive-only oracle (ablation can only prove cosmetic here) |

## Files
- `play.gif` — oracle proof (left) vs agent (right)
- `level.txt` / `level.png` — the materialized world
- `spec.json` · `witness.json` · `coherence.json`

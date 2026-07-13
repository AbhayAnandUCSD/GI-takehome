# aim and fire to hit the bullseye target

- **substrate**: heading  ·  **seed**: 0  ·  **category**: aim-launch
- **theme skin**: 👾 enemy  🔥 fire  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** positive-only: target hittable on the aim grid but not by naive default aims

- **shipped**: True (attempts: 0)
- **mechanics present**: —
- **oracle solution length**: 48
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

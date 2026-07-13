# lead and shoot the moving drone with your cannon

- **substrate**: heading  ·  **seed**: 0  ·  **category**: aim-launch
- **theme skin**: 🛸 drone  ☠️ hazard  🪙 coin  🏁 exit  🤖 agent

> **Hypothesis (what this tests & why):** a moving target requires leading the shot (timing macro)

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

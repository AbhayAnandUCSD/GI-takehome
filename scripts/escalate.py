"""Escalation: take the prompts a cheap model failed to ship (or shipped
incoherent) and retry them with a stronger model (gpt-5). Reports the lift.

Usage: python scripts/escalate.py <sweep_dir> <strong_model> <max_cost> [limit]
"""
import json
import sys
from pathlib import Path

from certgym.config import RunConfig
from certgym.generation import usage
from certgym.pipeline.library_sweep import run_library_sweep

sweep_dir = Path(sys.argv[1])
strong = sys.argv[2] if len(sys.argv) > 2 else "gpt-5"
max_cost = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
limit = int(sys.argv[4]) if len(sys.argv) > 4 else None

idx = json.loads((sweep_dir / "index.json").read_text())
# failures = didn't ship, OR shipped-but-incoherent
fails, seen = [], set()
for e in idx["entries"]:
    bad = (not e.get("shipped")) or (e.get("coherence_ok") is False)
    if not bad:
        continue
    key = e.get("id") or e["prompt"]
    if key in seen:
        continue
    seen.add(key)
    fails.append({"id": e.get("id"), "prompt": e["prompt"], "substrate": e.get("substrate", "grid"),
                  "category": e.get("category", ""), "hypothesis": e.get("hypothesis", ""),
                  "was": ("rejected" if not e.get("shipped") else "incoherent")})
if limit:
    fails = fails[:limit]

print(f"escalating {len(fails)} gpt-4.1-mini failures to {strong} (cap ${max_cost})")
usage.reset()
rep = run_library_sweep(fails, RunConfig(), seeds=(0,), out_dir=sweep_dir.parent / f"escalate_{strong}",
                        use_llm=True, model=strong, play=False, max_cost=max_cost, workers=4)
s = rep["summary"]
now = {e.prompt: e for e in rep["entries"]}
recovered = sum(1 for f in fails if now.get(f["prompt"]) and now[f["prompt"]].shipped
                and (now[f["prompt"]].coherence_ok is not False))
print(json.dumps({
    "escalated": len(fails),
    "now_shipped_and_coherent": recovered,
    "recovery_rate": round(recovered / len(fails), 3) if fails else 0.0,
    "spend": s.get("spend", {}).get("total_cost"),
}, indent=2))

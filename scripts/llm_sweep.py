"""Big LLM-driven coherence sweep over the corpus. Generates real envs (no mock),
audits load-bearingness, writes a browsable library + findings. Spend-capped.

Usage: python scripts/llm_sweep.py <out_dir> <model> <max_cost> <seeds> [limit]
"""
import json
import sys
from pathlib import Path

from certgym.config import RunConfig
from certgym.generation import usage
from certgym.pipeline.library_sweep import run_library_sweep

out = Path(sys.argv[1])
model = sys.argv[2] if len(sys.argv) > 2 else "gpt-4.1-mini"
max_cost = float(sys.argv[3]) if len(sys.argv) > 3 else 40.0
nseeds = int(sys.argv[4]) if len(sys.argv) > 4 else 2
limit = int(sys.argv[5]) if len(sys.argv) > 5 else None

corpus = json.loads(Path("corpus/prompts.json").read_text())
usage.reset()
print(f"LLM sweep: {len(corpus)} prompts x {nseeds} seeds, model={model}, cap=${max_cost}")
rep = run_library_sweep(corpus, RunConfig(), seeds=tuple(range(nseeds)), out_dir=out,
                        use_llm=True, model=model, play=False, max_cost=max_cost,
                        limit=limit, workers=8)
s = rep["summary"]
print("\n===== SWEEP SUMMARY =====")
print(json.dumps({k: s[k] for k in ("n", "shipped", "ship_rate", "coherent",
       "coherence_rate", "n_cosmetic_findings", "spend", "aborted_on_budget")}, indent=2))
print("\nverdict tally:", json.dumps(s["verdict_tally"], indent=2))
print("\nby category:", json.dumps(s["by_category"], indent=2)[:2000])

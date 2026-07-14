"""Oracle search-budget sweep.

Turns the arbitrary "how hard should the oracle try before rejecting?" constant
into a measured curve. We hold a FIXED set of deliberately hard levels (generated
offline for reproducibility) and vary only the oracle's expansion budget, then
report solvable-rate and mean effort at each budget — the knee is where extra
compute stops buying coverage — the principled place to set the oracle's
expansion budget (how hard it tries before rejecting an env as too-hard).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import List

from ..config import RunConfig, SearchBudget
from ..dsl.schema import EnvSpec, Substrate
from ..engine.grid.generators import materialize
from ..engine.registry import engine_for
from ..generation.mock import mock_spec
from ..oracle.registry import oracle_for
from ..oracle.result import OracleStatus

# harder-than-average commands => bigger state spaces => a visible knee
HARD_COMMANDS = [
    "a big maze with a key and a locked door",
    "push the crates across the large room to the exit",
    "collect every gem in the sprawling rooms while dodging guards",
    "a large hazard field with a patrolling enemy and the goal far away",
    "carry the can across the big room past pushable boxes",
    "a big corridor level with two keys and two doors",
    # depth features (staged quest + reactive chaser) add new state dimensions
    "collect all the gems then reach the exit past the hazards",
    "flee through the maze while a relentless hunter chases you",
]
BUDGETS = [200, 800, 3000, 12000, 50000, 200000]


def sweep_budget(cfg: RunConfig, commands: List[str] = None,
                 budgets: List[int] = None, seeds: int = 3):
    commands = commands or HARD_COMMANDS
    budgets = budgets or BUDGETS
    substrate = Substrate.GRID
    engine_cls = engine_for(substrate)
    oracle = oracle_for(substrate)

    # fixed level set (offline + seeded => reproducible, free)
    specs: List[EnvSpec] = [mock_spec(c, s, substrate) for c in commands for s in range(seeds)]
    levels = [materialize(sp) for sp in specs]
    print(f"budget sweep over {len(levels)} fixed levels...")

    rows = []
    for b in budgets:
        budget = dataclasses.replace(cfg.budget, max_expansions=b)
        solved = expanded_total = 0
        for lv in levels:
            eng = engine_cls.instantiate(lv)
            res = oracle.solve(eng, budget)
            expanded_total += res.expanded
            if res.status == OracleStatus.SOLVABLE:
                solved += 1
        rate = solved / len(levels)
        rows.append({"budget": b, "solved": solved, "total": len(levels),
                     "solvable_rate": rate, "mean_expanded": expanded_total / len(levels)})
        print(f"  budget={b:>7}: solvable {solved}/{len(levels)} ({rate:.0%}), "
              f"mean expanded {expanded_total/len(levels):.0f}")

    out = cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    md = _render(rows)
    (out / "sweep.md").write_text(md)
    (out / "sweep.json").write_text(json.dumps(rows, indent=2))
    _plot(rows, out / "sweep.png")
    print(f"\nwrote {out/'sweep.md'} and sweep.json")
    print(md)


def _render(rows) -> str:
    lines = ["# Oracle Budget Sweep", "",
             "Solvable-rate as a function of the oracle's expansion budget, over a fixed "
             "set of hard levels. The knee is the point of diminishing returns.", "",
             "| max_expansions | solvable | rate | mean expanded |",
             "| ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append(f"| {r['budget']} | {r['solved']}/{r['total']} | "
                     f"{r['solvable_rate']:.0%} | {r['mean_expanded']:.0f} |")
    return "\n".join(lines) + "\n"


def _plot(rows, path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    xs = [r["budget"] for r in rows]
    ys = [r["solvable_rate"] * 100 for r in rows]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(xs, ys, "o-", color="#4a90d9")
    ax.set_xscale("log")
    ax.set_xlabel("oracle expansion budget (log)")
    ax.set_ylabel("solvable rate (%)")
    ax.set_title("Oracle budget vs. certified-solvable rate")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)

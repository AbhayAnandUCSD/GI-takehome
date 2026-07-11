"""Platformer showcase — the 'wow' layer that reuses the exact same certify gate.

Only the oracle changes (complete BFS -> witness-based forward-sim); the pipeline,
the checks, the recorder and the metrics are all unchanged. This is the payoff of
the oracle-agnostic design. We render the oracle's own witness trajectory as a
GIF ("here is proof the physics level is beatable"), report a solvable-rate that
is an honest LOWER BOUND, and sweep the search budget where it matters most.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import List

from ..config import RunConfig
from ..dsl.schema import Substrate
from ..engine.registry import engine_for
from ..generation.repair import generate_and_certify
from ..metrics.funnel import build_funnel
from ..oracle.registry import oracle_for
from ..oracle.result import OracleStatus
from ..recording.gif import save_gif
from ..recording.recorder import record_actions

SHOWCASE = [
    "a platformer dash to the exit flag",
    "jump across the lava pits to the goal",
    "leap the gaps to reach the far platform",
    "a longer run with several jumps to the exit",
    "cross the lava field to the flag",
    "a compact quick hop to the goal",
    "navigate ledges and gaps to the exit",
    "a big level with gaps, lava and a final jump to the flag",
]


def platformer_showcase(cfg: RunConfig, commands: List[str] = None, seeds: int = 1):
    commands = commands or SHOWCASE
    # bound the witness search so a hard level can't hang; force offline for a
    # deterministic, reproducible showcase (the LLM generation path is proven on grid).
    budget = dataclasses.replace(cfg.budget, max_expansions=8000)
    cfg = dataclasses.replace(cfg, budget=budget, offline=True)
    engine_cls = engine_for(Substrate.PLATFORMER)

    out = cfg.output_dir / "platformer"
    out.mkdir(parents=True, exist_ok=True)
    gif_dir = out / "gifs"
    gif_dir.mkdir(exist_ok=True)

    print(f"platformer showcase: {len(commands)} commands x {seeds} seed(s)...")
    gens = []
    for i, cmd in enumerate(commands):
        for s in range(seeds):
            g = generate_and_certify(cmd, cfg, s, substrate=Substrate.PLATFORMER)
            gens.append(g)
            status = f"SHIP witness={g.cert.solution_len}f exp={g.cert.oracle_result.expanded}" \
                if g.shipped else f"reject@{g.cert.reject_stage}"
            print(f"  [{'OK ' if g.shipped else '   '}] {cmd[:40]:40s} s{s}: {status}")
            if g.shipped:
                traj = record_actions(engine_cls, g.level, g.cert.witness)
                save_gif(traj.frames,
                         gif_dir / f"{i:02d}s{s}_witness_{g.spec.objective.type.value}.gif", fps=20)

    shipped = [g for g in gens if g.shipped]
    funnel = build_funnel([g.cert for g in gens])
    lengths = [g.cert.solution_len for g in shipped]
    exps = [g.cert.oracle_result.expanded for g in shipped]
    md = _render_platformer(funnel, shipped, gens, lengths, exps)
    (out / "metrics_platformer.md").write_text(md)
    print(f"\nshipped {len(shipped)}/{len(gens)} platformer envs. wrote {out/'metrics_platformer.md'}")
    print(md)

    _sweep(cfg, out)


def _render_platformer(funnel, shipped, gens, lengths, exps) -> str:
    n = len(gens)

    def avg(xs):
        return sum(xs) / len(xs) if xs else 0
    lines = [
        "# Platformer (physics) — Certification Metrics", "",
        f"**{len(shipped)}/{n} shipped** via the witness-based forward-sim oracle. "
        "Solvable-rate here is an **honest lower bound**: the oracle only ships levels for which "
        "it holds a replayable trajectory; it never claims a level is unsolvable.", "",
        "## Funnel", "", "| stage | reached | passed |", "| --- | ---: | ---: |",
    ]
    from ..metrics.funnel import STAGE_ORDER
    for st in STAGE_ORDER:
        lines.append(f"| {st} | {funnel.reached.get(st,0)} | {funnel.passed.get(st,0)} |")
    lines.append(f"| **shipped** | | **{funnel.shipped}** |")
    lines += [
        "", "## Oracle (witness search)", "",
        f"- mean witness length: **{avg(lengths):.0f} frames**",
        f"- mean nodes expanded: **{avg(exps):.0f}**",
        f"- every shipped level's witness was replayed and verified to reach the goal.",
    ]
    return "\n".join(lines) + "\n"


def _sweep(cfg: RunConfig, out: Path):
    """The witness oracle is where the budget sweep is most meaningful."""
    from ..engine.compose import materialize
    from ..generation.mock import mock_spec

    specs = [mock_spec(c, s, Substrate.PLATFORMER) for c in SHOWCASE for s in range(2)]
    levels = [materialize(sp) for sp in specs]
    engine_cls = engine_for(Substrate.PLATFORMER)
    oracle = oracle_for(Substrate.PLATFORMER)
    budgets = [50, 150, 500, 2000, 8000]
    rows = []
    for b in budgets:
        bd = dataclasses.replace(cfg.budget, max_expansions=b)
        solved = 0
        for lv in levels:
            eng = engine_cls.instantiate(lv)
            if oracle.solve(eng, bd).status == OracleStatus.SOLVABLE:
                solved += 1
        rows.append((b, solved, len(levels)))
        print(f"  sweep budget={b:>5}: solvable {solved}/{len(levels)}")
    md = ["# Platformer Oracle Budget Sweep", "",
          "| max_expansions | solvable | rate |", "| ---: | ---: | ---: |"]
    for b, s, t in rows:
        md.append(f"| {b} | {s}/{t} | {s/t:.0%} |")
    (out / "sweep_platformer.md").write_text("\n".join(md) + "\n")

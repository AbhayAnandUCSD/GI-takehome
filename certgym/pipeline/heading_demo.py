"""Heading (aim-launch) showcase — the mouse-delta AIM channel, same certify gate.

QUARANTINED like the platformer demo: it drives certify() + build_funnel() +
record_actions()/side_by_side() (all substrate-agnostic) and reports ONE
substrate-local metric. It deliberately NEVER calls coverage()/derive_mechanics()
(those read grid-only Level fields), which is why heading is a separate entrypoint
and not routed through the grid-shaped run_single/run_batch path.

The side-by-side GIF is the qualitative payoff: LEFT = the oracle's proof witness
(a clean arc onto the bullseye) vs RIGHT = the reactive HeadingPolicy agent, which
aims straight-line-with-loft and so under/overshoots the shots the oracle nails.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import List, Optional

from ..agent.policy import ArenaPolicy, HeadingPolicy
from ..config import RunConfig
from ..dsl.schema import Substrate
from ..engine.registry import engine_for
from ..engine.types import Action
from ..generation.repair import generate_and_certify
from ..metrics.funnel import STAGE_ORDER, build_funnel
from ..recording.gif import save_gif, side_by_side
from ..recording.recorder import record_actions

SHOWCASE = [
    "hit the bullseye with an arrow",
    "launch a cannonball at the distant target",
    "a precise sniper shot at a small far target",
    "a windy archery range, hit the target",
    "an easy point-blank cannon shot",
    "a moon-gravity floaty shot at the target",
    "lead the moving target with an arrow",          # Phase 2a: timed shot (t-fold)
    "hit the flying drone",                          # Phase 2a
    "cornhole beanbag toss into the drop zone",      # Phase 2b: top-down loft (deltaY = loft)
    "lob into the landing zone in low gravity",      # Phase 2b
    "twin-stick: flank the target behind cover",     # Phase 3: navigate + aim + fire
    "tank arena, hunt the target while a drone chases you",  # Phase 3: + reactive chaser
]


def _agent_actions(engine_cls, level, policy, cap: int) -> List[Action]:
    """Roll out a reactive policy off the observation; return the action list."""
    eng = engine_cls.instantiate(level)
    obs = eng.reset()
    acts: List[Action] = []
    for _ in range(cap):
        a = policy.act(obs)
        acts.append(a)
        sr = eng.step(a)
        obs = sr.obs
        if sr.done:
            break
    return acts


def heading_showcase(cfg: RunConfig, commands: Optional[List[str]] = None, seeds: int = 1,
                     single_command: Optional[str] = None):
    engine_cls = engine_for(Substrate.HEADING)
    out = cfg.output_dir / "heading"
    out.mkdir(parents=True, exist_ok=True)
    gif_dir = out / "gifs"
    gif_dir.mkdir(exist_ok=True)

    if single_command is not None:
        commands, seeds, force_offline = [single_command], 1, False   # allow the LLM path
    else:
        commands = commands or SHOWCASE
        force_offline = True                                          # deterministic batch
    run_cfg = dataclasses.replace(cfg, offline=True) if force_offline else cfg

    print(f"heading showcase: {len(commands)} command(s) x {seeds} seed(s)"
          f"{' (LLM path)' if not force_offline and not run_cfg.offline else ''}...")
    gens, agent_wins = [], 0
    for i, cmd in enumerate(commands):
        for s in range(seeds):
            g = generate_and_certify(cmd, run_cfg, s, substrate=Substrate.HEADING)
            gens.append(g)
            if not g.shipped:
                print(f"  [   ] {cmd[:38]:38s} s{s}: reject@{g.cert.reject_stage}")
                continue
            oracle_traj = record_actions(engine_cls, g.level, g.cert.witness)
            policy = ArenaPolicy() if g.level.world_plane == "topdown_arena" else HeadingPolicy()
            agent_acts = _agent_actions(engine_cls, g.level, policy, g.level.horizon)
            agent_traj = record_actions(engine_cls, g.level, agent_acts)
            agent_wins += int(agent_traj.success)
            side_by_side(
                oracle_traj, agent_traj,
                gif_dir / f"{i:02d}s{s}_aim.gif",
                labels=(f"oracle {g.cert.solution_len}f (HIT)",
                        f"agent {'HIT' if agent_traj.success else 'MISS'}"),
                fps=20)
            print(f"  [OK ] {cmd[:38]:38s} s{s}: SHIP witness={g.cert.solution_len}f "
                  f"exp={g.cert.oracle_result.expanded}  agent={'HIT' if agent_traj.success else 'miss'}")

    shipped = [g for g in gens if g.shipped]
    funnel = build_funnel([g.cert for g in gens])
    md = _render_md(funnel, gens, shipped, agent_wins)
    (out / "metrics_heading.md").write_text(md)
    print(f"\nshipped {len(shipped)}/{len(gens)} heading envs · agent solved {agent_wins}/{len(shipped)}. "
          f"wrote {out/'metrics_heading.md'} + GIFs in {gif_dir}")
    print(md)


def _render_md(funnel, gens, shipped, agent_wins) -> str:
    n = len(gens)

    def avg(xs):
        return sum(xs) / len(xs) if xs else 0
    lengths = [g.cert.solution_len for g in shipped]
    exps = [g.cert.oracle_result.expanded for g in shipped]
    lines = [
        "# Heading (aim-launch) — Certification Metrics", "",
        f"**{len(shipped)}/{n} shipped** through the SAME certify gate as grid + platformer, on a "
        "genuinely different interaction model: the agent aims (mouse deltaX/deltaY) and fires a "
        "ballistic projectile at a code-defined target. Positive-only oracle -> solvable-rate is an "
        "**honest lower bound**.", "",
        "## Funnel", "", "| stage | reached | passed |", "| --- | ---: | ---: |",
    ]
    for st in STAGE_ORDER:
        lines.append(f"| {st} | {funnel.reached.get(st,0)} | {funnel.passed.get(st,0)} |")
    lines.append(f"| **shipped** | | **{funnel.shipped}** |")
    lines += [
        "", "## Oracle (aim-grid search) vs agent", "",
        f"- mean witness length: **{avg(lengths):.0f} frames**",
        f"- mean nodes expanded: **{avg(exps):.0f}** (the launch search is near-degenerate)",
        f"- **agent success: {agent_wins}/{len(shipped)}** — the reactive HeadingPolicy aims "
        "straight-line-with-loft (no ballistic model), so it misses arcs the oracle proves hittable. "
        "That oracle(100%)->agent gap is the training signal.",
    ]
    return "\n".join(lines) + "\n"

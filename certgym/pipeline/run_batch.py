"""Batch orchestrator: commands -> generate -> certify -> play -> measure.

Produces the headline deliverables: a metrics funnel (validity / solvability /
repair-lift / agent-success), diversity numbers, demonstration GIFs (oracle
witness beside the agent's attempt), a machine-readable ledger of every
(env, goal, reward) triple, and a concrete RM-bridge sample — the per-step
(frame, state, reward) tuples that are exactly the labelled data GI wants.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

import imageio.v2 as imageio
from PIL import Image

from ..config import RunConfig
from ..dsl.schema import Substrate, derive_mechanics
from ..engine.registry import engine_for
from ..generation.llm_client import LLMClient
from ..generation.repair import GenResult, generate_and_certify
from ..metrics.diversity import coverage, spec_distance
from ..metrics.funnel import build_funnel, compute_repair_lift
from ..metrics.table import render_markdown
from ..recording.gif import save_gif, side_by_side
from ..recording.recorder import record_actions


@dataclass
class EnvOutcome:
    gen: GenResult
    agent_success: Optional[bool] = None
    agent_steps: int = 0
    agent_reason: str = ""


@dataclass
class BatchReport:
    outcomes: List[EnvOutcome]
    markdown: str
    out_dir: Path


def run_batch(commands: List[str], cfg: RunConfig, *, n_seeds: int = 1,
              play: bool = True, save_samples: int = 8, workers: int = 6,
              substrate: Substrate = Substrate.GRID,
              progress: Callable[[str], None] = print) -> BatchReport:
    from ..agent.loop import run_episode
    from ..agent.policy import GreedyPolicy

    tasks = [(cmd, seed) for cmd in commands for seed in range(n_seeds)]
    client = LLMClient(cfg)
    progress(f"generating + certifying {len(tasks)} envs "
             f"({'offline mock' if not client.available else cfg.model}, {workers} workers)...")

    def work(task):
        cmd, seed = task
        return generate_and_certify(cmd, cfg, seed, substrate=substrate, client=client)

    if workers > 1 and client.available:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            gens: List[GenResult] = list(ex.map(work, tasks))
    else:  # offline is CPU-bound; threads don't help and keep logs clean
        gens = [work(t) for t in tasks]

    engine_cls = engine_for(substrate)
    outcomes: List[EnvOutcome] = []
    for g in gens:
        oc = EnvOutcome(gen=g)
        if play and g.shipped:
            ep = run_episode(engine_cls, g.level, GreedyPolicy(), cfg)
            oc.agent_success, oc.agent_steps, oc.agent_reason = ep.success, ep.steps, ep.reason
        outcomes.append(oc)

    shipped = [o for o in outcomes if o.gen.shipped]
    progress(f"shipped {len(shipped)}/{len(outcomes)} envs.")

    # ---- metrics --------------------------------------------------------- #
    funnel = build_funnel([o.gen.cert for o in outcomes])
    first_try = sum(1 for o in shipped if o.gen.shipped_first_try)
    repair = compute_repair_lift(first_try, len(shipped), len(outcomes))
    cov = coverage([o.gen.level for o in shipped], [o.gen.spec for o in shipped])
    dist = spec_distance([o.gen.spec for o in shipped])
    attempted = sum(1 for o in shipped if o.agent_success is not None)
    solved = sum(1 for o in shipped if o.agent_success)
    agent_stats = {"attempted": attempted, "solved": solved,
                   "rate": (solved / attempted) if attempted else 0.0}

    md = render_markdown(funnel, cov, dist, agent_stats, repair,
                         title=f"Certification Metrics ({len(outcomes)} envs)")

    out = cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.md").write_text(md)
    _write_ledger(out / "records.json", outcomes)

    # ---- demonstration GIFs (diverse sample) ----------------------------- #
    gif_dir = out / "gifs"
    gif_dir.mkdir(exist_ok=True)
    for i, o in enumerate(_diverse_sample(shipped, save_samples)):
        _save_demo(engine_cls, o, gif_dir, i, cfg, progress)

    # ---- RM-bridge sample (one env's per-step tuples + frames) ----------- #
    if shipped:
        _save_rm_bridge(engine_cls, shipped[0], out / "rm_bridge", progress)

    progress(f"wrote {out/'metrics.md'} , {save_samples} demo GIFs, ledger + RM-bridge sample.")
    return BatchReport(outcomes, md, out)


# --------------------------------------------------------------------------- #
def _diverse_sample(shipped: List[EnvOutcome], k: int) -> List[EnvOutcome]:
    seen, picked, rest = set(), [], []
    for o in shipped:
        combo = frozenset(m.value for m in derive_mechanics(o.gen.level))
        (picked if combo not in seen else rest).append(o)
        seen.add(combo)
        if len(picked) >= k:
            break
    return (picked + rest)[:k]


def _save_demo(engine_cls, o: EnvOutcome, gif_dir: Path, i: int, cfg, progress):
    lvl = o.gen.level
    tag = "-".join(m.value for m in derive_mechanics(lvl)) or "nav"
    try:
        witness = record_actions(engine_cls, lvl, o.gen.cert.witness)
        from ..agent.loop import run_episode
        from ..agent.policy import GreedyPolicy
        ep = run_episode(engine_cls, lvl, GreedyPolicy(), cfg)
        agent = record_actions(engine_cls, lvl, ep.actions)
        side_by_side(witness, agent, gif_dir / f"{i:02d}_{o.gen.spec.objective.type.value}_{tag[:24]}.gif",
                     labels=("oracle (proof)", f"agent ({ep.reason})"))
    except Exception as e:  # noqa: BLE001
        progress(f"  [gif {i} skipped: {e!r}]")


def _save_rm_bridge(engine_cls, o: EnvOutcome, d: Path, progress):
    """Dump the (frame, state, event, reward, action) tuples for one env — the
    exact code-truth -> pixel labels for reward-model training."""
    d.mkdir(parents=True, exist_ok=True)
    frames_dir = d / "frames"
    frames_dir.mkdir(exist_ok=True)
    try:
        traj = record_actions(engine_cls, o.gen.level, o.gen.cert.witness)
        rows = []
        for t, frame in enumerate(traj.frames):
            fp = frames_dir / f"f{t:03d}.png"
            Image.fromarray(frame).save(fp)
            rows.append({
                "t": t,
                "frame": str(fp.relative_to(d)),
                "state": traj.states[t] if t < len(traj.states) else None,
                "event": traj.events[t - 1] if t > 0 else "reset",
                "action": traj.actions[t - 1] if t > 0 else None,
                "reward_sparse": traj.rewards[t - 1] if t > 0 else 0.0,
                "reward_dense_logged": traj.dense[t - 1] if t > 0 else 0.0,
            })
        (d / "tuples.json").write_text(json.dumps({
            "command": o.gen.command,
            "objective": o.gen.spec.objective.type.value,
            "note": "reward_sparse is the canonical training truth; reward_dense_logged is a "
                    "separate channel and is NOT an optimization target.",
            "steps": rows,
        }, indent=2))
    except Exception as e:  # noqa: BLE001
        progress(f"  [rm-bridge skipped: {e!r}]")


def _write_ledger(path: Path, outcomes: List[EnvOutcome]):
    rows = []
    for o in outcomes:
        g = o.gen
        rows.append({
            "command": g.command,
            "seed": g.spec.seed,
            "shipped": g.shipped,
            "attempts": g.attempts,
            "reject_stage": g.cert.reject_stage,
            "reject_reason": g.cert.reject_reason if not g.shipped else "",
            "objective": g.spec.objective.type.value,
            "mechanics": [m.value for m in derive_mechanics(g.level)],
            "solution_len": g.cert.solution_len,
            "oracle_expanded": g.cert.oracle_result.expanded if g.cert.oracle_result else 0,
            "agent_success": o.agent_success,
            "agent_steps": o.agent_steps,
            "spec": g.spec.to_dict(),
        })
    path.write_text(json.dumps(rows, indent=2))

"""Batch orchestrator: commands -> freeform generate -> certify -> measure.

Produces the headline deliverables: a certification funnel (validity / solvability /
repair-lift / coherence), diversity numbers, demonstration GIFs of the ORACLE's
certified proof solution, a machine-readable ledger of every (env, goal) it shipped,
and a concrete RM-bridge sample — the per-step (frame, state, reward) tuples that are
exactly the labelled data GI wants.

Generation is LLM freeform (the model draws the level, the gate certifies it), so this
needs an OPENAI_API_KEY. There is no built-in agent: the shipped artifact is the
certified env plus the oracle's proof solution — GI plugs in their own agent.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List

from PIL import Image

from ..checks.pipeline import CertResult
from ..config import RunConfig
from ..dsl.schema import Substrate, derive_mechanics
from ..engine.registry import engine_for
from ..generation.freeform import FreeformResult, generate_and_certify_freeform
from ..generation.llm_client import LLMClient
from ..metrics.diversity import coverage
from ..metrics.funnel import build_funnel, compute_repair_lift
from ..metrics.table import render_markdown
from ..recording.gif import save_gif
from ..recording.recorder import record_actions


@dataclass
class BatchReport:
    results: List[FreeformResult]
    markdown: str
    out_dir: Path


def _objective_label(level) -> str:
    """Human-readable win description from a freeform Level (staged quests included)."""
    stages = level.resolved_stages()
    leaves = [leaf for st in stages for leaf in st]
    if len(leaves) == 1:
        return leaves[0].type.value
    return " -> ".join(" & ".join(l.type.value for l in st) for st in stages)


def _cert_or_stub(r: FreeformResult) -> CertResult:
    """Freeform can fail before certify (LLM/parse error) — represent that as a
    rejected CertResult so the funnel still accounts for it."""
    if r.cert is not None:
        return r.cert
    return CertResult(shipped=False, level=r.level, stages=[],
                      reject_stage=r.reject_stage or "generate",
                      reject_reason=r.reject_reason)


def run_batch(commands: List[str], cfg: RunConfig, *, n_seeds: int = 1,
              save_samples: int = 8, workers: int = 6, rm_bridge: int = 1,
              substrate: Substrate = Substrate.GRID,
              progress: Callable[[str], None] = print) -> BatchReport:
    client = LLMClient(cfg)
    if not client.available:
        progress("freeform batch needs an API key — set OPENAI_API_KEY in .env. "
                 "(Generation is LLM-only; there is no offline path.)")
        return BatchReport([], "", cfg.output_dir)

    tasks = [(cmd, seed) for cmd in commands for seed in range(n_seeds)]
    progress(f"generating + certifying {len(tasks)} freeform envs "
             f"({cfg.model}, {workers} workers)...")

    def work(task):
        cmd, seed = task
        return generate_and_certify_freeform(cmd, cfg, seed, client=client)

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            gens: List[FreeformResult] = list(ex.map(work, tasks))
    else:
        gens = [work(t) for t in tasks]

    engine_cls = engine_for(substrate)
    shipped = [g for g in gens if g.shipped]
    progress(f"shipped {len(shipped)}/{len(gens)} envs.")

    # ---- metrics --------------------------------------------------------- #
    funnel = build_funnel([_cert_or_stub(g) for g in gens])
    first_try = sum(1 for g in shipped if g.attempts == 0)
    repair = compute_repair_lift(first_try, len(shipped), len(gens))
    cov = coverage([g.level for g in shipped], [])   # freeform has no specs
    cov["template_dist"] = {}                        # (template is a knob-era concept)

    md = render_markdown(funnel, cov, {}, agent_stats=None, repair=repair,
                         title=f"Certification Metrics ({len(gens)} freeform envs · {cfg.model})")

    out = cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.md").write_text(md)
    _write_ledger(out / "records.json", gens)

    # ---- demonstration GIFs: the ORACLE's certified proof solution ------- #
    gif_dir = out / "gifs"
    gif_dir.mkdir(exist_ok=True)
    sample = _diverse_sample(shipped, save_samples)
    for i, g in enumerate(sample):
        _save_proof(engine_cls, g, gif_dir, i, progress)

    # ---- RM-bridge: per-step (frame, state, reward) tuples ---------------- #
    # Default 1 — enough to SHOW the format without dropping thousands of PNGs on someone
    # who only wanted the funnel. Raise it (--rm-bridge N) and it stops being an example and
    # starts being a dataset; 0 skips it.
    n_rm = max(0, int(rm_bridge))
    wrote = 0
    for i, g in enumerate(_diverse_sample(shipped, n_rm) if n_rm else []):
        wrote += bool(_save_rm_bridge(engine_cls, g, rm_bridge_dir(out, i, g.command), progress))
    if wrote:
        progress(f"  rm_bridge: {wrote} env(s) of per-step tuples -> {out/'rm_bridge'}")

    # len(sample), not save_samples: the latter is the requested CAP, so a run that shipped
    # fewer envs than the cap would report GIFs it never wrote. Same reason the RM-bridge
    # clause is conditional: --rm-bridge 0 writes nothing and must not claim otherwise.
    rm_note = " + RM-bridge sample" if wrote else ""
    progress(f"wrote {out/'metrics.md'} , {len(sample)} proof GIFs, ledger{rm_note}.")
    return BatchReport(gens, md, out)


# --------------------------------------------------------------------------- #
def _diverse_sample(shipped: List[FreeformResult], k: int) -> List[FreeformResult]:
    seen, picked, rest = set(), [], []
    for g in shipped:
        combo = frozenset(m.value for m in derive_mechanics(g.level))
        (picked if combo not in seen else rest).append(g)
        seen.add(combo)
        if len(picked) >= k:
            break
    return (picked + rest)[:k]


def _save_proof(engine_cls, g: FreeformResult, gif_dir: Path, i: int, progress):
    """Save the oracle's certified proof solution as a single GIF (no agent)."""
    lvl = g.level
    tag = "-".join(m.value for m in derive_mechanics(lvl)) or "nav"
    try:
        witness = record_actions(engine_cls, lvl, g.cert.witness)
        obj = _objective_label(lvl).replace(" ", "").replace("->", "-")[:24]
        save_gif(witness.frames, gif_dir / f"{i:02d}_{obj}_{tag[:24]}.gif")
    except Exception as e:  # noqa: BLE001
        progress(f"  [gif {i} skipped: {e!r}]")


def rm_bridge_dir(out: Path, i: int, command: str) -> Path:
    """Where env `i`'s per-step tuples land.

    Index-prefixed, like _save_proof's GIFs, and for the same reason: `--seeds N` makes N
    envs PER command, all carrying the same `g.command`. Slugging on the command alone gave
    them one shared directory, so every seed but the last was silently overwritten and
    `--rm-bridge 20` quietly yielded far fewer than twenty.
    """
    from ..cli import _slug          # local: cli imports this module at call time

    return out / "rm_bridge" / f"{i:02d}_{_slug(command)}"


def save_rm_bridge(engine_cls, level, witness, command: str, d: Path,
                   progress: Callable[[str], None] = print) -> bool:
    """Dump the (frame, state, event, reward, action) tuples for ONE env — the exact
    code-truth -> pixel labels for reward-model training.

    Takes a level + witness rather than a FreeformResult so a single `certgym --command`
    run and a whole `--batch` can share it: a world is a world, wherever it came from.
    """
    d.mkdir(parents=True, exist_ok=True)
    frames_dir = d / "frames"
    try:
        # Record BEFORE touching the directory: this is the step that can throw, and a failed
        # re-run must not destroy the dataset a previous good run left here.
        traj = record_actions(engine_cls, level, list(witness))
        # Now wipe. We only overwrite f000..fNNN, so a shorter run into a dir a longer one
        # already used left orphan PNGs behind — frames referenced by no tuple, and a frame
        # count that disagreed with tuples.json. The dataset must be exactly this trajectory.
        if frames_dir.exists():
            for stale in frames_dir.glob("f*.png"):
                stale.unlink()
        frames_dir.mkdir(exist_ok=True)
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
            "command": command,
            "objective": _objective_label(level),
            "note": "reward_sparse is the canonical training truth; reward_dense_logged is a "
                    "separate channel and is NOT an optimization target.",
            "steps": rows,
        }, indent=2))
        return True
    except Exception as e:  # noqa: BLE001
        progress(f"  [rm-bridge skipped: {e!r}]")
        return False


def _save_rm_bridge(engine_cls, g: FreeformResult, d: Path, progress):
    return save_rm_bridge(engine_cls, g.level, g.cert.witness, g.command, d, progress)


def _write_ledger(path: Path, gens: List[FreeformResult]):
    rows = []
    for g in gens:
        cert = g.cert
        rows.append({
            "command": g.command,
            "seed": g.level.seed if g.level is not None else None,
            "shipped": g.shipped,
            "attempts": g.attempts,
            "reject_stage": (cert.reject_stage if cert is not None else g.reject_stage),
            "reject_reason": ("" if g.shipped else (cert.reject_reason if cert is not None else g.reject_reason)),
            "objective": _objective_label(g.level) if g.level is not None else "?",
            "mechanics": [m.value for m in derive_mechanics(g.level)] if g.level is not None else [],
            "solution_len": cert.solution_len if cert is not None else 0,
            "oracle_expanded": (cert.oracle_result.expanded if cert is not None and cert.oracle_result else 0),
        })
    path.write_text(json.dumps(rows, indent=2))

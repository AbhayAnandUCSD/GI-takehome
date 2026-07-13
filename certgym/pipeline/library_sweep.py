"""Environment-library sweep: prompt corpus -> browsable on-disk library.

For every (prompt, seed) this runs the FULL pipeline — generate -> certify ->
requirement-extract -> coherence-audit -> agent-play -> GIF — and writes one
self-contained subfolder per env so a human can open any entry and see the world,
its proof, the agent playing it, and WHY it is (in)coherent:

    library/<slug>__seed<N>/
      spec.json        the EnvSpec (intent)
      level.txt/png     the materialized layout (ascii + rendered frame)
      witness.json     the oracle's proof solution (actions)
      coherence.json   requirement DAG + per-requirement load-bearing verdicts
      play.gif         side-by-side: oracle proof | agent play
      README.md        prompt, HYPOTHESIS (what it tests + why), verdict, theme

This is the free, deterministic offline sweep (mock generator); pass use_llm=True
to route through the real LLM instead. Never routes through run_single/run_batch
(those are grid-only); it dispatches per-substrate itself.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional

from ..checks.coherence import Verdict, audit_coherence
from ..config import RunConfig
from ..dsl.schema import Substrate, derive_mechanics
from ..engine.registry import engine_for
from ..generation import usage
from ..generation.llm_client import LLMClient
from ..generation.repair import generate_and_certify
from ..oracle.registry import oracle_for
from ..requirements.extract import extract
from ..theme.skin import skin_for


@dataclass
class LibraryEntry:
    id: str
    prompt: str
    substrate: str
    seed: int
    category: str = ""
    hypothesis: str = ""
    shipped: bool = False
    reject_stage: Optional[str] = None
    reject_reason: str = ""
    attempts: int = 0
    coherence_ok: Optional[bool] = None
    coherence_reason: str = ""
    verdicts: List[dict] = field(default_factory=list)
    mechanics: List[str] = field(default_factory=list)
    expected_requirements: List[str] = field(default_factory=list)
    solution_len: int = 0
    agent_success: Optional[bool] = None
    agent_reason: str = ""
    directory: Optional[str] = None
    error: str = ""


def _slug(s: str, n: int = 48) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return s[:n] or "env"


def _verdict_dict(mv) -> dict:
    return {"requirement": mv.kind.value, "verdict": mv.verdict.value,
            "method": mv.method, "detail": mv.detail,
            "load_bearing_required": mv.load_bearing_required}


def run_library_sweep(
    corpus: List[dict], cfg: RunConfig, *, seeds=(0,), out_dir: Optional[Path] = None,
    use_llm: bool = False, model: Optional[str] = None, play: bool = True,
    limit: Optional[int] = None, max_cost: Optional[float] = None, workers: int = 1,
    progress: Callable[[str], None] = print,
) -> Dict:
    out_dir = Path(out_dir) if out_dir else (cfg.output_dir / "library")
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_cfg = replace(cfg, offline=(not use_llm), model=(model or cfg.model))
    client = LLMClient(gen_cfg)
    items = corpus[:limit] if limit else corpus
    tasks = [(it, seed) for it in items for seed in seeds]
    mode = f"LLM {gen_cfg.model}" if use_llm else "offline mock"
    progress(f"library sweep: {len(tasks)} (prompt,seed) via {mode} -> {out_dir}")

    def _safe(task):
        it, seed = task
        try:
            return _run_one(it, seed, gen_cfg, client, out_dir, play)
        except Exception as e:  # noqa: BLE001 — one bad env must not sink the sweep
            return LibraryEntry(id=_slug(it.get("prompt", "?")), prompt=it.get("prompt", "?"),
                                substrate=it.get("substrate", "grid"), seed=seed, error=repr(e))

    def _tick(done):
        n_ship = sum(1 for e in entries if e.shipped)
        n_cos = sum(1 for e in entries if e.coherence_ok is False)
        extra = f" ${usage.cost():.2f}" if use_llm else ""
        progress(f"  [{done}/{len(tasks)}] shipped={n_ship} incoherent={n_cos}{extra}")

    entries: List[LibraryEntry] = []
    aborted = False
    if use_llm and workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        chunk = max(workers * 2, workers)
        for start in range(0, len(tasks), chunk):
            if max_cost is not None and usage.over(max_cost):
                progress(f"  !! spend cap ${max_cost} reached (${usage.cost():.2f}); stopping at {start}/{len(tasks)}")
                aborted = True
                break
            with ThreadPoolExecutor(max_workers=workers) as ex:
                entries.extend(ex.map(_safe, tasks[start:start + chunk]))
            _tick(min(start + chunk, len(tasks)))
    else:
        for i, task in enumerate(tasks):
            if use_llm and max_cost is not None and usage.over(max_cost):
                progress(f"  !! spend cap ${max_cost} reached (${usage.cost():.2f}); stopping at {i}/{len(tasks)}")
                aborted = True
                break
            entries.append(_safe(task))
            if (i + 1) % 10 == 0 or i + 1 == len(tasks):
                _tick(i + 1)

    summary = summarize(entries)
    summary["aborted_on_budget"] = aborted
    summary["mode"] = mode
    spend = usage.snapshot() if use_llm else {}
    summary["spend"] = spend
    (out_dir / "index.json").write_text(json.dumps(
        {"summary": summary, "entries": [_entry_public(e) for e in entries]}, indent=2))
    progress(f"library sweep done: {summary['shipped']}/{summary['n']} shipped, "
             f"{summary['coherent']}/{summary['shipped']} coherent"
             + (f", spend ${spend.get('total_cost', 0)}" if use_llm else ""))
    return {"summary": summary, "entries": entries, "out_dir": out_dir}


def _run_one(it: dict, seed: int, cfg: RunConfig, client, out_dir: Path, play: bool) -> LibraryEntry:
    prompt = it["prompt"]
    substrate = Substrate(it.get("substrate", "grid"))
    e = LibraryEntry(id=it.get("id") or _slug(prompt), prompt=prompt,
                     substrate=substrate.value, seed=seed,
                     category=it.get("category", ""), hypothesis=it.get("hypothesis", ""),
                     expected_requirements=it.get("expected_requirements", []))

    g = generate_and_certify(prompt, cfg, seed, substrate=substrate, client=client)
    e.shipped, e.attempts = g.shipped, g.attempts
    e.reject_stage, e.reject_reason = g.cert.reject_stage, g.cert.reject_reason
    e.solution_len = g.cert.solution_len
    try:
        e.mechanics = [m.value for m in derive_mechanics(g.level)]
    except Exception:  # non-grid level
        e.mechanics = []

    if not g.shipped:
        return e

    engine_cls, oracle = engine_for(substrate), oracle_for(substrate)
    report = g.cert.coherence  # certify already ran the audit (gate on) — reuse it
    if report is None:         # gate disabled -> audit standalone for the library
        report = audit_coherence(prompt, g.level, engine_cls, oracle, cfg.budget,
                                 witness=g.cert.witness, substrate=substrate)
    e.coherence_ok, e.coherence_reason = report.ok, report.reject_reason
    e.verdicts = [_verdict_dict(v) for v in report.verdicts]

    d = out_dir / f"{e.id}__seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    e.directory = d.name
    _emit_files(d, g, report, engine_cls, cfg, e, play)
    return e


def _emit_files(d: Path, g, report, engine_cls, cfg, e: LibraryEntry, play: bool):
    from ..recording.recorder import record_actions

    (d / "spec.json").write_text(json.dumps(g.spec.to_dict(), indent=2))
    (d / "witness.json").write_text(json.dumps(
        {"len": len(g.cert.witness or []), "actions": [a.value for a in (g.cert.witness or [])]}, indent=2))
    (d / "coherence.json").write_text(json.dumps({
        "command": e.prompt, "ok": report.ok, "reason": report.reject_reason,
        "verdicts": e.verdicts,
    }, indent=2))

    # layout: ascii (grid) + a rendered frame
    eng = engine_cls.instantiate(g.level)
    eng.reset()
    ascii_map = eng.state().get("ascii")
    if ascii_map:
        (d / "level.txt").write_text(ascii_map)

    witness_traj = None
    try:
        witness_traj = record_actions(engine_cls, g.level, g.cert.witness or [])
        from PIL import Image
        Image.fromarray(witness_traj.frames[0]).save(d / "level.png")
    except Exception as ex:  # noqa: BLE001
        e.error = f"render: {ex!r}"

    if play:
        _emit_gif(d, engine_cls, g, cfg, witness_traj, e)

    (d / "README.md").write_text(_readme(g, report, e))


def _emit_gif(d: Path, engine_cls, g, cfg, witness_traj, e: LibraryEntry):
    from ..agent.loop import run_episode
    from ..agent.policy import GreedyPolicy
    from ..recording.gif import side_by_side
    from ..recording.recorder import record_actions
    try:
        ep = run_episode(engine_cls, g.level, GreedyPolicy(), cfg)
        e.agent_success, e.agent_reason = ep.success, ep.reason
        agent_traj = record_actions(engine_cls, g.level, ep.actions)
        wt = witness_traj or record_actions(engine_cls, g.level, g.cert.witness or [])
        side_by_side(wt, agent_traj, d / "play.gif",
                     labels=("oracle (proof)", f"agent ({ep.reason})"))
    except Exception as ex:  # noqa: BLE001
        e.error = (e.error + f" | gif: {ex!r}").strip(" |")


_VERDICT_ICON = {
    Verdict.SATISFIED.value: "✅ load-bearing",
    Verdict.COSMETIC.value: "❌ COSMETIC",
    Verdict.MISSING.value: "⚠️ MISSING",
    Verdict.UNKNOWN_NECESSITY.value: "❓ unknown",
    Verdict.WARN_SEMANTICS.value: "🟡 semantic-mismatch",
}


def _readme(g, report, e: LibraryEntry) -> str:
    skin = skin_for(e.prompt)
    lines = [f"# {e.prompt}", ""]
    lines.append(f"- **substrate**: {e.substrate}  ·  **seed**: {e.seed}  ·  **category**: {e.category or '—'}")
    lines.append(f"- **theme skin**: {skin['summary']}")
    if e.hypothesis:
        lines += ["", f"> **Hypothesis (what this tests & why):** {e.hypothesis}"]
    lines += ["", f"- **shipped**: {e.shipped} (attempts: {e.attempts})",
              f"- **mechanics present**: {', '.join(e.mechanics) or '—'}",
              f"- **oracle solution length**: {e.solution_len}",
              f"- **agent**: {e.agent_success} ({e.agent_reason})",
              f"- **coherent**: {'✅ yes' if report.ok else '❌ NO — ' + report.reject_reason}", ""]
    lines += ["## Coherence verdicts (is each requested mechanic load-bearing?)", "",
              "| requirement | verdict | method | detail |", "|---|---|---|---|"]
    for v in report.verdicts:
        icon = _VERDICT_ICON.get(v.verdict.value, v.verdict.value)
        lines.append(f"| `{v.kind.value}` | {icon} | {v.method} | {v.detail} |")
    lines += ["", "## Files",
              "- `play.gif` — oracle proof (left) vs agent (right)",
              "- `level.txt` / `level.png` — the materialized world",
              "- `spec.json` · `witness.json` · `coherence.json`", ""]
    ascii_map = None
    try:
        from ..engine.registry import engine_for
        eng = engine_for(Substrate(e.substrate)).instantiate(g.level)
        eng.reset()
        ascii_map = eng.state().get("ascii")
    except Exception:
        pass
    if ascii_map:
        lines += ["## Layout", "```", ascii_map, "```"]
    return "\n".join(lines)


def _entry_public(e: LibraryEntry) -> dict:
    return {k: v for k, v in e.__dict__.items()}


# --------------------------------------------------------------------------- #
# aggregation (pure, unit-tested)                                              #
# --------------------------------------------------------------------------- #
def summarize(entries: List[LibraryEntry]) -> Dict:
    n = len(entries)
    shipped = [e for e in entries if e.shipped]
    coherent = [e for e in shipped if e.coherence_ok]
    # per-requirement verdict tally across all shipped envs
    verdict_tally: Dict[str, Dict[str, int]] = {}
    for e in shipped:
        for v in e.verdicts:
            d = verdict_tally.setdefault(v["requirement"], {})
            d[v["verdict"]] = d.get(v["verdict"], 0) + 1
    # cosmetic offenders: (prompt, requirement) that came back cosmetic
    cosmetic = [{"prompt": e.prompt, "requirement": v["requirement"], "seed": e.seed}
                for e in shipped for v in e.verdicts if v["verdict"] == Verdict.COSMETIC.value]
    by_cat: Dict[str, Dict[str, int]] = {}
    for e in entries:
        c = by_cat.setdefault(e.category or "uncategorized",
                              {"n": 0, "shipped": 0, "coherent": 0})
        c["n"] += 1
        c["shipped"] += int(e.shipped)
        c["coherent"] += int(bool(e.coherence_ok))
    return {
        "n": n,
        "shipped": len(shipped),
        "ship_rate": round(len(shipped) / n, 3) if n else 0.0,
        "coherent": len(coherent),
        "coherence_rate": round(len(coherent) / len(shipped), 3) if shipped else 0.0,
        "verdict_tally": verdict_tally,
        "n_cosmetic_findings": len(cosmetic),
        "cosmetic_findings": cosmetic[:100],
        "by_category": by_cat,
        "errors": [e.error for e in entries if e.error][:50],
    }

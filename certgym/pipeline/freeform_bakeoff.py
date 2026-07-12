"""Freeform-vs-DSL bake-off — the deciding experiment.

Runs the DSL path (typed knobs -> procedural layout) and the freeform path (LLM draws the level
directly) on the SAME commands through the SAME certify gate, and reports the head-to-head numbers.
The question it answers: how good is uncaged generation, measured on the exact same bar? Any
outcome is evidence — freeform-high justifies breaking the fence, freeform-low proves the DSL
thesis with a number.

Two entrypoints:
* ``run_single_freeform`` — watch the LLM draw one level, certify it live, play it, save a GIF.
* ``run_bakeoff`` — the batch comparison: comparison.md + per-arm GIFs + every raw drawing.
"""

from __future__ import annotations

from typing import List, Optional

from ..config import RunConfig
from ..dsl.schema import Substrate, derive_mechanics
from ..engine.registry import engine_for


def _slug(text: str) -> str:
    keep = "".join(c if c.isalnum() else "-" for c in text.lower())
    return "-".join(w for w in keep.split("-") if w)[:40] or "env"


def _passed(cert, stage: str) -> bool:
    return bool(cert) and any(s.stage == stage and s.passed for s in cert.stages)


def _print_funnel(cert) -> None:
    if cert is None:
        return
    print("certify funnel:")
    for s in cert.stages:
        mark = "PASS" if s.passed else "FAIL"
        extra = "" if s.passed else f"  <- {s.detail.get('reason', '')}"
        print(f"  [{mark}] {s.stage:16s} ({s.cost_ms:6.1f} ms){extra}")


# --------------------------------------------------------------------------- #
# single freeform env — the "see it" experience                               #
# --------------------------------------------------------------------------- #
def run_single_freeform(command: str, cfg: RunConfig, use_llm_agent: bool = False) -> None:
    from ..agent.loop import run_episode
    from ..agent.policy import GreedyPolicy, LLMPolicy
    from ..generation.freeform import generate_and_certify_freeform
    from ..generation.llm_client import LLMClient
    from ..recording.gif import side_by_side
    from ..recording.recorder import record_actions

    print(f"\n=== freeform command: {command!r} ===")
    if cfg.offline:
        print("Freeform needs an API key — it asks the LLM to DRAW the level. "
              "Set OPENAI_API_KEY in .env (or use --command for the offline DSL path).")
        return
    print(f"generator: {cfg.model} (freeform — the model draws the level itself)")

    r = generate_and_certify_freeform(command, cfg, seed=cfg.seed)

    print("\n--- the LLM's raw drawing ---")
    print(r.raw_text.strip())
    print()
    _print_funnel(r.cert)

    if not r.shipped:
        print(f"\nREJECTED after {r.attempts} repair(s) at '{r.reject_stage}': {r.reject_reason}")
        print("(A rejected freeform env is a data point — it shows where uncaged drawing breaks.)")
        return

    engine_cls = engine_for(Substrate.GRID)
    eng = engine_cls.instantiate(r.level)
    eng.reset()
    mech = ", ".join(m.value for m in derive_mechanics(r.level)) or "nav"
    print(f"\nSHIPPED (repairs used: {r.attempts}). mechanics: {mech}. "
          f"oracle proof: {r.cert.solution_len} steps.")
    print("\nparsed layout:\n" + eng.ascii())

    client = LLMClient(cfg)
    if use_llm_agent and client.available:
        policy, who = LLMPolicy(client), f"{cfg.model} policy"
    else:
        policy, who = GreedyPolicy(), "greedy planner"
    ep = run_episode(engine_cls, r.level, policy, cfg)
    print(f"\nagent ({who}): {ep.reason} in {ep.steps} steps.")

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    witness = record_actions(engine_cls, r.level, r.cert.witness)
    agent = record_actions(engine_cls, r.level, ep.actions)
    out = cfg.output_dir / f"freeform_{_slug(command)}.gif"
    side_by_side(witness, agent, out, labels=("oracle (proof)", f"agent · {ep.reason}"))
    print(f"saved {out}  (left = oracle's proof, right = agent playing the LLM-drawn level)")


# --------------------------------------------------------------------------- #
# batch bake-off — the numbers                                                #
# --------------------------------------------------------------------------- #
def _arm_stats(results) -> dict:
    total = len(results)
    shipped = sum(1 for r in results if r.shipped)
    first = sum(1 for r in results if r.shipped_first_try)
    valid = sum(1 for r in results if _passed(getattr(r, "cert", None), "static"))
    solv = sum(1 for r in results if _passed(getattr(r, "cert", None), "oracle"))
    parse_fail = sum(1 for r in results if getattr(r, "reject_stage", None) in ("parse", "generate"))
    combos = set()
    for r in results:
        lvl = getattr(r, "level", None)
        if r.shipped and lvl is not None:
            combos.add(frozenset(m.value for m in derive_mechanics(lvl)))
    return {
        "total": total, "shipped": shipped, "first": first, "valid": valid,
        "solv": solv, "parse_fail": parse_fail, "combos": len(combos),
    }


def _pct(n: int, d: int) -> str:
    return f"{100.0 * n / d:.0f}%" if d else "—"


def _ascii_of(level) -> str:
    if level is None:
        return "(no level parsed)"
    eng = engine_for(Substrate.GRID).instantiate(level)
    eng.reset()
    return eng.ascii()


def run_bakeoff(commands: List[str], cfg: RunConfig, seeds: int = 1, samples: int = 4) -> None:
    from ..generation.freeform import generate_and_certify_freeform
    from ..generation.llm_client import LLMClient
    from ..generation.repair import generate_and_certify
    from ..recording.gif import save_gif
    from ..recording.recorder import record_actions

    if cfg.offline:
        print("The bake-off needs an API key — freeform asks the LLM to draw levels. "
              "Set OPENAI_API_KEY in .env and re-run.")
        return

    client = LLMClient(cfg)
    engine_cls = engine_for(Substrate.GRID)
    out = cfg.output_dir / "freeform"
    raw_dir = out / "raw"
    gif_dir = out / "gifs"
    for d in (out, raw_dir, gif_dir):
        d.mkdir(parents=True, exist_ok=True)

    dsl_results = []
    ff_results = []
    per_command = []  # (command, seed, dsl_shipped, ff_shipped, ff_reject)

    print(f"bake-off: {len(commands)} commands x {seeds} seed(s), model={cfg.model}\n")
    saved_dsl = saved_ff = 0
    for cmd in commands:
        for s in range(seeds):
            dsl = generate_and_certify(cmd, cfg, s, client=client)
            ff = generate_and_certify_freeform(cmd, cfg, s, client=client)
            dsl_results.append(dsl)
            ff_results.append(ff)
            per_command.append((cmd, s, dsl.shipped, ff.shipped,
                                None if ff.shipped else ff.reject_stage))
            print(f"  {cmd[:44]:44s} s{s}  DSL={'SHIP' if dsl.shipped else 'rej@' + str(dsl.cert.reject_stage)}"
                  f"  FREEFORM={'SHIP' if ff.shipped else 'rej@' + str(ff.reject_stage)}")

            # raw artifacts for eyeballing WHY each arm passed/failed
            slug = _slug(cmd)
            (raw_dir / f"ff_{slug}_s{s}.txt").write_text(
                f"# command: {cmd}\n# freeform outcome: "
                f"{'SHIPPED' if ff.shipped else 'REJECT@' + str(ff.reject_stage) + ' :: ' + ff.reject_reason}\n"
                f"# attempts: {ff.attempts}\n\n{ff.raw_text.strip()}\n\n--- parsed layout ---\n{_ascii_of(ff.level)}\n")
            (raw_dir / f"dsl_{slug}_s{s}.txt").write_text(
                f"# command: {cmd}\n# dsl outcome: "
                f"{'SHIPPED' if dsl.shipped else 'REJECT@' + str(dsl.cert.reject_stage)}\n\n{_ascii_of(dsl.level)}\n")

            # a few witness GIFs per arm
            if dsl.shipped and saved_dsl < samples:
                traj = record_actions(engine_cls, dsl.level, dsl.cert.witness)
                save_gif(traj.frames, gif_dir / f"dsl_{slug}_s{s}.gif", fps=8)
                saved_dsl += 1
            if ff.shipped and saved_ff < samples:
                traj = record_actions(engine_cls, ff.level, ff.cert.witness)
                save_gif(traj.frames, gif_dir / f"freeform_{slug}_s{s}.gif", fps=8)
                saved_ff += 1

    d = _arm_stats(dsl_results)
    f = _arm_stats(ff_results)
    md = _render(cfg, d, f, per_command)
    (out / "comparison.md").write_text(md)
    print("\n" + md)
    print(f"\nwrote {out / 'comparison.md'}  ·  raw drawings in {raw_dir}  ·  GIFs in {gif_dir}")


def _render(cfg: RunConfig, d: dict, f: dict, per_command) -> str:
    N = d["total"]
    lines = []
    lines.append(f"# Freeform vs DSL bake-off ({N} envs per arm)\n")
    lines.append(f"Model: `{cfg.model}` · repair budget: {cfg.max_repairs} · same certify gate for both arms.\n")
    lines.append("> **Scaffolding disclosure:** the freeform arm auto-synthesizes enemy patrols from a single "
                 "marked cell (a patrol path can't be one glyph). Everything else in the freeform level is drawn by the model.\n")
    lines.append("| metric | DSL | freeform |")
    lines.append("| --- | ---: | ---: |")
    lines.append(f"| ship rate | **{_pct(d['shipped'], d['total'])}** | **{_pct(f['shipped'], f['total'])}** |")
    lines.append(f"| parse failures | n/a | {_pct(f['parse_fail'], f['total'])} ({f['parse_fail']}/{f['total']}) |")
    lines.append(f"| validity (passed static) | {_pct(d['valid'], d['total'])} | {_pct(f['valid'], f['total'])} |")
    lines.append(f"| solvable (passed oracle) | {_pct(d['solv'], d['total'])} | {_pct(f['solv'], f['total'])} |")
    lines.append(f"| shipped first try | {_pct(d['first'], d['total'])} | {_pct(f['first'], f['total'])} |")
    lines.append(f"| repair lift (first→final) | +{_pct(d['shipped'] - d['first'], d['total'])} | +{_pct(f['shipped'] - f['first'], f['total'])} |")
    lines.append(f"| distinct mechanic combos (shipped) | {d['combos']} | {f['combos']} |")
    lines.append("")
    lines.append("## Per-command\n")
    lines.append("| command | seed | DSL | freeform |")
    lines.append("| --- | ---: | --- | --- |")
    for cmd, s, dsh, fsh, frej in per_command:
        lines.append(f"| {cmd[:50]} | {s} | {'ship' if dsh else 'reject'} | "
                     f"{'ship' if fsh else 'reject@' + str(frej)} |")
    lines.append("")
    lines.append("Raw LLM drawings (ship AND reject) are in `outputs/freeform/raw/` — read those to see the "
                 "*failure modes* (unreachable goals, walled-off keys, unopenable doors, trivial layouts).")
    return "\n".join(lines)

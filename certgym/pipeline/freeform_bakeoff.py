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
def run_single_freeform(command: str, cfg: RunConfig, use_llm_agent: bool = False,
                        use_vision_agent: bool = False, hybrid: bool = False) -> None:
    from ..agent.loop import run_episode
    from ..agent.policy import GreedyPolicy, LLMPolicy, VisionPolicy
    from ..generation.freeform import generate_and_certify_freeform
    from ..generation.llm_client import LLMClient
    from ..recording.gif import side_by_side
    from ..recording.recorder import record_actions

    print(f"\n=== freeform command: {command!r} ===")
    if cfg.offline:
        print("Freeform needs an API key — it asks the LLM to DRAW the level. "
              "Set OPENAI_API_KEY in .env (or use --command for the offline DSL path).")
        return
    mode = "freeform + structural-repair" if hybrid else "freeform"
    print(f"generator: {cfg.model} ({mode} — the model draws the level itself)")

    r = generate_and_certify_freeform(command, cfg, seed=cfg.seed, hybrid=hybrid)

    print("\n--- the LLM's raw drawing ---")
    print(r.raw_text.strip())
    if hybrid and r.repair_notes:
        print("\nstructural_repair applied: " + "; ".join(r.repair_notes))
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
    if use_vision_agent and client.available:
        policy, who = VisionPolicy(client), f"{cfg.model} VISION policy (plays from pixels)"
    elif use_llm_agent and client.available:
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


def run_hybrid_analysis(cfg: RunConfig) -> None:
    """Zero-API: re-score the EXISTING freeform drawings (outputs/freeform/raw/ff_*.txt) with vs
    without ``structural_repair`` through the same gate. Answers "how many of freeform's failures
    does the deterministic fix rescue?" using drawings we already generated — no new LLM calls.
    """
    from ..checks.pipeline import certify
    from ..generation.freeform import FreeformParseError, parse_freeform, structural_repair
    from ..oracle.registry import oracle_for

    raw_dir = cfg.output_dir / "freeform" / "raw"
    files = sorted(raw_dir.glob("ff_*.txt"))
    if not files:
        print(f"no saved freeform drawings in {raw_dir} — run `--bakeoff` first.")
        return

    engine_cls = engine_for(Substrate.GRID)
    oracle = oracle_for(Substrate.GRID)
    raw_ship = hy_ship = rescued = 0
    rows = []
    for path in files:
        text = path.read_text().split("--- parsed layout ---")[0]
        cmd = next((ln[len("# command:"):].strip() for ln in text.splitlines()
                    if ln.startswith("# command:")), path.stem)
        try:
            lvl = parse_freeform(text, seed=0)
        except FreeformParseError as e:
            rows.append((cmd, "parse-fail", "parse-fail", str(e)))
            continue
        r_ok = certify(lvl, engine_cls, oracle, cfg).shipped
        fixed, notes = structural_repair(lvl)
        h_ok = certify(fixed, engine_cls, oracle, cfg).shipped
        raw_ship += r_ok
        hy_ship += h_ok
        if (not r_ok) and h_ok:
            rescued += 1
        rows.append((cmd, "ship" if r_ok else "FAIL", "ship" if h_ok else "FAIL",
                     "; ".join(notes) or "no structural change needed"))

    n = len(rows)
    print(f"\n=== structural-repair analysis over {n} saved freeform drawings (zero API calls) ===\n")
    print(f"  freeform raw:               {raw_ship}/{n}  ({_pct(raw_ship, n)})")
    print(f"  freeform + structural fix:  {hy_ship}/{n}  ({_pct(hy_ship, n)})")
    print(f"  >>> rescued by code alone:  {rescued}  (failures the LLM couldn't fix in {cfg.max_repairs} redraws)\n")
    for cmd, r, h, notes in rows:
        flag = "  <-- RESCUED" if (r == "FAIL" and h == "ship") else ""
        print(f"  [{r:4s} -> {h:4s}] {cmd[:46]:46s} {notes}{flag}")

    out = cfg.output_dir / "freeform" / "hybrid_analysis.md"
    md = [f"# Structural-repair analysis ({n} freeform drawings, zero API calls)\n",
          f"- freeform raw ship: **{raw_ship}/{n}** ({_pct(raw_ship, n)})",
          f"- freeform + structural repair: **{hy_ship}/{n}** ({_pct(hy_ship, n)})",
          f"- **rescued by deterministic code alone: {rescued}**\n",
          "| command | raw | +repair | structural fix applied |",
          "| --- | --- | --- | --- |"]
    for cmd, r, h, notes in rows:
        md.append(f"| {cmd[:44]} | {r} | {h} | {notes} |")
    out.write_text("\n".join(md))
    print(f"\nwrote {out}")


def _hybrid_from_raw(ff, cfg: RunConfig, engine_cls, oracle, seed: int):
    """Score a raw freeform drawing WITH structural_repair applied — reusing ff's already-generated
    drawing, so this costs NO extra API call. Isolates how many freeform failures the deterministic
    fix rescues (arm A of the measurement)."""
    from ..checks.pipeline import certify
    from ..generation.freeform import FreeformParseError, FreeformResult, parse_freeform, structural_repair
    try:
        lvl = parse_freeform(ff.raw_text, seed=seed)
    except FreeformParseError as e:
        return FreeformResult(ff.command, None, None, "parse", str(e), 0, False, ff.raw_text, [])
    lvl, notes = structural_repair(lvl)
    cert = certify(lvl, engine_cls, oracle, cfg)
    return FreeformResult(ff.command, lvl, cert,
                          None if cert.shipped else cert.reject_stage,
                          "" if cert.shipped else cert.reject_reason,
                          0, cert.shipped, ff.raw_text, notes)


def run_bakeoff(commands: List[str], cfg: RunConfig, seeds: int = 1, samples: int = 4) -> None:
    from ..generation.freeform import generate_and_certify_freeform
    from ..generation.llm_client import LLMClient
    from ..generation.repair import generate_and_certify
    from ..oracle.registry import oracle_for
    from ..recording.gif import save_gif
    from ..recording.recorder import record_actions

    if cfg.offline:
        print("The bake-off needs an API key — freeform asks the LLM to draw levels. "
              "Set OPENAI_API_KEY in .env and re-run.")
        return

    client = LLMClient(cfg)
    engine_cls = engine_for(Substrate.GRID)
    oracle = oracle_for(Substrate.GRID)
    out = cfg.output_dir / "freeform"
    raw_dir = out / "raw"
    gif_dir = out / "gifs"
    for d in (out, raw_dir, gif_dir):
        d.mkdir(parents=True, exist_ok=True)

    dsl_results = []
    ff_results = []
    hy_results = []
    per_command = []

    print(f"bake-off: {len(commands)} commands x {seeds} seed(s), model={cfg.model}\n")
    saved_dsl = saved_ff = saved_hy = 0
    for cmd in commands:
        for s in range(seeds):
            dsl = generate_and_certify(cmd, cfg, s, client=client)
            ff = generate_and_certify_freeform(cmd, cfg, s, client=client)
            hy = _hybrid_from_raw(ff, cfg, engine_cls, oracle, s)  # reuses ff's drawing, no new API call
            dsl_results.append(dsl)
            ff_results.append(ff)
            hy_results.append(hy)
            per_command.append((cmd, s, dsl.shipped, ff.shipped, ff.reject_stage,
                                hy.shipped, hy.repair_notes))
            print(f"  {cmd[:40]:40s} s{s}  DSL={'SHIP' if dsl.shipped else 'rej@' + str(dsl.cert.reject_stage)}"
                  f"  FF={'SHIP' if ff.shipped else 'rej@' + str(ff.reject_stage)}"
                  f"  +REPAIR={'SHIP' if hy.shipped else 'rej@' + str(hy.reject_stage)}")

            # raw artifacts for eyeballing WHY each arm passed/failed
            slug = _slug(cmd)
            hy_line = ("SHIPPED" if hy.shipped else "REJECT@" + str(hy.reject_stage))
            notes = "; ".join(hy.repair_notes) or "no structural change needed"
            (raw_dir / f"ff_{slug}_s{s}.txt").write_text(
                f"# command: {cmd}\n# freeform outcome: "
                f"{'SHIPPED' if ff.shipped else 'REJECT@' + str(ff.reject_stage) + ' :: ' + ff.reject_reason}\n"
                f"# attempts: {ff.attempts}\n"
                f"# + structural_repair: {hy_line}  ({notes})\n\n"
                f"{ff.raw_text.strip()}\n\n--- parsed layout ---\n{_ascii_of(ff.level)}\n")
            (raw_dir / f"dsl_{slug}_s{s}.txt").write_text(
                f"# command: {cmd}\n# dsl outcome: "
                f"{'SHIPPED' if dsl.shipped else 'REJECT@' + str(dsl.cert.reject_stage)}\n\n{_ascii_of(dsl.level)}\n")

            # a few witness GIFs per arm (hybrid GIFs favour the RESCUED cases)
            if dsl.shipped and saved_dsl < samples:
                save_gif(record_actions(engine_cls, dsl.level, dsl.cert.witness).frames,
                         gif_dir / f"dsl_{slug}_s{s}.gif", fps=8)
                saved_dsl += 1
            if ff.shipped and saved_ff < samples:
                save_gif(record_actions(engine_cls, ff.level, ff.cert.witness).frames,
                         gif_dir / f"freeform_{slug}_s{s}.gif", fps=8)
                saved_ff += 1
            if hy.shipped and not ff.shipped and saved_hy < samples:  # a case structural repair rescued
                save_gif(record_actions(engine_cls, hy.level, hy.cert.witness).frames,
                         gif_dir / f"rescued_{slug}_s{s}.gif", fps=8)
                saved_hy += 1

    d = _arm_stats(dsl_results)
    f = _arm_stats(ff_results)
    h = _arm_stats(hy_results)
    md = _render(cfg, d, f, h, per_command)
    (out / "comparison.md").write_text(md)
    print("\n" + md)
    print(f"\nwrote {out / 'comparison.md'}  ·  raw drawings in {raw_dir}  ·  GIFs in {gif_dir}")


def _render(cfg: RunConfig, d: dict, f: dict, h: dict, per_command) -> str:
    N = d["total"]
    rescued = sum(1 for r in per_command if (not r[3]) and r[5])  # ff rejected, hybrid shipped
    lines = []
    lines.append(f"# DSL vs freeform vs freeform+structural-repair ({N} envs per arm)\n")
    lines.append(f"Model: `{cfg.model}` · repair budget: {cfg.max_repairs} · one certify gate scores all three arms.\n")
    lines.append("Three arms: **DSL** (typed knobs → procedural layout) · **freeform** (LLM draws the level) · "
                 "**+structural-repair** (the LLM's *same* drawing, then a deterministic connectivity/hazard fix — no extra API call).\n")
    lines.append("> **Scaffolding disclosure:** the freeform arms auto-synthesize enemy patrols from a single "
                 "marked cell (a patrol path can't be one glyph). Everything else is drawn by the model.\n")
    lines.append("| metric | DSL | freeform | +structural-repair |")
    lines.append("| --- | ---: | ---: | ---: |")
    lines.append(f"| ship rate | **{_pct(d['shipped'], N)}** | **{_pct(f['shipped'], N)}** | **{_pct(h['shipped'], N)}** |")
    lines.append(f"| solvable (passed oracle) | {_pct(d['solv'], N)} | {_pct(f['solv'], N)} | {_pct(h['solv'], N)} |")
    lines.append(f"| parse failures | n/a | {_pct(f['parse_fail'], N)} | {_pct(h['parse_fail'], N)} |")
    lines.append(f"| distinct mechanic combos (shipped) | {d['combos']} | {f['combos']} | {h['combos']} |")
    lines.append("")
    lines.append(f"**Structural repair rescued {rescued}/{N - f['shipped']} of freeform's failures** "
                 "with zero extra API calls — a deterministic connectivity/hazard fix on the LLM's own drawing.\n")
    lines.append("## Per-command\n")
    lines.append("| command | seed | DSL | freeform | +structural-repair |")
    lines.append("| --- | ---: | --- | --- | --- |")
    for cmd, s, dsh, fsh, frej, hsh, notes in per_command:
        tag = "ship"
        if not fsh and hsh:
            tag = "**RESCUED** (" + ("; ".join(notes) or "structural fix") + ")"
        elif not hsh:
            tag = "reject"
        lines.append(f"| {cmd[:44]} | {s} | {'ship' if dsh else 'reject'} | "
                     f"{'ship' if fsh else 'reject@' + str(frej)} | {tag} |")
    lines.append("")
    lines.append("Raw LLM drawings + the structural-repair verdict per env are in `outputs/freeform/raw/`; "
                 "GIFs of rescued cases are `outputs/freeform/gifs/rescued_*.gif`.")
    return "\n".join(lines)

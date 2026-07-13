"""certgym command line — one entrypoint for the whole harness.

    python -m certgym.cli --command "a maze with a locked door and a key"
    python -m certgym.cli --batch commands.txt --seeds 5
    python -m certgym.cli --sweep-budget
    python -m certgym.cli --demo            # tiny offline batch, fast

Add --offline to force the no-API-key path (deterministic mock generator).
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path
from typing import List

from .config import RunConfig
from .dsl.schema import Substrate, derive_mechanics
from .engine.registry import engine_for
from .generation.repair import generate_and_certify


def _cfg(args) -> RunConfig:
    cfg = RunConfig()
    over = {}
    if args.offline:
        over["offline"] = True
    if args.model:
        over["model"] = args.model
    if args.out:
        over["output_dir"] = Path(args.out)
    return dataclasses.replace(cfg, **over) if over else cfg


def _read_commands(path: str) -> List[str]:
    lines = Path(path).read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


def _slug(text: str) -> str:
    keep = "".join(c if c.isalnum() else "-" for c in text.lower())
    return "-".join(w for w in keep.split("-") if w)[:40] or "env"


def run_single(command: str, cfg: RunConfig, use_llm_agent: bool = False,
               use_vision_agent: bool = False, substrate: Substrate = Substrate.GRID):
    from .agent.loop import run_episode
    from .agent.policy import GreedyPolicy, LLMPolicy, VisionPolicy
    from .generation.llm_client import LLMClient
    from .recording.gif import side_by_side
    from .recording.recorder import record_actions

    print(f"\n=== command: {command!r} ===")
    print(f"generator: {'offline mock' if cfg.offline else cfg.model}  substrate: {substrate.value}")
    r = generate_and_certify(command, cfg, seed=cfg.seed, substrate=substrate)
    if r.spec.stages:
        def _leaf(l):
            s = l.type.value
            if l.count is not None:
                s += f"x{l.count}"
            if l.ref is not None:
                s += f"(color {l.ref})"
            return s
        quest = " -> ".join(" & ".join(_leaf(l) for l in stage) for stage in r.spec.stages)
        obj_line = f"quest: {quest}"
    else:
        obj_line = f"obj={r.spec.objective.type.value}"
    print(f"\nspec: {obj_line}  |  template={r.spec.generator.template.value} "
          f"{r.spec.generator.width}x{r.spec.generator.height} horizon={r.spec.horizon}")
    print("certify funnel:")
    for s in r.cert.stages:
        mark = "PASS" if s.passed else "FAIL"
        extra = "" if s.passed else f"  <- {s.detail.get('reason','')}"
        print(f"  [{mark}] {s.stage:16s} ({s.cost_ms:6.1f} ms){extra}")
    if not r.shipped:
        print(f"\nREJECTED after {r.attempts} repair(s) at '{r.cert.reject_stage}'. "
              f"(A rejected env is a correct outcome — we never ship broken envs.)")
        return
    mech = ", ".join(m.value for m in derive_mechanics(r.level)) or "nav"
    print(f"\nSHIPPED (repairs used: {r.attempts}). mechanics: {mech}. "
          f"oracle proof: {r.cert.solution_len} steps.")

    engine_cls = engine_for(r.spec.substrate)
    eng = engine_cls.instantiate(r.level); eng.reset()
    print("\nlayout:\n" + eng.ascii())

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
    out = cfg.output_dir / f"single_{_slug(command)}.gif"
    side_by_side(witness, agent, out, labels=("oracle (proof)", f"agent · {ep.reason}"))
    print(f"saved {out}  (left = oracle's proof solution, right = agent playing)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="certgym", description="Certified 2D environment harness.")
    p.add_argument("--command", help="generate, certify and play a single env from this text")
    p.add_argument("--batch", nargs="?", const="commands.txt",
                   help="run a batch from a commands file (default commands.txt)")
    p.add_argument("--seeds", type=int, default=1, help="envs per command (batch)")
    p.add_argument("--samples", type=int, default=8, help="demo GIFs to save (batch)")
    p.add_argument("--workers", type=int, default=6, help="parallel generation workers (online)")
    p.add_argument("--sweep-budget", action="store_true", help="oracle budget vs solvable-rate sweep")
    p.add_argument("--platformer", action="store_true", help="run the physics-platformer showcase (witness oracle)")
    p.add_argument("--dungeon", action="store_true",
                   help="generate a screen-per-room DUNGEON (chain of certified grid rooms)")
    p.add_argument("--physics-dungeon", action="store_true",
                   help="generate a screen-per-room PHYSICS dungeon (chain of certified platformer rooms)")
    p.add_argument("--freeform", help="freeform: the LLM DRAWS the level directly (needs API key), then certify + play")
    p.add_argument("--hybrid", action="store_true",
                   help="with --freeform: apply structural_repair (connectivity/hazard fix) to the drawing")
    p.add_argument("--bakeoff", nargs="?", const="commands.txt",
                   help="DSL vs freeform vs freeform+structural-repair, one certify gate (needs API key)")
    p.add_argument("--hybrid-analysis", action="store_true",
                   help="zero-API: re-score saved freeform drawings with vs without structural_repair")
    p.add_argument("--vision-eval", action="store_true",
                   help="measure a vision policy (plays from pixels) vs the code oracle on certified envs")
    p.add_argument("--repl", action="store_true", help="interactive: type prompts, watch envs get built")
    p.add_argument("--llm-agent", action="store_true", help="let the LLM policy play (default: greedy planner)")
    p.add_argument("--vision-agent", action="store_true",
                   help="let a VISION policy play from rendered pixels (with --command / --freeform)")
    p.add_argument("--demo", action="store_true", help="fast offline demo batch")
    p.add_argument("--offline", action="store_true", help="force offline (mock generator, no API)")
    p.add_argument("--model", help="override LLM model id")
    p.add_argument("--out", help="output directory (default ./outputs)")
    args = p.parse_args(argv)
    cfg = _cfg(args)

    if args.sweep_budget:
        from .pipeline.sweep import sweep_budget
        sweep_budget(cfg)
        return

    if args.platformer:
        from .pipeline.platformer_demo import platformer_showcase
        platformer_showcase(cfg)
        return

    if args.hybrid_analysis:
        from .pipeline.freeform_bakeoff import run_hybrid_analysis
        run_hybrid_analysis(cfg)
        return

    if args.vision_eval:
        from .pipeline.vision_eval import run_vision_eval
        run_vision_eval(cfg)
        return

    if args.freeform:
        from .pipeline.freeform_bakeoff import run_single_freeform
        run_single_freeform(args.freeform, cfg, use_llm_agent=args.llm_agent,
                            use_vision_agent=args.vision_agent, hybrid=args.hybrid)
        return

    if args.bakeoff is not None:
        from .pipeline.freeform_bakeoff import run_bakeoff
        cmds = _read_commands(args.bakeoff)
        run_bakeoff(cmds, cfg, seeds=args.seeds, samples=args.samples)
        return

    if args.repl:
        print("certgym REPL — type a command to build+certify+play an env (blank/'q' to quit).")
        print(f"generator: {'offline mock' if cfg.offline else cfg.model}\n")
        while True:
            try:
                cmd = input("env> ").strip()
            except (EOFError, KeyboardInterrupt):
                print(); break
            if not cmd or cmd.lower() in ("q", "quit", "exit"):
                break
            try:
                run_single(cmd, cfg, use_llm_agent=args.llm_agent)
            except Exception as e:  # noqa: BLE001
                print(f"  error: {e!r}")
        return

    if args.command:
        if args.physics_dungeon:
            substrate = Substrate.PHYSICS_DUNGEON
        elif args.dungeon:
            substrate = Substrate.DUNGEON
        else:
            substrate = Substrate.GRID
        run_single(args.command, cfg, use_llm_agent=args.llm_agent,
                   use_vision_agent=args.vision_agent, substrate=substrate)
        return

    from .pipeline.run_batch import run_batch
    if args.demo:
        cmds = ["a twisty maze to the exit", "find the key to unlock the door",
                "collect all the coins", "carry the can to the target across the lava",
                "cross the room full of hazards to the goal"]
        cfg = dataclasses.replace(cfg, offline=True)
        run_batch(cmds, cfg, n_seeds=1, save_samples=5)
        return

    cmds = _read_commands(args.batch or "commands.txt")
    run_batch(cmds, cfg, n_seeds=args.seeds, save_samples=args.samples, workers=args.workers)


if __name__ == "__main__":
    main()

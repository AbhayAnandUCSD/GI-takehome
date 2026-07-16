"""The Book of Worlds command line (the `certgym` script) — one entrypoint for the whole harness.

Generation is LLM freeform (the model draws the level, the gate certifies it), so an
OPENAI_API_KEY is required.

    python -m certgym.cli --command "a maze with a locked door and a key"
    python -m certgym.cli --repl
    python -m certgym.cli --batch commands.txt --seeds 5     # metrics run
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path
from typing import List

from .config import RunConfig
from .dsl.schema import Substrate, derive_mechanics
from .engine.registry import engine_for


def _cfg(args) -> RunConfig:
    cfg = RunConfig()
    over = {}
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


def _quest_line(level) -> str:
    """Human-readable win description from a materialized Level (staged quests included)."""
    def _leaf(l):
        s = l.type.value
        if l.count is not None:
            s += f"x{l.count}"
        if l.ref is not None:
            s += f"(color {l.ref})"
        return s
    stages = level.resolved_stages()
    leaves = [leaf for st in stages for leaf in st]
    if len(leaves) == 1:
        return f"obj={leaves[0].type.value}"
    return "quest: " + " -> ".join(" & ".join(_leaf(l) for l in st) for st in stages)


def run_single(command: str, cfg: RunConfig, frames: bool = False):
    from .corpus.serialize import level_to_freeform_text
    from .generation.freeform import generate_and_certify_freeform
    from .generation.llm_client import LLMClient
    from .recording.gif import save_gif
    from .recording.recorder import record_actions

    print(f"\n=== command: {command!r} ===")
    client = LLMClient(cfg)
    if not client.available:
        print("freeform needs an API key — set OPENAI_API_KEY in .env (generation is LLM-only).")
        return
    print(f"generator: freeform (the model draws the level) · {cfg.model}")
    r = generate_and_certify_freeform(command, cfg, seed=cfg.seed, client=client)
    if r.cert is not None:
        print("certify funnel:")
        for s in r.cert.stages:
            mark = "PASS" if s.passed else "FAIL"
            extra = "" if s.passed else f"  <- {s.detail.get('reason','')}"
            print(f"  [{mark}] {s.stage:16s} ({s.cost_ms:6.1f} ms){extra}")
    if not r.shipped:
        print(f"\nREJECTED after {r.attempts} draft(s) at '{r.reject_stage}': {r.reject_reason}\n"
              f"(A rejected env is a correct outcome — we never ship broken envs.)")
        return
    engine_cls = engine_for(Substrate.GRID)
    print(f"\nspec: {_quest_line(r.level)}  |  {r.level.width}x{r.level.height} horizon={r.level.horizon}")
    mech = ", ".join(m.value for m in derive_mechanics(r.level)) or "nav"
    print(f"\nSHIPPED (drafts used: {r.attempts}). mechanics: {mech}. "
          f"oracle proof: {r.cert.solution_len} steps.")

    eng = engine_cls.instantiate(r.level); eng.reset()
    print("\nlayout:\n" + eng.ascii())

    # The shipped artifact is the certified env + the oracle's PROOF solution — no agent.
    # (GI plugs in their own agent to play these certified worlds.)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    witness = record_actions(engine_cls, r.level, r.cert.witness)
    out = cfg.output_dir / f"single_{_slug(command)}.gif"
    save_gif(witness.frames, out)
    print(f"saved {out}  (the oracle's certified proof solution)")

    # Keep the WORLD, not just a movie of it. Generation costs a model call, so throwing the
    # Level away and leaving a GIF meant a world you paid for could never be replayed, and a
    # policy could only ever run on the 50 that ship in the box — a poor answer for a harness
    # whose point is unlimited supply. Same text format as certgym/corpus/, read back by the
    # same parser: `certgym-play --file <path> --policy you:YourPolicy`.
    txt = cfg.output_dir / f"single_{_slug(command)}.txt"
    txt.write_text(level_to_freeform_text(r.level, command, r.cert.witness, _slug(command)))
    print(f"saved {txt}  (the world itself — replay it with: "
          f"certgym-play --file {txt})")

    if frames:
        # The oracle's proof, expanded into per-step (frame, state, action, reward) rows —
        # an EXPERT demonstration, since the witness is a proven-optimal solution. Opt-in:
        # the .txt plus a deterministic engine regenerates all of this, so a plain run has no
        # business dropping 25 PNGs on someone who wanted a GIF.
        from .pipeline.run_batch import save_rm_bridge

        d = cfg.output_dir / f"single_{_slug(command)}"
        if save_rm_bridge(engine_cls, r.level, r.cert.witness, command, d):
            n = len(list((d / "frames").glob("*.png")))
            print(f"saved {d}/  ({n} frames + tuples.json — per-step training data)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="certgym", description="The Book of Worlds — certified 2D environment harness (LLM freeform).")
    p.add_argument("--command", help="generate, certify and play a single env from this text")
    p.add_argument("--batch", nargs="?", const="commands.txt",
                   help="run the metrics batch from a commands file (default commands.txt)")
    p.add_argument("--seeds", type=int, default=1, help="envs per command (batch)")
    p.add_argument("--samples", type=int, default=8, help="demo GIFs to save (batch)")
    p.add_argument("--frames", action="store_true",
                   help="also save per-step (frame, state, action, reward) tuples for the "
                        "world — the oracle's proof as an expert demonstration "
                        "(--command / --repl; use --rm-bridge for --batch)")
    p.add_argument("--rm-bridge", type=int, default=1, metavar="N",
                   help="how many shipped envs get per-step tuples (batch; default 1 = a "
                        "format sample, 0 = none)")
    p.add_argument("--workers", type=int, default=6, help="parallel generation workers")
    p.add_argument("--repl", action="store_true", help="interactive: type prompts, watch envs get built")
    p.add_argument("--model", help="override LLM model id")
    p.add_argument("--out", help="output directory (default ./outputs)")
    args = p.parse_args(argv)
    cfg = _cfg(args)

    if args.repl:
        print("The Book of Worlds REPL — type a command to draw+certify an env, saving the oracle proof (blank/'q' to quit).")
        print(f"generator: freeform · {cfg.model}\n")
        while True:
            try:
                cmd = input("env> ").strip()
            except (EOFError, KeyboardInterrupt):
                print(); break
            if not cmd or cmd.lower() in ("q", "quit", "exit"):
                break
            try:
                run_single(cmd, cfg, frames=args.frames)
            except Exception as e:  # noqa: BLE001
                print(f"  error: {e!r}")
        return

    if args.command:
        run_single(args.command, cfg, frames=args.frames)
        return

    from .pipeline.run_batch import run_batch
    cmds = _read_commands(args.batch or "commands.txt")
    run_batch(cmds, cfg, n_seeds=args.seeds, save_samples=args.samples,
              workers=args.workers, rm_bridge=args.rm_bridge)


if __name__ == "__main__":
    main()

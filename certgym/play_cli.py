"""The `certgym-play` command — run a policy on a certified world.

Kept apart from the `certgym` script on purpose: `certgym` GENERATES (it needs an API key
and spends real money drawing new levels), whereas this only PLAYS worlds that are already
drawn and certified. Nothing here generates anything.

    certgym-play --list                     # the 50 certified worlds, no key needed
    certgym-play --world 11_a-lava-moat     # play one with the default vision policy
    certgym-play --world 11_a-lava-moat --gif out.gif    # ...and save it beside the proof

THE POINT IS THAT YOU REPLACE THE POLICY. The default is a frontier VLM over the OpenAI
API — it is a demonstration that the socket works, not the product. Yours plugs in at one
method:

    class YourPolicy:
        def act(self, observation, frame):   # frame = (H,W,3) uint8; drop it for symbolic
            return "up"                      # any of observation["legal_actions"]

    run_episode(GridEngine, corpus.get(world_id).level, YourPolicy(), cfg)

If your policy is not Python — GI's is not — use the HTTP surface instead and skip this
file entirely: `python -m certgym.web`, then POST /api/play/{catalog,new,reset,step}. See
`examples/play_over_http.py` for a ~70-line stdlib-only loop.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from . import corpus
from .config import RunConfig


def _load_policy(spec: str):
    """`module:Class` -> an instance. The whole plug-in surface.

    Deliberately dumb: import, instantiate, hand it to run_episode. Whatever comes back only
    needs `act(obs)` (or `act(obs, frame)` for pixels) — no base class to inherit, no
    registry to join, nothing to import from certgym. `run_episode` decides vision-vs-symbolic
    from the signature, so a policy is just an object.
    """
    import importlib
    import os
    import sys

    mod, _, name = spec.partition(":")
    if not mod or not name:
        raise ValueError("expected module:Class")
    # A console script's sys.path[0] is the bin dir, NOT the cwd — so `mypolicy.py` sitting
    # right where you ran this is invisible, and the README's own example fails to import.
    # Appended, never inserted: last place searched, so a local file cannot shadow an
    # installed package (a `PIL.py` in the cwd must not break --gif).
    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.append(cwd)
    return getattr(importlib.import_module(mod), name)()


def _list() -> int:
    print(f"{len(corpus.load_corpus())} certified worlds "
          f"(committed text, no API key needed to play them)\n")
    print(f"{'id':48s} {'ticks':>5s}  mechanics")
    print("-" * 100)
    for c in corpus.load_corpus():
        print(f"{c.id:48s} {c.solution_len:5d}  {', '.join(c.mechanics)}")
    print("\nticks = the oracle's PROVEN optimum (complete BFS — nothing can beat it).")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="certgym-play",
        description="Run a policy on a certified world. Playing needs no key; the DEFAULT "
                    "policy is a vision LLM, which does.")
    p.add_argument("--list", action="store_true",
                   help="show every certified world you can play (no key needed)")
    p.add_argument("--world", help="corpus id to play (see --list); prefix match is enough")
    p.add_argument("--file", metavar="PATH",
                   help="play a world YOU generated — the .txt `certgym --command` saves "
                        "beside its GIF. Same format as certgym/corpus/, same parser.")
    p.add_argument("--gif", help="save an oracle-vs-agent GIF here")
    p.add_argument("--policy", metavar="module:Class",
                   help="run YOUR policy instead of the default vision LLM, e.g. "
                        "mypkg.agents:MyPolicy — any object with act(obs) or act(obs, frame). "
                        "Needs no API key.")
    p.add_argument("--symbolic", action="store_true",
                   help="feed the policy the ASCII map instead of the rendered frame")
    p.add_argument("--model", help="override the LLM model id")
    p.add_argument("--steps", type=int, help="cap the policy's model calls (default: config)")
    args = p.parse_args(argv)

    if args.list or not (args.world or args.file):
        if not args.list:
            p.print_help()
            print("\nNothing to play. Start with:  certgym-play --list")
            return 2
        return _list()

    if args.file:
        # A world you generated. `certgym --command` writes it in the corpus's own format, so
        # it loads through the identical path — nothing about playing knows or cares whether a
        # world shipped in the box or you made it thirty seconds ago.
        try:
            c = corpus.load_file(Path(args.file))
        except Exception as e:  # noqa: BLE001
            print(f"could not read {args.file!r}: {type(e).__name__}: {e}")
            return 1
    else:
        # Prefix match: the ids are long and nobody should have to paste one exactly.
        matches = [c for c in corpus.load_corpus() if c.id.startswith(args.world)]
        if not matches:
            print(f"no world starting with {args.world!r} — try: certgym-play --list")
            return 1
        if len(matches) > 1:
            print(f"{args.world!r} matches {len(matches)} worlds:")
            for m in matches:
                print(f"  {m.id}")
            return 1
        c = matches[0]

    over = {}
    if args.model:
        over["model"] = args.model
    if args.steps:
        over["agent_max_llm_calls"] = args.steps
    cfg = dataclasses.replace(RunConfig(), **over) if over else RunConfig()

    from .agent import LLMPolicy, VisionPolicy, run_episode
    from .engine.grid.engine import GridEngine

    print(f"world  : {c.command}")
    print(f"         {c.level.width}x{c.level.height}, {', '.join(c.mechanics)}")
    print(f"oracle : {c.solution_len} ticks (proven optimal)")

    if args.policy:
        # YOUR policy. No key, no model, no network — the harness never calls anything to
        # run it. Vision or symbolic is decided by whether it accepts a frame, so a policy
        # is just an object with act(); it needs to import nothing from certgym.
        try:
            policy = _load_policy(args.policy)
        except Exception as e:  # noqa: BLE001
            print(f"could not load {args.policy!r}: {type(e).__name__}: {e}\n"
                  "expected module:Class, e.g. mypkg.agents:MyPolicy (importable from here)")
            return 1
        # Report what it will ACTUALLY be handed, asked of the dispatcher rather than
        # assumed — a label that guesses is a label that lies.
        from .agent.loop import _wants_frames
        kind = "rendered frames" if _wants_frames(policy) else "the symbolic observation"
        print(f"policy : {args.policy} reading {kind}\n")
    else:
        from .generation.llm_client import LLMClient
        client = LLMClient(cfg)
        if not client.available:
            print("The DEFAULT policy is a vision LLM, so it needs an OPENAI_API_KEY.\n"
                  "Playing itself is free. To run your own instead:\n"
                  "  certgym-play --world <id> --policy mypkg.agents:MyPolicy")
            return 1
        policy = LLMPolicy(client) if args.symbolic else VisionPolicy(client)
        kind = "the ASCII map" if args.symbolic else "rendered frames"
        print(f"policy : {cfg.model} reading {kind}  <- --policy to run yours instead\n")

    result = run_episode(GridEngine, c.level, policy, cfg)

    verdict = {"win": "SOLVED", "dead": "died", "budget": "gave up (hit the call budget)",
               "timeout": "ran out of time"}[result.reason]
    # getattr, not policy.calls: those fields exist on OUR policies. A plug-in policy is any
    # object with act(), so reaching for our attributes would crash on the exact thing this
    # flag is for.
    extras = []
    if getattr(policy, "calls", None):
        extras.append(f"{policy.calls} model calls")
    if result.fallbacks:
        extras.append(f"{result.fallbacks} fallbacks")
    print(f"{verdict} in {result.steps} steps" + (f" ({', '.join(extras)})" if extras else ""))
    if result.reason == "win":
        extra = result.steps - c.solution_len
        print("matched the oracle exactly." if extra == 0
              else f"{extra} steps more than the proven optimum.")

    if args.gif:
        from .recording.gif import side_by_side
        from .recording.recorder import record_actions
        oracle = record_actions(GridEngine, c.level, list(c.witness))
        agent = record_actions(GridEngine, c.level, result.actions)
        out = Path(args.gif)
        out.parent.mkdir(parents=True, exist_ok=True)
        # side_by_side holds the short side's last frame, so pace a long losing run.
        side_by_side(oracle, agent, out, labels=("oracle · proof", f"agent · {result.reason}"),
                     fps=max(6, round(len(agent.frames) / 6)))
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

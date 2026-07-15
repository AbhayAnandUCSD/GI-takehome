#!/usr/bin/env python
"""Bake the oracle-vs-agent demo GIF. DEV-ONLY — needs an API key, costs a few cents.

    python scripts/build_agent_demo.py [corpus-id]

Shows the socket working with a real vision model: the same certified world, played twice.
On the left the oracle, reading code state, walking its proven-optimal solution. On the
right a VisionPolicy — a frontier VLM that sees only the rendered frame and answers with one
controller action at a time, exactly the way GI's policy consumes an environment.

The GIF is committed; this script never runs in CI and nothing imports it. It is a demo, not
an eval — there is no score here, and it is not trying to prove a model is good. It is
trying to prove the socket is real.

Defaults to a ranged world, where winning needs the mouse-delta channel (dial an aim across
a lava moat, fire) on top of navigation — the part that maps onto a real controller.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from certgym import corpus                                    # noqa: E402
from certgym.agent import VisionPolicy, run_episode           # noqa: E402
from certgym.config import RunConfig                          # noqa: E402
from certgym.engine.grid.engine import GridEngine             # noqa: E402
from certgym.engine.types import Action                       # noqa: E402
from certgym.generation.llm_client import LLMClient           # noqa: E402
from certgym.recording.gif import side_by_side                # noqa: E402
from certgym.recording.recorder import record_actions         # noqa: E402

DEFAULT_ID = "48_the-switch-sits-across-a-lava-moat-shoot-it"
CACHE_DIR = ROOT / "outputs" / "agent_demo"
# web/ IS the published site root (pages.yml uploads `path: web`), so anything the README or
# the page references must live under it or it 404s on Pages while working fine on localhost.
OUT = ROOT / "web" / "assets" / "agent_vs_oracle.gif"


def main() -> int:
    level_id = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ID
    c = corpus.get(level_id)

    cfg = RunConfig()
    print(f"world : {c.command}")
    print(f"oracle: {c.solution_len} ticks (proven optimal)")

    # The model's moves are cached, so re-baking the GIF (fps, labels, framing) never re-pays
    # for the run — the same reason the archive bakes from an accumulated pool.
    cache = CACHE_DIR / f"{level_id}.json"
    if cache.exists() and "--fresh" not in sys.argv:
        blob = json.loads(cache.read_text())
        actions, reason = [Action(a) for a in blob["actions"]], blob["reason"]
        print(f"model : {blob['model']} (cached — pass --fresh to replay for real)\n")
    else:
        client = LLMClient(cfg)
        if not client.available:
            print("FATAL: no OPENAI_API_KEY — this demo plays a real vision model.")
            return 1
        print(f"model : {cfg.model}\nplaying with VisionPolicy (one model call per step)...")
        policy = VisionPolicy(client)
        result = run_episode(GridEngine, c.level, policy, cfg)
        actions, reason = result.actions, result.reason
        print(f"  {policy.calls} model calls, {policy.fallbacks} fallbacks")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"model": cfg.model, "reason": reason,
                                     "actions": [a.value for a in actions]}))

    # Left: the oracle's certified proof solution. No model, no cost — it shipped with the level.
    oracle = record_actions(GridEngine, c.level, list(c.witness))
    agent = record_actions(GridEngine, c.level, actions)
    print(f"\nagent : {reason} after {len(actions)} steps")

    # A vision agent takes many more steps than the proof, and side_by_side pads the short
    # side by holding its last frame — so at the archive's 6fps a losing run is a minute of
    # nothing. Pace it so the whole comparison reads in a few seconds.
    fps = max(6, round(len(agent.frames) / 6))
    label = {"win": "vision agent · solved", "dead": "vision agent · died",
             "budget": "vision agent · gave up", "timeout": "vision agent · out of time"}[reason]
    # side_by_side already defaults to labels=("oracle", "agent") — it was built for this.
    OUT.parent.mkdir(parents=True, exist_ok=True)
    side_by_side(oracle, agent, OUT, labels=("oracle · proof", label), fps=fps)
    secs = len(agent.frames) / fps
    print(f"wrote {OUT.relative_to(ROOT)} "
          f"({OUT.stat().st_size / 1024:.0f} KB, {len(agent.frames)} frames @ {fps}fps ≈ {secs:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

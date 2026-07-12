"""Vision-agent evaluation — the code-truth <-> pixel gap, as a number.

Every env here is *certified* (the oracle holds a proof witness), so oracle-solvable is 100% by
construction. We then let two policies play each env:
  * symbolic greedy  — reads engine.state() (the structured dict). Near-perfect; the control.
  * VISION           — reads only the rendered FRAME (pixels), like a vision-based control policy.

The gap between "oracle proves solvable (100%)" and "vision actually solves (Y%)" is exactly the
signal GI wants: the CODE environment scores the pixel policy with certainty (it knows a death or a
timeout happened), which a VLM on raw pixels could not do reliably. This is the reward-model bridge.

Envs are generated OFFLINE (deterministic, no API) and kept SMALL so vision cost stays bounded; only
the vision plays hit the API.
"""

from __future__ import annotations

import dataclasses
from typing import List, Optional

from ..config import RunConfig
from ..dsl.schema import Substrate, derive_mechanics
from ..engine.registry import engine_for
from .freeform_bakeoff import _slug

_DEFAULT_VISION_CMDS = [
    "a tiny open room, walk to the goal",
    "a small open room, reach the exit in the far corner",
    "a small room, collect all three coins",
    "a tiny level: grab the key then reach the locked door",
    "a small maze to the exit",
    "a small room with a few lava tiles, reach the goal",
    "a compact maze with a key and a locked door to the exit",
    "a small room, carry the item to the target across it",
]


def run_vision_eval(cfg: RunConfig, commands: Optional[List[str]] = None, cap: int = 45) -> None:
    from ..agent.loop import run_episode
    from ..agent.policy import GreedyPolicy, VisionPolicy
    from ..generation.llm_client import LLMClient
    from ..generation.repair import generate_and_certify
    from ..recording.gif import side_by_side
    from ..recording.recorder import record_actions

    if cfg.offline:
        print("Vision eval needs an API key — the vision policy reads pixels and calls the model. "
              "Set OPENAI_API_KEY in .env.")
        return

    commands = commands or _DEFAULT_VISION_CMDS
    gen_cfg = dataclasses.replace(cfg, offline=True)                     # cheap, deterministic envs
    play_cfg = dataclasses.replace(cfg, agent_horizon_cap=cap, agent_max_llm_calls=cap)  # pure, bounded vision
    engine_cls = engine_for(Substrate.GRID)
    client = LLMClient(cfg)

    out = cfg.output_dir / "vision"
    gif_dir = out / "gifs"
    for d in (out, gif_dir):
        d.mkdir(parents=True, exist_ok=True)

    rows = []
    saved = 0
    print(f"vision eval: up to {len(commands)} certified envs · model={cfg.model} · cap={cap} steps\n")
    for cmd in commands:
        g = generate_and_certify(cmd, gen_cfg, seed=0)
        if not g.shipped:
            print(f"  (env did not ship, skipping) {cmd[:44]}")
            continue
        opt = g.cert.solution_len
        mech = "+".join(m.value for m in derive_mechanics(g.level)) or "nav"
        greedy = run_episode(engine_cls, g.level, GreedyPolicy(), play_cfg)
        vision = run_episode(engine_cls, g.level, VisionPolicy(client), play_cfg)
        rows.append((cmd, mech, opt, greedy.reason, greedy.steps, vision.reason, vision.steps))
        print(f"  {cmd[:36]:36s} [{mech[:18]:18s}] opt={opt:2d}  "
              f"greedy={greedy.reason:7s}  VISION={vision.reason:7s}({vision.steps})")
        if saved < 6:
            wit = record_actions(engine_cls, g.level, g.cert.witness)
            vis = record_actions(engine_cls, g.level, vision.actions)
            side_by_side(wit, vis, gif_dir / f"vision_{_slug(cmd)}.gif",
                         labels=("oracle proof", f"vision · {vision.reason}"))
            saved += 1

    n = len(rows)
    if not n:
        print("no envs shipped — nothing to evaluate.")
        return
    gwin = sum(1 for r in rows if r[3] == "win")
    vwin = sum(1 for r in rows if r[5] == "win")
    vdead = sum(1 for r in rows if r[5] == "dead")
    vtime = sum(1 for r in rows if r[5] == "timeout")

    def pct(k):
        return f"{100.0 * k / n:.0f}%"

    md = [f"# Vision-agent evaluation ({n} certified envs, model `{cfg.model}`)\n",
          "Every env is oracle-certified (a proof witness exists), so **oracle-solvable = 100%** by "
          "construction. Two policies then play each env; the vision policy sees only the rendered frame.\n",
          "| policy | observation | solved |",
          "| --- | --- | ---: |",
          f"| oracle (proof) | code state | **100%** ({n}/{n}) |",
          f"| symbolic greedy | `engine.state()` dict | **{pct(gwin)}** ({gwin}/{n}) |",
          f"| **vision** | **rendered pixels** | **{pct(vwin)}** ({vwin}/{n}) — dead {vdead}, timeout {vtime} |",
          "",
          f"**The oracle→vision gap is {pct(n - vwin)}** — envs provably solvable that the pixel policy "
          "did not solve. That gap is the code-truth↔pixel training signal: the code environment scores "
          "the vision policy with certainty (it knows every death/timeout), which a VLM on pixels could not.\n",
          "## Per-env",
          "| command | mechanics | opt | greedy | vision |",
          "| --- | --- | ---: | --- | --- |"]
    for cmd, mech, opt, gr, gs, vr, vs in rows:
        md.append(f"| {cmd[:40]} | {mech} | {opt} | {gr} | {vr} ({vs}) |")
    md.append("\nSide-by-side GIFs (oracle proof vs vision play) in `outputs/vision/gifs/`.")
    text = "\n".join(md)
    (out / "vision_eval.md").write_text(text)
    print("\n" + text)
    print(f"\nwrote {out / 'vision_eval.md'}  ·  GIFs in {gif_dir}")

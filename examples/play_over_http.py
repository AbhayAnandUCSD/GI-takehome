#!/usr/bin/env python3
"""Play a certified world over HTTP with your own policy. No API key. No dependencies.

    Terminal 1:  python -m certgym.web
    Terminal 2:  python examples/play_over_http.py

This file imports NOTHING from certgym — only the Python standard library. That is the
point: the harness is reachable as plain JSON over HTTP, so your policy can be written in
any language, run on any machine, and use any model. Swap `your_policy` below for the real
thing and nothing else changes.

The loop is four calls:

    POST /api/play/catalog {}                     -> the certified worlds
    POST /api/play/new     {"id": ...}            -> a session
    POST /api/play/reset   {"session": ...}       -> the first frame
    POST /api/play/step    {"session": ..., "actions": [...]}  -> the next frame

Each frame comes back as a base64 PNG data URL — the same pixels a human sees, which is the
observation a vision policy would consume. `legal` tells you which actions the world accepts
right now; it is state-dependent, so take it as given rather than guessing. On a level with a
switch it includes the mouse-delta channel: aim_left/aim_right/aim_up/aim_down (nudge the aim
vector, free — they cost no time) and fire (shoot a ray along it). A shot only connects while
you stand on the turret.

Reward is sparse and code-defined: `success` flips true exactly when the objective is met.
`solutionLen` from /api/play/new is the oracle's PROVEN optimum in ticks — grid search is
complete, so nothing can beat it. Compare your step count against it if you want a score.
"""

import base64
import json
import random
import urllib.request

BASE = "http://localhost:8000"


def post(path, body):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req) as r:
        out = json.loads(r.read())
    if not out.get("ok"):
        raise SystemExit(f"{path} failed: {out.get('error')}")
    return out


def your_policy(frame_png: bytes, legal: list) -> str:
    """REPLACE ME. Observation in, one action out.

    `frame_png` is the rendered frame — raw PNG bytes, ready for an image model.
    `legal` is the list of actions this world accepts right now.

    This stand-in picks at random, which is exactly as good as it sounds. It exists to show
    the shape: whatever you drop in here — a VLM, a trained policy, a planner — plugs in at
    this one function and needs nothing else from the harness.
    """
    return random.choice([a for a in legal if a != "wait"])


def main():
    worlds = post("/api/play/catalog", {})["levels"]
    print(f"{len(worlds)} certified worlds available\n")

    world = worlds[0]
    game = post("/api/play/new", {"id": world["id"]})
    print(f"world     : {game['command']}")
    print(f"mechanics : {', '.join(game['mechanics'])}")
    print(f"objective : {game['objective']}")
    print(f"oracle    : solves it in {game['solutionLen']} ticks (proven optimal)\n")

    sid = game["session"]
    view = post("/api/play/reset", {"session": sid})

    for step in range(1, 41):
        frame = base64.b64decode(view["frame"].split(",", 1)[1])   # PNG bytes: your input
        action = your_policy(frame, view["legal"])
        view = post("/api/play/step", {"session": sid, "actions": [action]})
        if view["done"]:
            outcome = "SOLVED" if view["success"] else (
                "out of time" if view["truncated"] else "died")
            print(f"{outcome} after {step} steps (oracle: {game['solutionLen']})")
            return

    print(f"still going after 40 steps — the oracle needs {game['solutionLen']}.")
    print("A random policy will not solve a certified world; that is rather the point.")


if __name__ == "__main__":
    main()

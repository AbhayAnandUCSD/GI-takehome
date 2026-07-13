"""Smoke tests for the web layer (certgym/web/server.py).

These exercise the endpoint *functions* directly (no socket) against the offline
mock generator, so they're deterministic and fast — same discipline as the rest
of the suite. They assert the JSON contracts the browser relies on.
"""

from __future__ import annotations

from certgym.web import server


def test_generate_ships_and_returns_frames():
    out = server.generate({"prompt": "a maze with a locked door and a key",
                           "offline": True, "seed": 0})
    assert out["ok"] and out["shipped"]
    # the certification funnel is fully reported and all stages pass on a shipped env
    stages = [g["stage"] for g in out["funnel"]]
    assert stages == ["static", "instantiate", "degeneracy_pre", "oracle",
                      "witness_replay", "degeneracy_naive", "degeneracy_post", "coherence"]
    assert all(g["passed"] for g in out["funnel"])
    # the certified oracle solution comes back as base64-PNG frames (one more than steps)
    assert out["solveFrames"] and out["solveFrames"][0].startswith("data:image/png;base64,")
    assert len(out["solveFrames"]) == out["solutionLen"] + 1
    assert out["session"] and out["width"] > 0 and out["height"] > 0


def test_generate_empty_prompt_is_a_clean_error():
    out = server.generate({"prompt": "   ", "offline": True})
    assert out["ok"] is False and "empty" in out["error"]


def test_play_reset_then_step_round_trip():
    gen = server.generate({"prompt": "a twisty maze to the exit", "offline": True, "seed": 1})
    sid = gen["session"]

    reset = server.play_reset({"session": sid})
    assert reset["ok"] and reset["frame"].startswith("data:image/png;base64,")
    assert reset["steps"] == 0

    step = server.play_step({"session": sid, "action": "up"})
    assert step["ok"] and step["steps"] == 1
    assert step["frame"].startswith("data:image/png;base64,")
    assert step["event"] in {"move", "blocked", "wait"}  # a legal, non-terminal first move
    assert "done" in step and "success" in step and "terminal" in step


def test_play_rejects_bad_action_and_unknown_session():
    gen = server.generate({"prompt": "collect all the coins", "offline": True, "seed": 2})
    sid = gen["session"]
    server.play_reset({"session": sid})

    bad = server.play_step({"session": sid, "action": "teleport"})
    assert bad["ok"] is False and "bad action" in bad["error"]

    missing = server.play_step({"session": "does-not-exist", "action": "up"})
    assert missing["ok"] is False

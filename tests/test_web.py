"""Smoke tests for the web backend (certgym/web/server.py).

Generation is LLM-only now, so we don't exercise `/api/generate`'s model path here
(that needs a key + network). Instead we test the deterministic contracts the browser
relies on: the empty-prompt error, the health shape, and the human-play round trip —
seeding a session directly with a materialized level so no LLM is involved.
"""

from __future__ import annotations

from certgym.dsl.schema import (
    EnvSpec, GeneratorSpec, ObjectiveSpec, ObjectiveType, RewardSpec, Substrate, Template,
)
from certgym.engine.compose import materialize
from certgym.engine.grid.engine import GridEngine
from certgym.web import server


def _seed_session(sid: str = "test-sid") -> str:
    lvl = materialize(EnvSpec(Substrate.GRID, ObjectiveSpec(ObjectiveType.REACH_GOAL),
                              GeneratorSpec(template=Template.OPEN, width=8, height=6),
                              RewardSpec(), horizon=100, seed=0, command="test"))
    server._put_session(sid, {"level": lvl, "engine_cls": GridEngine, "human": None, "steps": 0})
    return sid


def test_health_reports_llm_flag():
    h = server.health()
    assert h["ok"] is True and "llm" in h


def test_generate_empty_prompt_is_a_clean_error():
    out = server.generate({"prompt": "   "})
    assert out["ok"] is False and "empty" in out["error"]


def test_play_reset_then_step_round_trip():
    sid = _seed_session()

    reset = server.play_reset({"session": sid})
    assert reset["ok"] and reset["frame"].startswith("data:image/png;base64,")
    assert reset["steps"] == 0

    step = server.play_step({"session": sid, "action": "up"})
    assert step["ok"] and step["steps"] == 1
    assert step["frame"].startswith("data:image/png;base64,")
    assert step["event"] in {"move", "blocked", "wait"}  # a legal, non-terminal first move
    assert "done" in step and "success" in step and "terminal" in step


def test_play_rejects_bad_action_and_unknown_session():
    sid = _seed_session("test-sid-2")
    server.play_reset({"session": sid})

    bad = server.play_step({"session": sid, "action": "teleport"})
    assert bad["ok"] is False and "bad action" in bad["error"]

    missing = server.play_step({"session": "does-not-exist", "action": "up"})
    assert missing["ok"] is False


# --------------------------------------------------------------------------- #
# batched actions + the state a PNG cannot carry                              #
# --------------------------------------------------------------------------- #
def _seed_ranged(sid: str = "ranged-sid") -> str:
    """A ranged session: switch behind lava, shootable only."""
    lvl = materialize(EnvSpec(Substrate.GRID, ObjectiveSpec(ObjectiveType.REACH_GOAL),
                              GeneratorSpec(template=Template.OPEN, width=12, height=10,
                                            n_switches=1),
                              RewardSpec(), horizon=200, seed=3, command="shoot the switch"))
    server._put_session(sid, {"level": lvl, "engine_cls": GridEngine, "human": None, "steps": 0})
    return sid


def test_play_step_applies_a_batch_in_order_and_renders_once():
    sid = _seed_session("batch-sid")
    server.play_reset({"session": sid})
    r = server.play_step({"session": sid, "actions": ["right", "right", "down"]})
    assert r["ok"] is True
    assert r["applied"] == 3 and len(r["events"]) == 3
    assert r["steps"] == 3
    assert r["frame"].startswith("data:image/png;base64,")   # ONE frame, not three


def test_play_step_single_action_form_is_unchanged():
    """The legacy {action: ...} shape must keep every key it had."""
    sid = _seed_session("legacy-sid")
    server.play_reset({"session": sid})
    r = server.play_step({"session": sid, "action": "up"})
    for k in ("ok", "frame", "done", "success", "terminal", "event", "t", "steps", "horizon"):
        assert k in r, f"legacy key {k!r} disappeared"
    assert r["steps"] == 1


def test_play_step_batch_stops_at_a_terminal():
    """Verbs after a win must NOT be applied — the batch drops on `done`."""
    from certgym.config import RunConfig, SearchBudget
    from certgym.oracle.grid_bfs import GridBFSOracle

    sid = _seed_session("term-sid")
    sess = server._get_session(sid)
    res = GridBFSOracle().solve(GridEngine.instantiate(sess["level"]), SearchBudget())
    witness = [a.value for a in res.witness]
    server.play_reset({"session": sid})
    r = server.play_step({"session": sid, "actions": witness + ["up"] * 5})
    assert r["success"] is True and r["done"] is True
    assert r["applied"] == len(witness), "kept stepping after the win"


def test_play_step_rejects_bad_batches():
    sid = _seed_session("bad-sid")
    server.play_reset({"session": sid})
    assert server.play_step({"session": sid, "actions": []})["ok"] is False
    assert "bad action" in server.play_step({"session": sid, "actions": ["teleport"]})["error"]
    assert server.play_step({"session": sid, "actions": ["up"] * 200})["ok"] is False


def test_play_step_rejects_a_verb_this_level_does_not_offer():
    """fire on a maze is a client bug — say so, don't silently burn a tick."""
    sid = _seed_session("illegal-sid")
    server.play_reset({"session": sid})
    r = server.play_step({"session": sid, "action": "fire"})
    assert r["ok"] is False and "bad action" in r["error"]


def test_play_view_exposes_what_the_mouse_needs():
    sid = _seed_session("view-sid")
    sess = server._get_session(sid)
    r = server.play_reset({"session": sid})
    assert r["agent"] == list(sess["level"].agent_start)
    assert r["aimMax"] is None, "a non-ranged level must not advertise an aim"
    assert "aim_left" not in r["legal"] and "fire" not in r["legal"]
    assert r["t"] == 0 and r["nStages"] >= 1


def test_ranged_play_view_and_free_aim_over_the_wire():
    sid = _seed_ranged()
    r = server.play_reset({"session": sid})
    assert r["aimMax"] == 5 and r["aim"] == [1, 0]
    assert "fire" in r["legal"]
    # aim verbs are FREE: the clock must not move across the wire either
    r2 = server.play_step({"session": sid, "actions": ["aim_up", "aim_up", "aim_left"]})
    assert r2["ok"] is True
    assert r2["aim"] == [0, -2], r2["aim"]
    assert r2["t"] == 0, "aiming cost a tick — aim must be free"


def test_play_reset_gives_a_fresh_engine():
    sid = _seed_session("fresh-sid")
    server.play_reset({"session": sid})
    server.play_step({"session": sid, "actions": ["right", "down"]})
    r = server.play_reset({"session": sid})
    assert r["t"] == 0 and r["steps"] == 0
    assert r["agent"] == list(server._get_session(sid)["level"].agent_start)

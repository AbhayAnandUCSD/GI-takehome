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

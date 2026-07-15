"""The plug-in policy contract — driven by fake clients, so no API key and no network.

The properties worth protecting here are about MEASUREMENT, not about whether a model is
any good: a policy's reported score has to be the policy's own, and a policy must not be
able to take an action the engine never offered.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from certgym import corpus
from certgym.agent import LLMPolicy, VisionPolicy, run_episode
from certgym.config import RunConfig
from certgym.engine.grid.engine import GridEngine
from certgym.engine.types import Action

PLAIN = next(c for c in corpus.load_corpus() if not c.level.is_ranged())
RANGED = next(c for c in corpus.load_corpus() if c.level.is_ranged())


class _Scripted:
    """Replays a fixed action list, then WAITs. Records what it was shown."""

    def __init__(self, actions=(), raises=False):
        self._actions = list(actions)
        self._raises = raises
        self.seen_user = []
        self.seen_system = []
        self.seen_frames = []

    def _next(self, system, user, options):
        self.seen_system.append(system)
        self.seen_user.append(user)
        if self._raises:
            raise RuntimeError("provider exploded")
        while self._actions:
            a = self._actions.pop(0)
            if a in options:
                return a
        return Action.WAIT.value if Action.WAIT.value in options else options[0]

    def choose(self, *, system, user, options, schema_name="choice"):
        return self._next(system, user, options)

    def choose_vision(self, *, system, user, frame, options, schema_name="vision_choice"):
        self.seen_frames.append(frame)
        return self._next(system, user, options)


def test_the_oracle_witness_replayed_by_a_policy_wins():
    """Sanity: a policy that happens to emit the proof solution must win, and its steps must
    equal the optimum. If this fails, the loop — not the model — is broken."""
    client = _Scripted([a.value for a in PLAIN.witness])
    r = run_episode(GridEngine, PLAIN.level, LLMPolicy(client), RunConfig())
    assert r.success and r.reason == "win"
    assert r.steps == PLAIN.solution_len == len(PLAIN.witness)
    assert r.fallbacks == 0


def test_result_bookkeeping():
    client = _Scripted([a.value for a in PLAIN.witness])
    r = run_episode(GridEngine, PLAIN.level, LLMPolicy(client), RunConfig())
    assert r.steps == len(r.actions)
    assert r.reason in {"win", "dead", "timeout", "budget"}


def test_a_failing_client_falls_back_to_wait_and_is_counted():
    """The load-bearing one. The archived policy fell back to a hand-coded BFS planner, so a
    rescued episode was scored partly on THAT planner rather than on the model. A fallback
    must be an inert no-op, and it must be visible in the result."""
    p = LLMPolicy(_Scripted(raises=True))
    r = run_episode(GridEngine, PLAIN.level, p, RunConfig())
    assert not r.success, "a broken client must not solve the level"
    assert set(r.actions) == {Action.WAIT}
    assert r.fallbacks == r.steps > 0


def test_vision_with_no_frame_falls_back_rather_than_peeking():
    """A vision policy denied pixels must NOT quietly read the symbolic map instead."""
    p = VisionPolicy(_Scripted([a.value for a in PLAIN.witness]))
    state = GridEngine.instantiate(PLAIN.level).reset()
    assert p.act(state, frame=None) == Action.WAIT
    assert p.fallbacks == 1


def test_vision_is_shown_pixels_not_the_map():
    """Pixels must be the observation. If the ASCII map leaked into the vision prompt, the
    vision-vs-symbolic gap would measure nothing at all."""
    client = _Scripted([a.value for a in PLAIN.witness])
    run_episode(GridEngine, PLAIN.level, VisionPolicy(client), RunConfig())

    assert client.seen_frames, "the vision policy must be handed rendered frames"
    f = client.seen_frames[0]
    assert isinstance(f, np.ndarray) and f.ndim == 3 and f.shape[2] == 3
    assert f.shape == (PLAIN.level.height * 32, PLAIN.level.width * 32, 3)

    eng = GridEngine.instantiate(PLAIN.level)
    ascii_map = eng.reset()["ascii"]
    longest_row = max(ascii_map.splitlines(), key=len)
    assert all(longest_row not in u for u in client.seen_user), "the ascii map leaked in"


def test_policies_only_ever_see_legal_actions():
    """A plain level must never be offered aim/fire — the engine's action_space is
    state-dependent and the policy must take it as given, not guess."""
    client = _Scripted([a.value for a in PLAIN.witness])
    run_episode(GridEngine, PLAIN.level, LLMPolicy(client), RunConfig())
    offered = " ".join(client.seen_user)
    assert "fire" not in offered and "aim_left" not in offered


def test_a_ranged_level_offers_the_mouse_delta_verbs():
    client = _Scripted([a.value for a in RANGED.witness])
    r = run_episode(GridEngine, RANGED.level, LLMPolicy(client), RunConfig())
    assert r.success, "replaying the proof solution must win the ranged level too"
    offered = " ".join(client.seen_user)
    assert "fire" in offered and "aim_left" in offered


def test_the_symbolic_policy_gets_the_aim_vector_and_vision_does_not():
    """The measurement-integrity rule. The aim ray is DRAWN, so a vision policy must read it
    off the picture — that is the mouse-delta channel under test. Handing it the vector as a
    number would measure nothing. The symbolic policy gets it: that's the control."""
    sym = _Scripted([a.value for a in RANGED.witness])
    run_episode(GridEngine, RANGED.level, LLMPolicy(sym), RunConfig())
    assert any("aim vector" in u for u in sym.seen_user)

    vis = _Scripted([a.value for a in RANGED.witness])
    run_episode(GridEngine, RANGED.level, VisionPolicy(vis), RunConfig())
    assert vis.seen_user and not any("aim vector" in u for u in vis.seen_user)


def test_the_call_budget_stops_the_episode_rather_than_finishing_it():
    """Past the LLM-call cap the archived loop handed the episode to a planner. Now it stops
    and reports 'budget' — an unsolved episode is a result, not something to paper over."""
    cfg = dataclasses.replace(RunConfig(), agent_max_llm_calls=3)
    client = _Scripted([a.value for a in PLAIN.witness])
    r = run_episode(GridEngine, PLAIN.level, LLMPolicy(client), cfg)
    assert r.reason == "budget" and r.steps == 3
    assert not r.success


def test_the_horizon_cap_is_honoured():
    cfg = dataclasses.replace(RunConfig(), agent_horizon_cap=4)
    r = run_episode(GridEngine, PLAIN.level, LLMPolicy(_Scripted()), cfg)
    assert r.steps <= 4


@pytest.mark.parametrize("glyph", ["~", "%", "S", "s", "T", "="])
def test_the_legend_covers_every_glyph_ascii_can_emit(glyph):
    """The staleness that actually bit: ice/mud and aim-shoot landed AFTER the policy's last
    edit, so `ascii()` emitted ~ % S s T = while the legend never defined them — the agent
    was told nothing about half the board and kept 'playing'."""
    from certgym.agent.policy import _SYSTEM
    assert glyph in _SYSTEM


def test_the_vision_prompt_does_not_call_mud_an_enemy():
    """The archived prompt said 'dark shapes that are not walls are enemies'. Once floors
    landed, mud (122,96,66) sat right next to box (176,118,60) and door (150,96,52) — so the
    model was being told to read crates and mud as monsters."""
    from certgym.agent.policy import _VISION_SYSTEM
    assert "dark shapes" not in _VISION_SYSTEM.lower()
    assert "mud" in _VISION_SYSTEM.lower() and "ice" in _VISION_SYSTEM.lower()
    assert "aiming" in _VISION_SYSTEM.lower(), "the drawn aim ray must be explained"

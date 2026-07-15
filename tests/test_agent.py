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

    def __init__(self, actions=(), raises=False, cell=None):
        self._actions = list(actions)
        self._raises = raises
        self.cell = cell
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

    def choose_vision_cell(self, *, system, user, frame, width, height,
                           schema_name="vision_cell"):
        self.seen_frames.append(frame)
        self.seen_user.append(user)
        if self._raises:
            raise RuntimeError("provider exploded")
        if self.cell is None:
            raise RuntimeError("no cell scripted")
        return self.cell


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


# --------------------------------------------------------------------------- #
# mouse -> aim: the ports must not drift from the engine or the browser        #
# --------------------------------------------------------------------------- #
def test_dial_verbs_agrees_with_the_engine_for_every_aim_pair():
    """DIFFERENTIAL: `dial_verbs` is a policy-side copy of the engine's own `_dial_seq`. Two
    implementations of the same arithmetic will drift eventually — so pin them against each
    other over the WHOLE aim box, not a sample."""
    from certgym.agent.policy import dial_verbs

    K = 5
    for cx in range(-K, K + 1):
        for cy in range(-K, K + 1):
            for tx in range(-K, K + 1):
                for ty in range(-K, K + 1):
                    mine = dial_verbs((cx, cy), (tx, ty), K)
                    theirs = GridEngine._dial_seq((cx, cy), (tx, ty))
                    assert mine == theirs, f"({cx},{cy})->({tx},{ty}): {mine} != {theirs}"


def test_dialling_actually_lands_on_the_requested_aim_and_costs_no_time():
    """The verbs must drive the REAL engine onto the aim we asked for — and aiming is free,
    so the clock must not move. (If this drifted, a policy would fire at the wrong angle and
    never know why.)"""
    from certgym.agent.policy import dial_verbs

    for target in [(5, 0), (-5, 0), (0, 5), (0, -5), (5, 3), (-2, 5), (5, 5), (-5, -5)]:
        eng = GridEngine.instantiate(RANGED.level)
        eng.reset()
        t0 = eng.t
        for a in dial_verbs(tuple(eng.aim), target, RANGED.level.aim_max):
            eng.step(a)
        assert tuple(eng.aim) == target, f"wanted {target}, landed {eng.aim}"
        assert eng.t == t0, "aiming must cost no time"


def test_aim_from_delta_lands_on_the_ring_and_never_zero():
    """Every direction normalises onto the ring of radius aim_max — the finest angular
    resolution the dial can express — and (0,0) is unreachable, which matters because
    `_raycast` rejects a zero aim outright (it would be a silent dud)."""
    import math

    from certgym.agent.policy import aim_from_delta

    K, agent = 5, (7, 7)
    for deg in range(360):
        r = math.radians(deg)
        cell = (agent[0] + 0.5 + 6 * math.cos(r), agent[1] + 0.5 + 6 * math.sin(r))
        aim = aim_from_delta(agent, cell, K)
        assert aim is not None, deg
        assert aim != (0, 0), deg
        assert max(abs(aim[0]), abs(aim[1])) == K, f"{deg}deg -> {aim} is off the ring"


def test_aim_from_delta_dead_zone():
    """Pointing at yourself yields None so the caller keeps its aim — never (0,0)."""
    from certgym.agent.policy import aim_from_delta

    assert aim_from_delta((3, 3), (3.5, 3.5), 5) is None


def test_pointing_at_the_switch_hits_it():
    """End to end, the property that matters: from the turret, name the switch's cell, run it
    through the same conversion the browser uses for a human click, and the shot connects."""
    from certgym.agent.policy import aim_from_delta, dial_verbs
    from certgym.engine.types import Event

    c = RANGED
    eng = GridEngine.instantiate(c.level)
    eng.reset()
    # Walk the witness up to the tick before it fires, so we are standing on the turret.
    for a in c.witness:
        if a == Action.FIRE:
            break
        eng.step(a)
    assert tuple(eng.agent) == tuple(eng.turret), "fixture: should be on the turret by now"

    switch = c.level.switches[0].pos
    aim = aim_from_delta(tuple(eng.agent), switch, c.level.aim_max)
    assert aim is not None
    for v in dial_verbs(tuple(eng.aim), aim, c.level.aim_max):
        eng.step(v)
    sr = eng.step(Action.FIRE)
    assert sr.event == Event.SHOOT, "pointing at the switch and firing must hit it"
    assert ("s", 0) in eng.neutralized


def test_a_policy_may_answer_with_a_batch():
    """Aiming IS a batch — `[aim…, FIRE]`. Charging a model call per free nudge would price a
    policy out of ever taking a shot, so run_episode applies a list in order."""
    class _Batcher:
        def act(self, state):
            return [Action.AIM_UP, Action.AIM_UP, Action.WAIT]

    r = run_episode(GridEngine, RANGED.level, _Batcher(), RunConfig())
    assert r.steps >= 3 and r.actions[:3] == [Action.AIM_UP, Action.AIM_UP, Action.WAIT]


def test_the_observation_tells_a_policy_where_the_turret_is():
    """FIRE only connects while standing on it. The frame draws the turret, but a picture
    cannot explain the rule — so the observation carries it, exactly as the web UI is
    already handed it."""
    ranged = GridEngine.instantiate(RANGED.level).reset()
    assert ranged["turret"] == list(RANGED.level.turret)
    plain = GridEngine.instantiate(PLAIN.level).reset()
    assert plain["turret"] is None, "a non-ranged level has no firing station"


def test_vision_on_the_turret_asks_where_to_shoot_and_emits_the_verbs():
    """The mouse. Standing on the turret, the model is asked WHICH CELL to shoot rather than
    which way to nudge — because the aim's magnitude is not recoverable from the frame at all
    (`_raycast` gcd-reduces it, so (2,1) and (4,2) draw the same ray). It answers with a cell;
    the policy converts to the exact AIM_*/FIRE verbs the engine has always taken."""
    c = RANGED
    eng = GridEngine.instantiate(c.level)
    state = eng.reset()
    for a in c.witness:                       # walk to the turret
        if a == Action.FIRE:
            break
        state = eng.step(a).obs
    assert tuple(eng.agent) == tuple(eng.turret)

    switch = c.level.switches[0].pos
    p = VisionPolicy(_Scripted(cell=(switch[0], switch[1])))
    out = p.act(state, frame=eng.render())

    assert isinstance(out, list), "a shot is a batch: [aim…, FIRE]"
    assert out[-1] == Action.FIRE
    assert all(a.value.startswith("aim_") for a in out[:-1])
    assert p.fallbacks == 0

    for a in out:                              # and it must actually connect
        sr = eng.step(a)
    assert sr.event.value == "shoot"
    assert ("s", 0) in eng.neutralized


def test_vision_off_the_turret_is_never_asked_where_to_shoot():
    """Off the turret a shot is inert, so there is nothing to ask about — the model should be
    picking a move to get there, not aiming into the void."""
    c = RANGED
    state = GridEngine.instantiate(c.level).reset()
    assert tuple(state["agent"]) != tuple(state["turret"])
    client = _Scripted([Action.UP.value], cell=(1, 1))
    p = VisionPolicy(client)
    out = p.act(state, frame=GridEngine.instantiate(c.level).render())
    assert not isinstance(out, list), "should be a plain move, not a shot batch"
    assert not any("Name the cell" in u for u in client.seen_user)

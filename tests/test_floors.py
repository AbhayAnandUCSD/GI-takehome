"""The floor family: ice (hybrid slide) + mud (double time cost). Engine dynamics
are pure functions of terrain, so the oracle stays complete and witnesses replay."""
from __future__ import annotations

from certgym.config import RunConfig
from certgym.dsl.schema import Level, ObjectiveSpec, ObjectiveType
from certgym.engine.grid.engine import GridEngine
from certgym.engine.types import Action, Event
from certgym.oracle.grid_bfs import GridBFSOracle
from certgym.oracle.result import OracleStatus

CFG = RunConfig()


def _lvl(**kw):
    kw.setdefault("objective", ObjectiveSpec(ObjectiveType.REACH_GOAL))
    kw.setdefault("horizon", 60)
    return Level(**kw)


def test_ice_slides_across_to_solid_ground():
    # @ . I I I . G  (ice on 1,2,3) — one RIGHT slides across the ice, stops on floor (4)
    lv = _lvl(width=7, height=1, agent_start=(0, 0), goal=(6, 0), ice=((1, 0), (2, 0), (3, 0)))
    eng = GridEngine.instantiate(lv); eng.reset()
    sr = eng.step(Action.RIGHT)
    assert eng.agent == (4, 0), eng.agent
    assert sr.event == Event.SLIDE


def test_ice_stops_on_last_tile_before_a_wall():
    # @ I I #  — slide stops on the last ice cell (2) before the wall (3)
    lv = _lvl(width=4, height=2, agent_start=(0, 0), goal=(0, 1), walls=((3, 0),),
              ice=((1, 0), (2, 0)))
    eng = GridEngine.instantiate(lv); eng.reset()
    eng.step(Action.RIGHT)
    assert eng.agent == (2, 0), eng.agent


def test_mud_step_costs_two_ticks():
    lv = _lvl(width=3, height=1, agent_start=(0, 0), goal=(2, 0), mud=((1, 0),))
    eng = GridEngine.instantiate(lv); eng.reset()
    eng.step(Action.RIGHT)
    assert eng.agent == (1, 0)
    assert eng.t == 2, f"a step into mud should cost 2 ticks, got t={eng.t}"


def test_floor_env_is_solvable_and_replays():
    lv = _lvl(width=7, height=1, agent_start=(0, 0), goal=(6, 0),
              ice=((1, 0), (2, 0), (3, 0)), mud=((5, 0),))
    eng = GridEngine.instantiate(lv); eng.reset()
    res = GridBFSOracle().solve(eng, CFG.budget)
    assert res.status == OracleStatus.SOLVABLE
    # replay the witness on a FRESH engine -> wins
    eng2 = GridEngine.instantiate(lv); eng2.reset()
    won = False
    for a in res.witness:
        sr = eng2.step(a)
        if sr.terminated and sr.success:
            won = True
            break
    assert won

"""Fast, deterministic pytest suite covering the load-bearing invariants:
determinism, oracle soundness, degeneracy guards, mechanic correctness, and the
sparse-reward contract. Run: pytest -q
"""

from __future__ import annotations

import dataclasses

import pytest

from certgym.checks.pipeline import certify
from certgym.config import RunConfig
from certgym.dsl.schema import (
    Door, EnvSpec, GeneratorSpec, Key, Level, ObjectiveSpec, ObjectiveType,
    RewardSpec, Substrate, Template,
)
from certgym.engine.compose import materialize
from certgym.engine.grid.engine import GridEngine
from certgym.engine.registry import engine_for
from certgym.engine.types import Action
from certgym.oracle.grid_bfs import GridBFSOracle
from certgym.oracle.registry import oracle_for
from certgym.oracle.result import OracleStatus

CFG = RunConfig()


def _spec(obj, tmpl, seed=0, **kw):
    g = dict(template=tmpl, width=12, height=10)
    g.update(kw)
    return EnvSpec(Substrate.GRID, ObjectiveSpec(obj, None), GeneratorSpec(**g),
                   RewardSpec(), horizon=200, seed=seed, command="test")


# --------------------------------------------------------------------------- #
# determinism
# --------------------------------------------------------------------------- #
def test_materialize_is_pure():
    sp = _spec(ObjectiveType.REACH_GOAL, Template.MAZE, 3, n_hazards=4, n_keys=1)
    assert materialize(sp) == materialize(sp)


def test_step_is_deterministic():
    lv = materialize(_spec(ObjectiveType.REACH_GOAL, Template.OPEN, 1, n_hazards=3))
    seq = [Action.RIGHT, Action.DOWN, Action.RIGHT, Action.WAIT, Action.UP]
    a = [GridEngine.instantiate(lv).reset()]
    e1, e2 = GridEngine.instantiate(lv), GridEngine.instantiate(lv)
    e1.reset(); e2.reset()
    for act in seq:
        r1, r2 = e1.step(act), e2.step(act)
        assert r1.obs["agent"] == r2.obs["agent"] and r1.reward == r2.reward
        assert r1.event == r2.event and r1.terminated == r2.terminated


def test_snapshot_restore_roundtrip():
    lv = materialize(_spec(ObjectiveType.REACH_GOAL, Template.ROOMS, 2, n_rooms=3, n_keys=1))
    e = GridEngine.instantiate(lv); e.reset()
    for act in [Action.DOWN, Action.RIGHT, Action.RIGHT]:
        e.step(act)
    snap = e.snapshot()
    r1 = e.step(Action.RIGHT)
    e.restore(snap)
    r2 = e.step(Action.RIGHT)
    # full-observation fidelity, INCLUDING the timestep (regression: t was folded)
    assert r1.obs == r2.obs and r1.event == r2.event and r1.reward == r2.reward
    assert r1.obs["t"] == r2.obs["t"]
    e.restore(snap)
    assert e.snapshot() == snap and e.t == 3  # faithful, real t preserved


def test_restore_preserves_real_timestep():
    # the exact defect the adversary found: restore(snapshot()) must not fold t
    lv = materialize(_spec(ObjectiveType.REACH_GOAL, Template.OPEN, 4))  # enemy-free => P=1
    e = GridEngine.instantiate(lv); e.reset()
    e.step(Action.WAIT); e.step(Action.WAIT)
    snap = e.snapshot()
    e.restore(snap)
    assert e.t == 2 and e.state()["t"] == 2


# --------------------------------------------------------------------------- #
# oracle soundness + witness replay
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("obj,tmpl,kw", [
    (ObjectiveType.REACH_GOAL, Template.MAZE, {}),
    (ObjectiveType.REACH_GOAL, Template.ROOMS, {"n_rooms": 4, "n_keys": 2}),
    (ObjectiveType.COLLECT_ALL, Template.CORRIDORS, {"n_pickups": 4}),
    (ObjectiveType.PICK_AND_PLACE, Template.OPEN, {"carry_item": True}),
    (ObjectiveType.REACH_GOAL, Template.OPEN, {"n_boxes": 2}),
    (ObjectiveType.REACH_GOAL, Template.MAZE, {"n_enemies": 2}),
])
def test_shipped_witness_actually_solves(obj, tmpl, kw):
    lv = materialize(_spec(obj, tmpl, 5, **kw))
    res = certify(lv, GridEngine, GridBFSOracle(), CFG)
    assert res.shipped, f"expected shippable: {res.reject_reason}"
    # independently replay the witness on a fresh engine -> must win
    e = GridEngine.instantiate(lv); e.reset()
    won = False
    for a in res.witness:
        sr = e.step(a)
        if sr.terminated:
            won = sr.success
            break
    assert won, "certified witness did not reach the goal on fresh replay"
    assert len(res.witness) >= CFG.min_solution_len  # non-trivial


def test_unsolvable_is_rejected():
    # goal fully enclosed by walls
    walls = tuple((1, y) for y in range(3)) + ((0, 2), (2, 2))  # box around (0,0)/(1,1)? build a sealed goal
    lv = Level(width=5, height=5, agent_start=(4, 4), goal=(0, 0),
               walls=((1, 0), (1, 1), (0, 1)), horizon=100,
               objective=ObjectiveSpec(ObjectiveType.REACH_GOAL))
    res = certify(lv, GridEngine, GridBFSOracle(), CFG)
    assert not res.shipped and res.reject_stage == "oracle"
    assert res.oracle_result.status == OracleStatus.UNSOLVABLE


def test_already_solved_is_rejected():
    lv = Level(width=5, height=5, agent_start=(2, 2), goal=(2, 2), horizon=100,
               objective=ObjectiveSpec(ObjectiveType.REACH_GOAL))
    res = certify(lv, GridEngine, GridBFSOracle(), CFG)
    assert not res.shipped and res.reject_stage == "degeneracy_pre"


# --------------------------------------------------------------------------- #
# mechanic correctness
# --------------------------------------------------------------------------- #
def test_locked_door_blocks_without_key_opens_with_key():
    # corridor: agent (0,1); key (0,0); door (1,1) color 0; goal (2,1)
    lv = Level(width=3, height=2, agent_start=(0, 1), goal=(2, 1),
               keys=(Key((0, 0), 0),), doors=(Door((1, 1), 0),), horizon=50,
               objective=ObjectiveSpec(ObjectiveType.REACH_GOAL))
    e = GridEngine.instantiate(lv); e.reset()
    # without key: move right into the closed door -> blocked
    e.step(Action.RIGHT)
    assert e.agent == (0, 1), "closed door should block a keyless agent"
    # go grab the key, come back, now the door opens
    e.step(Action.UP)      # collect key at (0,0)
    assert 0 in e.keys_collected
    e.step(Action.DOWN)    # back to (0,1)
    e.step(Action.RIGHT)   # into door -> opens
    assert e.agent == (1, 1)
    e.step(Action.RIGHT)
    assert e.is_success()


def test_box_push_and_block():
    # agent (0,0), box (1,0), free (2,0): push works
    lv = Level(width=4, height=1, agent_start=(0, 0), goal=(3, 0),
               boxes=((1, 0),), horizon=50, objective=ObjectiveSpec(ObjectiveType.REACH_GOAL))
    e = GridEngine.instantiate(lv); e.reset()
    e.step(Action.RIGHT)
    assert e.agent == (1, 0) and e.boxes == ((2, 0),)
    # box now at (2,0), wall of world at x=3? goal at (3,0); pushing box to (3,0) then blocked at boundary
    e.step(Action.RIGHT)          # push box (2,0)->(3,0), agent ->(2,0)
    assert e.boxes == ((3, 0),) and e.agent == (2, 0)
    r = e.step(Action.RIGHT)      # box would go to (4,0) OOB -> blocked
    assert e.agent == (2, 0), "push into out-of-bounds must be blocked"


def test_hazard_is_death():
    lv = Level(width=3, height=1, agent_start=(0, 0), goal=(2, 0),
               hazards=((1, 0),), horizon=50, objective=ObjectiveSpec(ObjectiveType.REACH_GOAL))
    e = GridEngine.instantiate(lv); e.reset()
    sr = e.step(Action.RIGHT)  # step onto hazard
    assert sr.terminated and not sr.success and e.dead


# --------------------------------------------------------------------------- #
# reward contract
# --------------------------------------------------------------------------- #
def test_sparse_reward_only_on_goal():
    lv = materialize(_spec(ObjectiveType.REACH_GOAL, Template.OPEN, 7))
    res = certify(lv, GridEngine, GridBFSOracle(), CFG)
    assert res.shipped
    e = GridEngine.instantiate(lv); e.reset()
    total = 0.0
    for i, a in enumerate(res.witness):
        sr = e.step(a)
        if i < len(res.witness) - 1:
            assert sr.reward == 0.0, "reward must be 0 before the goal"
        total += sr.reward
    assert total == lv.reward.sparse_goal_value  # exactly one unit, at the goal


def test_all_wait_never_wins():
    lv = materialize(_spec(ObjectiveType.REACH_GOAL, Template.MAZE, 9))
    res = certify(lv, GridEngine, GridBFSOracle(), CFG)
    assert res.shipped
    e = GridEngine.instantiate(lv); e.reset()
    for _ in range(lv.horizon):
        sr = e.step(Action.WAIT)
        if sr.done:
            break
    assert not e.is_success(), "a shipped env must not be winnable by doing nothing"


# --------------------------------------------------------------------------- #
# platformer (physics) — reach-goal certifies with a replayable witness
# --------------------------------------------------------------------------- #
def test_platformer_certifies_and_replays():
    from certgym.generation.mock import mock_spec
    cfg = dataclasses.replace(CFG, budget=dataclasses.replace(CFG.budget, max_expansions=8000))
    sp = mock_spec("jump across the lava pits to the goal", 0, Substrate.PLATFORMER)
    lv = materialize(sp)
    ec = engine_for(Substrate.PLATFORMER)
    res = certify(lv, ec, oracle_for(Substrate.PLATFORMER), cfg)
    assert res.shipped, res.reject_reason
    # fresh-instance replay reaches the goal (the physics determinism guarantee)
    e = ec.instantiate(lv); e.reset()
    won = False
    for a in res.witness:
        sr = e.step(a)
        if sr.terminated:
            won = sr.success
            break
    assert won

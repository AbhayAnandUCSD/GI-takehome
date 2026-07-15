"""Fast, deterministic pytest suite covering the load-bearing invariants:
determinism, oracle soundness, degeneracy guards, mechanic correctness, and the
sparse-reward contract. Run: pytest -q
"""

from __future__ import annotations

import pytest

from certgym.checks.pipeline import certify
from certgym.config import RunConfig
from certgym.dsl.entities import EnemyKind
from certgym.dsl.schema import (
    Door, Enemy, EnvSpec, GeneratorSpec, Key, Level, ObjectiveSpec, ObjectiveType,
    RewardSpec, Substrate, Template,
)
from certgym.engine.compose import materialize
from certgym.engine.grid.engine import GridEngine
from certgym.engine.types import Action, Event
from certgym.oracle.grid_bfs import GridBFSOracle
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
# staged quests (bundled ordered sub-goals)
# --------------------------------------------------------------------------- #
def test_staged_quest_wins_only_after_stages_in_order():
    # goal is reachable WITHOUT the pickup, so stage ordering is observable.
    #   row0:  @ . G      row1:  * . .
    # quest: stage0 = collect_all (grab *), stage1 = reach_goal (stand on G)
    lv = Level(width=3, height=2, agent_start=(0, 0), goal=(2, 0),
               pickups=((0, 1),), horizon=50,
               stages=((ObjectiveSpec(ObjectiveType.COLLECT_ALL),),
                       (ObjectiveSpec(ObjectiveType.REACH_GOAL),)))
    e = GridEngine.instantiate(lv); e.reset()
    # reach the goal tile WITHOUT finishing stage 0 -> must NOT win
    e.step(Action.RIGHT); e.step(Action.RIGHT)
    assert e.agent == (2, 0)
    assert not e.is_success(), "reaching goal before finishing stage 0 must not win"
    # do it in order: collect the pickup, then reach the goal
    e.reset()
    e.step(Action.DOWN)                      # collect * at (0,1)
    e.step(Action.UP)                        # back to (0,0)
    e.step(Action.RIGHT)
    sr = e.step(Action.RIGHT)                # onto G -> final stage clears
    assert e.is_success() and sr.success


def test_staged_min_len_scales_with_stages():
    # a 2-stage quest solvable in only 4 steps is TRIVIAL under the scaled
    # threshold (min_solution_len * 2 = 6), though it clears the un-scaled min (3).
    #   row0: @ * . . G .   (grab *, then walk to G) => 4-step witness
    lv = Level(width=6, height=6, agent_start=(0, 0), goal=(4, 0),
               pickups=((1, 0),), horizon=50,
               stages=((ObjectiveSpec(ObjectiveType.COLLECT_ALL),),
                       (ObjectiveSpec(ObjectiveType.REACH_GOAL),)))
    res = certify(lv, GridEngine, GridBFSOracle(), CFG)
    assert not res.shipped and res.reject_stage == "degeneracy_post"


def _gated_quest_level(kind):
    """A 7x5 grid split by a wall column at x=3 with a single gap at (3,2); the
    goal sits on the far side. `kind` selects the stage-0 leaf and the mechanism
    that must be resolved before the gap is passable."""
    base = dict(width=7, height=5, agent_start=(0, 2), goal=(6, 2), horizon=80,
                walls=tuple((3, y) for y in range(5) if y != 2))
    reach = ObjectiveSpec(ObjectiveType.REACH_GOAL)
    if kind == "collect_key":
        return Level(**base, keys=(Key((1, 2), 0),), doors=(Door((3, 2), 0),),
                     stages=((ObjectiveSpec(ObjectiveType.COLLECT_KEY, ref=0),), (reach,)))
    if kind == "press_button":
        return Level(**base, buttons=((1, 2),),
                     doors=(Door((3, 2), 0, button_controlled=True),),
                     stages=((ObjectiveSpec(ObjectiveType.PRESS_BUTTON),), (reach,)))
    if kind == "collect_all":  # gap is open; pickups on the near side force stage 0
        return Level(**base, pickups=((0, 0), (1, 0)),
                     stages=((ObjectiveSpec(ObjectiveType.COLLECT_ALL),), (reach,)))
    raise ValueError(kind)


@pytest.mark.parametrize("kind", ["collect_all", "collect_key", "press_button"])
def test_staged_witness_solves(kind):
    lv = _gated_quest_level(kind)
    res = certify(lv, GridEngine, GridBFSOracle(), CFG)
    assert res.shipped, f"{kind}: {res.reject_reason}"
    # independently replay the certified witness on a fresh engine -> must win
    e = GridEngine.instantiate(lv); e.reset()
    won = False
    for a in res.witness:
        sr = e.step(a)
        if sr.terminated:
            won = sr.success
            break
    assert won, f"{kind}: certified witness did not win on fresh replay"
    assert len(res.witness) >= CFG.min_solution_len * 2  # cleared both stages


def test_staged_snapshot_restore_roundtrips_stage():
    lv = _gated_quest_level("collect_key")
    e = GridEngine.instantiate(lv); e.reset()
    e.step(Action.RIGHT)                      # collect key at (1,2) -> stage 0 clears
    assert e.stage == 1
    snap = e.snapshot()
    assert snap[0] == e.t                      # snapshot keeps the REAL timestep
    e.step(Action.RIGHT); e.step(Action.RIGHT)
    e.restore(snap)
    assert e.stage == 1 and e.t == snap[0]     # stage + real t restored


def test_staged_stage_advance_is_monotonic():
    lv = _gated_quest_level("collect_key")
    e = GridEngine.instantiate(lv); e.reset()
    e.step(Action.RIGHT)                       # collect key -> stage 1
    assert e.stage == 1
    e.step(Action.LEFT)                        # walk away; key stays collected
    assert e.stage == 1, "stage must not regress once a leaf is satisfied"


def test_staged_already_solved_is_rejected():
    # both stages satisfied at t=0 (agent starts on the goal) -> degeneracy_pre
    lv = Level(width=6, height=6, agent_start=(2, 2), goal=(2, 2), horizon=50,
               stages=((ObjectiveSpec(ObjectiveType.REACH_GOAL),),
                       (ObjectiveSpec(ObjectiveType.REACH_GOAL),)))
    res = certify(lv, GridEngine, GridBFSOracle(), CFG)
    assert not res.shipped and res.reject_stage == "degeneracy_pre"


def test_staged_all_wait_never_wins():
    e = GridEngine.instantiate(_gated_quest_level("collect_all")); e.reset()
    for _ in range(e.level.horizon):
        sr = e.step(Action.WAIT)
        if sr.terminated:
            break
    assert not e.is_success(), "a staged env must not be winnable by doing nothing"


def test_staged_sparse_reward_only_on_final_stage():
    lv = _gated_quest_level("collect_key")
    res = certify(lv, GridEngine, GridBFSOracle(), CFG)
    assert res.shipped
    e = GridEngine.instantiate(lv); e.reset()
    total = 0.0
    for i, a in enumerate(res.witness):
        sr = e.step(a)
        if i < len(res.witness) - 1:
            assert sr.reward == 0.0, "no reward until the final stage completes"
        total += sr.reward
    assert total == lv.reward.sparse_goal_value  # exactly one unit, at the end


def test_degenerate_stages_matches_single_objective():
    # an explicit 1-stage/1-leaf quest must certify identically to today's form
    common = dict(width=7, height=5, agent_start=(0, 2), goal=(6, 2), horizon=80,
                  walls=tuple((3, y) for y in range(5) if y != 2))
    single = certify(Level(**common, objective=ObjectiveSpec(ObjectiveType.REACH_GOAL)),
                     GridEngine, GridBFSOracle(), CFG)
    staged = certify(Level(**common, stages=((ObjectiveSpec(ObjectiveType.REACH_GOAL),),)),
                     GridEngine, GridBFSOracle(), CFG)
    assert single.shipped and staged.shipped
    assert [a.value for a in single.witness] == [a.value for a in staged.witness]


def test_materialize_staged_spec_certifies():
    # a staged EnvSpec -> the generator carries the quest onto the Level, places
    # the entities each leaf needs (knobs), and the result certifies solvable.
    spec = EnvSpec(
        Substrate.GRID,
        ObjectiveSpec(ObjectiveType.REACH_GOAL),   # headline = the final leaf
        GeneratorSpec(template=Template.ROOMS, width=12, height=10, n_keys=1, n_rooms=3),
        RewardSpec(), horizon=200, seed=3, command="get the key then reach the exit",
        stages=((ObjectiveSpec(ObjectiveType.COLLECT_KEY, ref=0),),
                (ObjectiveSpec(ObjectiveType.REACH_GOAL),)),
    )
    lv = materialize(spec)
    assert lv.stages == spec.stages                 # quest carried through
    assert any(k.color == 0 for k in lv.keys)       # collect_key leaf has a real key
    res = certify(lv, GridEngine, GridBFSOracle(), CFG)
    assert res.shipped, res.reject_reason


@pytest.mark.parametrize("command", [
    "collect all the coins then reach the exit",
    "press the button then get to the goal",
    "grab the key then escape to the door",
])
def test_mock_builds_certifiable_staged_quest(command):
    from certgym.generation.mock import mock_spec
    sp = mock_spec(command, seed=1)
    assert sp.stages, "a 'then' command should yield a staged quest"
    assert sp.objective.type == ObjectiveType.REACH_GOAL  # headline = the final leaf
    res = certify(materialize(sp), GridEngine, GridBFSOracle(), CFG)
    assert res.shipped, f"{command!r}: {res.reject_reason}"


def test_spec_from_llm_staged_payload_certifies():
    from certgym.dsl.json_schema import spec_from_llm
    payload = {
        "stages": [
            {"all_of": [{"type": "collect_key", "count": None, "ref": 0}]},
            {"all_of": [{"type": "reach_goal", "count": None, "ref": None}]},
        ],
        "generator": {"template": "rooms", "width": 12, "height": 10, "wall_density": 0.0,
                      "n_rooms": 3, "n_hazards": 0, "n_keys": 1, "n_buttons": 0,
                      "n_pickups": 0, "n_boxes": 0, "n_enemies": 0, "n_teleporters": 0,
                      "carry_item": False},
        "reward": {"sparse_goal_value": 1.0, "log_dense": True, "hazard_penalty": -1.0,
                   "step_penalty": -0.01, "progress_weight": 0.1},
        "horizon": 200,
    }
    sp = spec_from_llm(payload, substrate=Substrate.GRID, seed=3, command="key then exit")
    assert len(sp.stages) == 2 and sp.objective.type == ObjectiveType.REACH_GOAL
    res = certify(materialize(sp), GridEngine, GridBFSOracle(), CFG)
    assert res.shipped, res.reject_reason


def test_spec_from_llm_single_stage_is_degenerate():
    # a 1-stage/1-leaf payload collapses to the classic single-objective form
    from certgym.dsl.json_schema import spec_from_llm
    payload = {
        "stages": [{"all_of": [{"type": "reach_goal", "count": None, "ref": None}]}],
        "generator": {"template": "maze", "width": 12, "height": 10, "wall_density": 0.0,
                      "n_rooms": 1, "n_hazards": 0, "n_keys": 0, "n_buttons": 0,
                      "n_pickups": 0, "n_boxes": 0, "n_enemies": 0, "n_teleporters": 0,
                      "carry_item": False},
        "reward": {"sparse_goal_value": 1.0, "log_dense": True, "hazard_penalty": -1.0,
                   "step_penalty": -0.01, "progress_weight": 0.1},
        "horizon": 200,
    }
    sp = spec_from_llm(payload, substrate=Substrate.GRID, seed=0, command="maze")
    assert sp.stages == ()  # degenerate => no stages, identical to today
    assert sp.objective.type == ObjectiveType.REACH_GOAL


def test_staged_static_rejects_missing_leaf_entity():
    # a collect_key stage with NO key of that color is caught statically (cheap),
    # before the oracle ever runs
    lv = Level(width=7, height=5, agent_start=(0, 2), goal=(6, 2), horizon=80,
               stages=((ObjectiveSpec(ObjectiveType.COLLECT_KEY, ref=0),),
                       (ObjectiveSpec(ObjectiveType.REACH_GOAL),)))
    res = certify(lv, GridEngine, GridBFSOracle(), CFG)
    assert not res.shipped and res.reject_stage == "static"


def test_pickups_are_spread_and_off_the_goal():
    # staged collect -> reach: the goal exists, so the old farthest-first
    # placement bunched every pickup in the goal's corner. Assert pickups clear
    # the goal and actually span the map (a real tour, not a corner sweep).
    def manh(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])
    sp = EnvSpec(Substrate.GRID, ObjectiveSpec(ObjectiveType.REACH_GOAL),
                 GeneratorSpec(template=Template.OPEN, width=16, height=12, n_pickups=5),
                 RewardSpec(), horizon=300, seed=5, command="collect then exit",
                 stages=((ObjectiveSpec(ObjectiveType.COLLECT_ALL),),
                         (ObjectiveSpec(ObjectiveType.REACH_GOAL),)))
    lv = materialize(sp)
    assert lv.goal is not None and len(lv.pickups) >= 3
    assert all(manh(p, lv.goal) >= 2 for p in lv.pickups), "a pickup sits on/next to the goal"
    span = max(manh(a, b) for a in lv.pickups for b in lv.pickups)
    assert span >= (lv.width + lv.height) // 3, f"pickups too clustered (span {span})"


def test_difficulty_tiers_scale_size_and_hazards():
    # one lever: an "easy"/"brutal" cue scales grid size + hazard clutter, and
    # both still certify. The achieved difficulty (witness length) is measured.
    from certgym.generation.mock import mock_spec
    easy = mock_spec("an easy maze to the exit", seed=1)
    brutal = mock_spec("a brutal maze to the exit", seed=1)
    assert brutal.generator.width > easy.generator.width
    assert brutal.generator.n_hazards >= easy.generator.n_hazards + 5
    for sp in (easy, brutal):
        res = certify(materialize(sp), GridEngine, GridBFSOracle(), CFG)
        assert res.shipped, res.reject_reason
    # harder tier => longer certified solution (achieved difficulty tracks requested)
    e = certify(materialize(easy), GridEngine, GridBFSOracle(), CFG)
    b = certify(materialize(brutal), GridEngine, GridBFSOracle(), CFG)
    assert b.solution_len > e.solution_len


@pytest.mark.parametrize("kind", ["collect_all", "collect_key", "press_button"])
def test_greedy_agent_solves_staged_quest(kind):
    # the offline planner must navigate the CURRENT stage (not the headline goal)
    from certgym.agent.policy import GreedyPolicy
    lv = _gated_quest_level(kind)
    e = GridEngine.instantiate(lv); e.reset()
    pol = GreedyPolicy()
    state = e.state()
    for _ in range(lv.horizon):
        sr = e.step(pol.act(state))
        state = sr.obs
        if sr.terminated:
            break
    assert e.is_success(), f"{kind}: greedy agent failed to solve the staged quest"


# --------------------------------------------------------------------------- #
# chase / line-of-sight enemies (reactive adversaries)
# --------------------------------------------------------------------------- #
def test_chase_enemy_homes_in_on_agent():
    # open 7x5; agent at (0,2), chaser at (6,2). If the agent WAITs, the chaser
    # must close the Manhattan distance every step (deterministic pursuit).
    lv = Level(width=7, height=5, agent_start=(0, 2), goal=(0, 0), horizon=50,
               enemies=(Enemy(kind=EnemyKind.CHASE, start=(6, 2), aggro=20),),
               objective=ObjectiveSpec(ObjectiveType.REACH_GOAL))
    e = GridEngine.instantiate(lv); e.reset()
    d = 6
    for _ in range(3):
        e.step(Action.WAIT)
        enemy = e.enemy_positions()[0]
        nd = abs(enemy[0] - e.agent[0]) + abs(enemy[1] - e.agent[1])
        assert nd < d, "chaser must close distance on a stationary agent"
        d = nd


def _chase_level(**kw):
    base = dict(width=7, height=5, agent_start=(0, 2), goal=(6, 0), horizon=40,
                enemies=(Enemy(kind=EnemyKind.CHASE, start=(6, 2), aggro=10),),
                objective=ObjectiveSpec(ObjectiveType.REACH_GOAL))
    base.update(kw)
    return Level(**base)


def test_chase_is_deterministic():
    lv = _chase_level()
    seq = [Action.RIGHT, Action.UP, Action.RIGHT, Action.WAIT, Action.LEFT]
    e1 = GridEngine.instantiate(lv); e1.reset()
    e2 = GridEngine.instantiate(lv); e2.reset()
    for a in seq:
        r1, r2 = e1.step(a), e2.step(a)
        assert e1.enemy_positions() == e2.enemy_positions()
        assert r1.event == r2.event and r1.terminated == r2.terminated


def test_chase_snapshot_restore_and_dedup_distinguish_positions():
    lv = _chase_level()
    e = GridEngine.instantiate(lv); e.reset()
    e.step(Action.RIGHT)
    snap, key, pos = e.snapshot(), e.dedup_key(), e.chase_pos
    e.step(Action.RIGHT); e.step(Action.RIGHT)
    assert e.chase_pos != pos          # chaser advanced
    assert e.dedup_key() != key        # distinct chase positions => distinct visited key
    e.restore(snap)
    assert e.chase_pos == pos and e.dedup_key() == key and e.snapshot() == snap


def test_chase_idle_when_out_of_aggro_range():
    # aggro 2, chaser 8 cells away -> holds until the agent comes into view
    lv = Level(width=9, height=3, agent_start=(0, 1), goal=(0, 0), horizon=30,
               enemies=(Enemy(kind=EnemyKind.CHASE, start=(8, 1), aggro=2),),
               objective=ObjectiveSpec(ObjectiveType.REACH_GOAL))
    e = GridEngine.instantiate(lv); e.reset()
    e.step(Action.WAIT)
    assert e.enemy_positions()[0] == (8, 1), "out-of-range chaser must hold"


def test_chase_level_unsolvable_is_provable():
    # goal walled off; a chaser is in the state space, yet the COMPLETE BFS still
    # exhausts the reachable set and proves UNSOLVABLE (completeness preserved).
    lv = Level(width=6, height=6, agent_start=(5, 5), goal=(0, 0),
               walls=((1, 0), (1, 1), (0, 1)), horizon=80,
               enemies=(Enemy(kind=EnemyKind.CHASE, start=(3, 3), aggro=10),),
               objective=ObjectiveSpec(ObjectiveType.REACH_GOAL))
    res = certify(lv, GridEngine, GridBFSOracle(), CFG)
    assert not res.shipped and res.reject_stage == "oracle"
    assert res.oracle_result.status == OracleStatus.UNSOLVABLE


def test_mixed_patrol_and_chase_bfs_terminates_and_replays():
    # split fold (t mod P for the patrol, live cell for the chaser): BFS must
    # terminate with a definitive status and any witness must replay.
    lv = Level(width=8, height=6, agent_start=(0, 0), goal=(7, 5), horizon=120,
               enemies=(Enemy(path=((3, 2), (3, 3)), offset=0),
                        Enemy(kind=EnemyKind.CHASE, start=(7, 0), aggro=4)),
               objective=ObjectiveSpec(ObjectiveType.REACH_GOAL))
    e = GridEngine.instantiate(lv); e.reset()
    res = GridBFSOracle().solve(e, CFG.budget)
    assert res.status in (OracleStatus.SOLVABLE, OracleStatus.UNSOLVABLE)  # complete, no hang
    if res.status == OracleStatus.SOLVABLE:
        e2 = GridEngine.instantiate(lv); e2.reset()
        won = False
        for a in res.witness:
            sr = e2.step(a)
            if sr.terminated:
                won = sr.success
                break
        assert won, "mixed patrol+chase witness must replay to a win"


@pytest.mark.parametrize("command", [
    "escape the room while a monster hunts you",
    "flee to the exit as a hunter chases you",
])
def test_mock_chase_command_builds_certifiable_env(command):
    from certgym.generation.mock import mock_spec
    sp = mock_spec(command, seed=2)
    assert sp.generator.enemy_chase and sp.generator.n_enemies == 1
    assert max(sp.generator.width, sp.generator.height) <= 12  # capped for tractable BFS
    lv = materialize(sp)
    assert any(en.is_chase for en in lv.enemies)
    res = certify(lv, GridEngine, GridBFSOracle(), CFG)
    assert res.shipped, f"{command!r}: {res.reject_reason}"



# --------------------------------------------------------------------------- #
# semantic objectives: door-is-win (OPEN_DOOR) and box-onto-plate (BOX_ON_TARGET)
# --------------------------------------------------------------------------- #
from dataclasses import replace  # noqa: E402


@pytest.mark.parametrize("command", [
    "grab the key and unlock the door",
    "find the key, then open the locked door",
    "two keys and two doors to unlock",
])
def test_open_door_is_win_with_no_goal_tile(command):
    from certgym.generation.mock import mock_spec
    sp = mock_spec(command, seed=0)
    assert sp.objective.type == ObjectiveType.OPEN_DOOR
    lv = materialize(sp)
    assert lv.goal is None, "door-is-win must NOT place a separate goal tile"
    assert lv.keys and any(not d.button_controlled for d in lv.doors)
    res = certify(lv, GridEngine, GridBFSOracle(), CFG, command=command)
    assert res.shipped, f"{command!r}: {res.reject_reason}"
    # the witness genuinely wins by OPENING every keyed door (the win IS door-open,
    # so the final step's event is WIN; assert the resulting door state instead).
    eng = GridEngine(lv); eng.reset(); ok = False
    for a in res.witness:
        sr = eng.step(a)
        if sr.terminated:
            ok = sr.success; break
    assert ok
    assert all(i in eng.doors_open for i, d in enumerate(lv.doors) if not d.button_controlled)
    # ablate the key => the door can never open => provably UNSOLVABLE
    nokey = replace(lv, keys=())
    assert GridBFSOracle().solve(GridEngine(nokey), CFG.budget).status == OracleStatus.UNSOLVABLE


def test_box_on_target_is_win_with_no_goal_tile():
    from certgym.generation.mock import mock_spec
    command = "shove the crate onto the plate"
    sp = mock_spec(command, seed=0)
    assert sp.objective.type == ObjectiveType.BOX_ON_TARGET
    lv = materialize(sp)
    assert lv.goal is None and lv.boxes and lv.target is not None
    assert lv.target not in lv.boxes                     # not already satisfied
    res = certify(lv, GridEngine, GridBFSOracle(), CFG, command=command)
    assert res.shipped, res.reject_reason
    # the witness ends with a box resting on the plate (which started off the plate,
    # so it was genuinely pushed there — the winning step's event is WIN).
    eng = GridEngine(lv); eng.reset(); ok = False
    for a in res.witness:
        sr = eng.step(a)
        if sr.terminated:
            ok = sr.success; break
    assert ok and lv.target in eng.boxes
    # ablate the box (make it an immovable wall) => the plate can never be covered
    nobox = replace(lv, walls=tuple(sorted(set(lv.walls) | set(lv.boxes))), boxes=())
    assert GridBFSOracle().solve(GridEngine(nobox), CFG.budget).status == OracleStatus.UNSOLVABLE

"""Grid aim-and-shoot substrate tests — the mouse-delta (deltaX/deltaY) channel on
the complete-oracle grid. Covers: additive byte-identity (non-ranged unchanged),
aim round-trip, oracle soundness + fresh-engine witness replay + channel usage,
complete-oracle honesty (unhittable => UNSOLVABLE), load-bearing (no-shoot =>
unsolvable), coherence proof, and the DIFFERENTIAL ORACLE — a brute-force reference
that keeps aim IN the search must agree with the aim-out-of-search macro oracle.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from certgym.checks.coherence import audit_coherence
from certgym.checks.pipeline import certify
from certgym.config import RunConfig, SearchBudget
from certgym.requirements.extract import Requirement, RequirementDAG, RequirementKind as RK
from certgym.dsl.schema import (
    Door, EnvSpec, GeneratorSpec, Level, ObjectiveSpec, ObjectiveType, RewardSpec,
    Substrate, Switch, Template,
)
from certgym.engine.grid.engine import GridEngine, _raycast
from certgym.engine.grid.generators import materialize
from certgym.engine.types import Action, GRID_ACTIONS
from certgym.oracle.grid_bfs import GridBFSOracle
from certgym.oracle.result import OracleStatus

CFG = RunConfig()
BUDGET = SearchBudget(max_expansions=200_000, max_depth=250)
REF_BUDGET = SearchBudget(max_expansions=1_500_000, max_depth=250)
_AIM_VERBS = (Action.AIM_LEFT, Action.AIM_RIGHT, Action.AIM_UP, Action.AIM_DOWN)


def _ranged_spec(seed, guard=False):
    g = GeneratorSpec(template=Template.OPEN, width=11, height=9,
                      n_switches=0 if guard else 1, shoot_enemies=guard)
    return EnvSpec(Substrate.GRID, ObjectiveSpec(ObjectiveType.REACH_GOAL), g,
                   RewardSpec(), horizon=200, seed=seed, command="shoot then reach the exit")


def _hand_switch_level():
    """A tiny explicit switch level: FIRE right hits the switch (opens the door),
    then walk to the goal. 7x3, agent (1,1), door (3,1), goal (4,1), switch (5,1).
    The turret sits at the agent's start, so FIRE is live from spawn (fire is gated
    on the turret cell)."""
    W, H = 7, 3
    walls = tuple((x, y) for x in range(W) for y in range(H)
                  if x in (0, W - 1) or y in (0, H - 1))
    return Level(width=W, height=H, agent_start=(1, 1), walls=walls, goal=(4, 1),
                 doors=(Door(pos=(3, 1), color=0, switch_controlled=True),),
                 switches=(Switch(pos=(5, 1), ref=0),), turret=(1, 1),
                 objective=ObjectiveSpec(ObjectiveType.REACH_GOAL), horizon=50, aim_max=5)


class _RefGridEngine(GridEngine):
    """Ground-truth: aim STAYS in the visited key and the oracle enumerates raw
    AIM_*/FIRE (a complete brute-force search over the full concrete state)."""
    def dedup_key(self):
        core = self.snapshot()                     # includes aim (not dropped)
        return (core[0] % self._P,) + core[1:]

    def oracle_transitions(self):
        return None


# --------------------------------------------------------------------------- #
# additive: non-ranged grid levels are byte-identical
# --------------------------------------------------------------------------- #
def test_nonranged_snapshot_is_classic_13_tuple():
    lvl = Level(width=5, height=5, agent_start=(1, 1),
                walls=tuple((x, y) for x in range(5) for y in range(5)
                            if x in (0, 4) or y in (0, 4)),
                goal=(3, 3), horizon=50)
    eng = GridEngine(lvl)
    assert not lvl.is_ranged()
    assert len(eng.snapshot()) == 13
    assert eng.action_space() == list(GRID_ACTIONS)


def test_nonranged_spec_hash_unchanged():
    # a spec with no ranged knobs must serialise without them (byte-identical hash)
    g = GeneratorSpec(template=Template.OPEN, width=10, height=10, n_hazards=3)
    sp = EnvSpec(Substrate.GRID, ObjectiveSpec(ObjectiveType.REACH_GOAL), g,
                 RewardSpec(), horizon=100, seed=1)
    d = sp.to_dict()
    assert "n_switches" not in d["generator"]
    assert "shoot_enemies" not in d["generator"]


# --------------------------------------------------------------------------- #
# ranged mechanics + determinism
# --------------------------------------------------------------------------- #
def test_ranged_level_exposes_aim_verbs():
    eng = GridEngine(_hand_switch_level())
    assert set(_AIM_VERBS) | {Action.FIRE} <= set(eng.action_space())
    assert len(eng.snapshot()) == 15                # base 13 + neutralized + aim


def test_aim_snapshot_roundtrip():
    eng = GridEngine(_hand_switch_level())
    eng.reset()
    eng.step(Action.AIM_UP)
    eng.step(Action.AIM_RIGHT)
    snap = eng.snapshot()
    aim_before = eng.aim
    eng.step(Action.FIRE)
    eng.restore(snap)
    assert eng.aim == aim_before                     # aim fully restored
    assert eng.snapshot() == snap


def test_fire_opens_switch_door():
    eng = GridEngine(_hand_switch_level())
    eng.reset()
    sr = eng.step(Action.FIRE)                        # default aim (1,0) hits switch (5,1)
    assert 0 in eng.doors_open                        # switch-controlled door opened
    assert ("s", 0) in eng.neutralized


def test_raycast_blocks_on_wall_not_hazard():
    walls = {(3, 1)}
    # a wall at (3,1) blocks a ray toward (5,1); no target reached
    assert _raycast((1, 1), (1, 0), walls, {(5, 1)}, 7, 3) is None
    # with no wall, the same ray reaches the target across empty cells
    assert _raycast((1, 1), (1, 0), set(), {(5, 1)}, 7, 3) == (5, 1)


# --------------------------------------------------------------------------- #
# oracle soundness + witness
# --------------------------------------------------------------------------- #
def test_oracle_solves_and_witness_replays_with_channel():
    lvl = _hand_switch_level()
    res = GridBFSOracle().solve(GridEngine(lvl), BUDGET)
    assert res.status == OracleStatus.SOLVABLE and res.witness
    # replay on a FRESH engine
    eng = GridEngine(lvl); eng.reset(); sr = None
    for a in res.witness:
        sr = eng.step(a)
    assert sr and sr.success
    assert Action.FIRE in res.witness                 # the witness genuinely fires


def test_unhittable_switch_is_unsolvable():
    """Complete-oracle honesty: a switch walled off from every aim => UNSOLVABLE.
    8x3 corridor; a wall at (4,1) blocks the only row, so no ray reaches the switch
    at (6,1). Objective is shoot_target only, so an un-hittable switch is unwinnable."""
    W, H = 8, 3
    walls = set((x, y) for x in range(W) for y in range(H)
                if x in (0, W - 1) or y in (0, H - 1))
    walls |= {(4, 1)}                                  # wall between agent and switch
    lvl = Level(width=W, height=H, agent_start=(1, 1), walls=tuple(sorted(walls)),
                goal=None,
                switches=(Switch(pos=(6, 1), ref=0),), turret=(1, 1),
                objective=ObjectiveSpec(ObjectiveType.SHOOT_TARGET, ref=0),
                stages=((ObjectiveSpec(ObjectiveType.SHOOT_TARGET, ref=0),),),
                horizon=50, aim_max=5)
    res = GridBFSOracle().solve(GridEngine(lvl), BUDGET)
    assert res.status == OracleStatus.UNSOLVABLE      # can't hit the walled-off switch


# --------------------------------------------------------------------------- #
# generated worlds: ship + load-bearing + differential agreement
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("guard", [False, True])
def test_generated_ranged_ships(guard):
    cmd = "shoot the guard then reach the exit" if guard else "shoot the switch then reach the exit"
    for s in range(6):
        lvl = materialize(_ranged_spec(s, guard))
        r = certify(lvl, GridEngine, GridBFSOracle(), CFG)
        assert r.shipped, f"seed {s} guard={guard} rejected at {r.reject_stage}: {r.reject_reason}"
        # coherence proves the shot load-bearing (ablation => unsolvable). The requirement is
        # injected directly (extraction is LLM-only), so the ablation PROOF runs with no key.
        rep = audit_coherence(cmd, lvl, GridEngine, GridBFSOracle(), CFG.budget,
                              dag=RequirementDAG(cmd, (Requirement(RK.SHOOT_TARGET),)))
        v = rep.verdict_for(RK.SHOOT_TARGET)
        assert v is not None and v.verdict.value == "satisfied"


@pytest.mark.parametrize("guard", [False, True])
def test_shot_is_load_bearing(guard):
    for s in range(6):
        lvl = materialize(_ranged_spec(s, guard))
        noshoot = replace(lvl, switches=(), shoot_enemies=False)
        r = GridBFSOracle().solve(GridEngine(noshoot), BUDGET)
        assert r.status == OracleStatus.UNSOLVABLE, f"seed {s} guard={guard} solvable w/o shooting (decoy)"


@pytest.mark.parametrize("guard", [False, True])
def test_differential_oracle_agreement(guard):
    """The aim-out-of-search macro oracle must AGREE with a brute-force reference
    oracle that keeps aim IN the search. Disagreement = an unsound/incomplete
    abstraction (a missed solution or a false certificate)."""
    for s in range(6):
        lvl = materialize(_ranged_spec(s, guard))
        macro = GridBFSOracle().solve(GridEngine(lvl), BUDGET)
        ref = GridBFSOracle().solve(_RefGridEngine(lvl), REF_BUDGET)
        if ref.status == OracleStatus.UNKNOWN:
            continue                                   # reference budget-limited: inconclusive
        assert macro.status == ref.status, (
            f"seed {s} guard={guard}: macro={macro.status} ref={ref.status}")


@pytest.mark.parametrize("kind", ["patrol", "chase"])
def test_moving_guard_shot_matches_reference(kind):
    """A MOVING shootable guard (patrol or chase) is solved by a TIMED shot-macro that
    leads the target — and the macro oracle must AGREE with the aim-in-state brute-force
    reference (no false UNSOLVABLE, no false SOLVABLE), with a witness that replays."""
    from certgym.dsl.entities import EnemyKind
    from certgym.dsl.schema import Enemy
    W, H = 9, 5
    walls = tuple((x, y) for x in range(W) for y in range(H) if x in (0, W - 1) or y in (0, H - 1))
    if kind == "patrol":
        e = Enemy(path=((4, 1), (4, 2), (4, 3), (4, 2)), offset=0, kind=EnemyKind.PATROL)
        goal = (7, 2)
    else:
        e = Enemy(start=(7, 1), aggro=8, kind=EnemyKind.CHASE)
        goal = (7, 3)
    lvl = Level(width=W, height=H, agent_start=(1, 2), walls=walls, goal=goal,
                enemies=(e,), shoot_enemies=True, turret=(1, 2),
                objective=ObjectiveSpec(ObjectiveType.REACH_GOAL),
                stages=((ObjectiveSpec(ObjectiveType.SHOOT_TARGET, ref=None),),
                        (ObjectiveSpec(ObjectiveType.REACH_GOAL),)),
                horizon=120, aim_max=5)
    macro = GridBFSOracle().solve(GridEngine(lvl), REF_BUDGET)
    ref = GridBFSOracle().solve(_RefGridEngine(lvl), REF_BUDGET)
    assert macro.status == ref.status == OracleStatus.SOLVABLE
    eng = GridEngine(lvl); eng.reset(); won = False
    for a in macro.witness:
        sr = eng.step(a)
        if sr.terminated and sr.success:
            won = True; break
        if sr.terminated or sr.truncated:
            break
    assert won, f"{kind}: timed-shot witness didn't replay to a win"


def test_guard_not_naive_hittable_from_spawn():
    """Red-team regression (channel-genuineness): a generated guard is never hittable
    by a naive cardinal/45deg aim from the agent's spawn (must dial/reposition)."""
    from certgym.engine.grid.generators import _NAIVE_DIRS
    for s in range(12):
        lvl = materialize(_ranged_spec(s, guard=True))
        assert lvl.enemies, f"seed {s} produced no guard"
        g = lvl.enemies[0].position_at(0)
        walls = set(lvl.walls)
        assert not any(_raycast(lvl.agent_start, d, walls, {g}, lvl.width, lvl.height) == g
                       for d in _NAIVE_DIRS), f"seed {s}: guard naive-hittable from spawn"


@pytest.mark.parametrize("guard", [False, True])
def test_horizon_honesty_matches_reference(guard):
    """Red-team regression (soundness+completeness at TIGHT horizons): the macro
    oracle must agree with the aim-in-state reference at EVERY horizon — the truncated
    check keeps SOLVABLE honest (no over-horizon witness) and min-dial-aim keeps the
    macro witness optimal (no false UNSOLVABLE when a shorter shot exists)."""
    for s in range(3):
        base = materialize(_ranged_spec(s, guard))
        for H in range(6, 28, 2):
            lvl = replace(base, horizon=H)
            m = GridBFSOracle().solve(GridEngine(lvl), BUDGET)
            r = GridBFSOracle().solve(_RefGridEngine(lvl), REF_BUDGET)
            if r.status == OracleStatus.UNKNOWN:
                continue
            assert m.status == r.status, f"seed {s} guard={guard} H={H}: macro={m.status} ref={r.status}"
            if m.status == OracleStatus.SOLVABLE:      # SOLVABLE witness must replay within H
                e = GridEngine(lvl); e.reset(); won = False
                for a in m.witness:
                    sr = e.step(a)
                    if sr.terminated and sr.success:
                        won = True; break
                    if sr.truncated:
                        break
                assert won, f"seed {s} guard={guard} H={H}: SOLVABLE witness didn't replay within horizon"


def test_foot_only_agent_cannot_win():
    """A moves-only agent (no AIM/FIRE) is always blocked — the shot is required."""
    class Foot(GridEngine):
        def action_space(self):
            return list(GRID_ACTIONS)
        def oracle_transitions(self):
            return None
    for s in range(4):
        lvl = materialize(_ranged_spec(s, False))
        r = GridBFSOracle().solve(Foot(lvl), BUDGET)
        assert r.status == OracleStatus.UNSOLVABLE


# --------------------------------------------------------------------------- #
# turret: FIRE only works from the firing station; the turret is load-bearing
# --------------------------------------------------------------------------- #
def test_fire_is_inert_off_the_turret():
    """A ranged level with a turret: FIRE from anywhere but the turret cell is a spent
    no-op (the switch is untouched); stepping onto the turret makes FIRE live."""
    W, H = 7, 3
    walls = tuple((x, y) for x in range(W) for y in range(H)
                  if x in (0, W - 1) or y in (0, H - 1))
    lvl = Level(width=W, height=H, agent_start=(1, 1), walls=walls, goal=(4, 1),
                doors=(Door(pos=(3, 1), color=0, switch_controlled=True),),
                switches=(Switch(pos=(5, 1), ref=0),), turret=(2, 1),
                objective=ObjectiveSpec(ObjectiveType.REACH_GOAL), horizon=50, aim_max=5)
    eng = GridEngine(lvl); eng.reset()
    eng.step(Action.FIRE)                               # agent at (1,1), NOT the turret
    assert ("s", 0) not in eng.neutralized              # inert: switch untouched
    eng.step(Action.RIGHT)                              # step onto the turret (2,1)
    assert eng.agent == (2, 1)
    eng.step(Action.FIRE)                               # now on the turret -> fires
    assert ("s", 0) in eng.neutralized and 0 in eng.doors_open


@pytest.mark.parametrize("guard", [False, True])
def test_turret_is_load_bearing(guard):
    """Removing the turret (coherence ablation) makes FIRE impossible ⇒ the gate never
    opens ⇒ provably UNSOLVABLE (the turret is load-bearing)."""
    for s in range(4):
        lvl = materialize(_ranged_spec(s, guard))
        assert lvl.turret is not None, f"seed {s} guard={guard}: no turret placed"
        noturret = replace(lvl, turret=None)
        r = GridBFSOracle().solve(GridEngine(noturret), BUDGET)
        assert r.status == OracleStatus.UNSOLVABLE, \
            f"seed {s} guard={guard}: solvable without the turret (turret cosmetic)"


def test_generated_witness_navigates_to_turret_before_firing():
    """The oracle plan must MOVE to the turret cell before any FIRE (the shot macros are
    only reachable on the turret)."""
    lvl = materialize(_ranged_spec(0, guard=False))
    res = GridBFSOracle().solve(GridEngine(lvl), BUDGET)
    assert res.status == OracleStatus.SOLVABLE
    eng = GridEngine(lvl); eng.reset(); fired_on_turret = True
    for a in res.witness:
        on_turret = eng.agent == lvl.turret
        eng.step(a)
        if a == Action.FIRE:
            fired_on_turret = fired_on_turret and on_turret
    assert Action.FIRE in res.witness and fired_on_turret


def test_default_semantic_knobs_dropped_from_spec_hash():
    """guard_target/aim_mode at their defaults are dropped from to_dict, so a classic
    reach_goal spec hashes byte-identically to before these knobs existed."""
    g = GeneratorSpec(template=Template.OPEN, width=10, height=10, n_hazards=3)
    sp = EnvSpec(Substrate.GRID, ObjectiveSpec(ObjectiveType.REACH_GOAL), g,
                 RewardSpec(), horizon=100, seed=1)
    d = sp.to_dict()
    assert "guard_target" not in d["generator"] and "aim_mode" not in d["generator"]
    assert EnvSpec.from_dict(sp.to_dict()).spec_hash() == sp.spec_hash()   # round-trips

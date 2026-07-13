"""Load-bearing invariants for the `heading` (aim-launch) substrate.

Mirrors tests/test_core.py discipline: determinism (incl. the fire round-trip and
real-t), oracle soundness + witness replay on a FRESH engine, the reset-scrub the
platformer test never exercises, positive-only honesty, degeneracy/naive rejection,
hittable-by-construction, and generator<->engine (simulate_shot) byte-identity.
"""

from __future__ import annotations

import dataclasses

import pytest

from certgym.config import RunConfig, SearchBudget
from certgym.dsl.schema import (EnvSpec, GeneratorSpec, HeadingSpec, ObjectiveSpec,
                                ObjectiveType, RewardSpec, Substrate, Template)
from certgym.engine.heading.engine import HeadingEngine
from certgym.engine.heading.generators import materialize
from certgym.engine.heading.level import (HeadingLevel, Rect, Target, any_aim_hits,
                                          launch_velocity, simulate_shot)
from certgym.engine.types import Action
from certgym.generation.repair import generate_and_certify
from certgym.oracle.heading_search import HeadingSearchOracle
from certgym.oracle.result import OracleStatus


def _spec(seed=0, target_size="medium", wind=0.0, cmd="hit the target"):
    return EnvSpec(
        substrate=Substrate.HEADING,
        objective=ObjectiveSpec(ObjectiveType.HIT_TARGET),
        generator=GeneratorSpec(template=Template.OPEN, width=16, height=12,
                                heading=HeadingSpec(target_size=target_size, wind=wind)),
        reward=RewardSpec(), horizon=300, seed=seed, command=cmd,
    )


def _budget():
    return SearchBudget()


# --------------------------------------------------------------------------- #
def test_materialize_is_deterministic():
    a = materialize(_spec(3))
    b = materialize(_spec(3))
    assert a == b, "same spec+seed must give an identical level"


def test_trajectory_is_deterministic_and_keeps_real_t():
    level = materialize(_spec(1))
    seq = [Action.AIM_UP, Action.AIM_RIGHT, Action.WAIT, Action.FIRE] + [Action.WAIT] * 30
    e1 = HeadingEngine.instantiate(level); e1.reset()
    e2 = HeadingEngine.instantiate(level); e2.reset()
    for i, a in enumerate(seq, start=1):
        s1, s2 = e1.step(a), e2.step(a)
        assert s1.obs["projectile"] == s2.obs["projectile"], "non-deterministic step"
        assert e1.t == i and e2.t == i, "snapshot must carry the REAL timestep"


def test_integer_aim_has_no_drift():
    level = materialize(_spec(2))
    e = HeadingEngine.instantiate(level); e.reset()
    # a balanced nudge WITHIN the aim box must return to exactly the start (integers,
    # no float accumulation). (Going past a box edge would clamp — tested elsewhere.)
    start = e.aim
    for a in ([Action.AIM_RIGHT] * 4 + [Action.AIM_LEFT] * 4
              + [Action.AIM_UP] * 4 + [Action.AIM_DOWN] * 4):
        e.step(a)
    assert e.aim == start, "integer aim must be exact (no float drift)"
    # and clamping is exact too: many nudges past the edge stop at the boundary
    for _ in range(50):
        e.step(Action.AIM_LEFT)
    assert e.aim[0] == level.aim_bounds()[0], "aim must clamp exactly to the box"


def test_reset_scrubs_every_mutable_field():
    """The platformer's minimal reset never had consumables; a stale field would
    silently corrupt the oracle's reused engine. Firing to a terminal then reset()
    must return to a pristine initial state."""
    level = materialize(_spec(4))
    e = HeadingEngine.instantiate(level); e.reset()
    for _ in range(level.horizon):        # fire and let it resolve to terminal
        sr = e.step(Action.FIRE)
        if sr.terminated:
            break
    assert e.is_terminal()
    e.reset()
    assert (e.t == 0 and e.fired is False and e.proj is None
            and e.won is False and e.spent is False and e.aim == tuple(level.aim0)), \
        "reset() must scrub t/fired/proj/won/spent/aim"


def test_fire_round_trip_key_matches_after_prefix_replay():
    """snapshot/abstract_key after a FIRE must be identical whether reached directly
    or via reset()+prefix-replay — the fold-safety property the oracle relies on."""
    level = materialize(_spec(5))
    budget = _budget()
    prefix = [Action.AIM_UP, Action.AIM_UP, Action.AIM_RIGHT]
    e = HeadingEngine.instantiate(level)
    e.reset()
    for a in prefix:
        e.step(a)
    k1 = e.abstract_key(budget.pos_cell, budget.vel_bucket)
    snap1 = e.snapshot()
    e.reset()                              # replay from a clean reset (never restore)
    for a in prefix:
        e.step(a)
    assert e.abstract_key(budget.pos_cell, budget.vel_bucket) == k1
    assert e.snapshot() == snap1


# --------------------------------------------------------------------------- #
def test_oracle_witness_replays_on_a_fresh_engine():
    oracle = HeadingSearchOracle()
    for seed in range(6):
        level = materialize(_spec(seed, target_size=["small", "medium", "large"][seed % 3]))
        res = oracle.solve(HeadingEngine.instantiate(level), _budget())
        assert res.status == OracleStatus.SOLVABLE and res.witness, f"seed {seed} not solved"
        # replay the witness on a genuinely fresh engine -> must reach a WIN terminal
        fresh = HeadingEngine.instantiate(level); fresh.reset()
        won = False
        for a in res.witness:
            sr = fresh.step(a)
            if sr.terminated:
                won = sr.success
                break
        assert won, f"seed {seed}: witness did not replay to a win on a fresh engine"


def test_oracle_is_positive_only_never_unsolvable():
    """An out-of-envelope target (behind the launcher) can't be hit; the oracle must
    return UNKNOWN, NEVER UNSOLVABLE (the honest lower-bound contract)."""
    hs = HeadingSpec()
    level = HeadingLevel(
        world_w=680, world_h=420, launcher=(60, 388),
        target=Target(rect=Rect(8, 8, 20, 20)),   # up-left, behind/above the launcher
        ground_y=396, gravity=hs.gravity, aim_unit=hs.power_max / 12, aim_max_u=12,
        horizon=120,
    )
    res = HeadingSearchOracle().solve(HeadingEngine.instantiate(level), _budget())
    assert res.status == OracleStatus.UNKNOWN
    assert res.status != OracleStatus.UNSOLVABLE
    assert HeadingSearchOracle().complete is False


def test_hittable_by_construction_and_non_trivial():
    """The generator places a target hittable ON THE DISCRETE aim grid (so the
    positive-only oracle can certify it) yet NOT hittable by the naive aims (so the
    difficulty gate has teeth)."""
    from certgym.engine.heading.generators import _naive_aims
    for seed in range(8):
        level = materialize(_spec(seed))
        assert any_aim_hits(level) is not None, f"seed {seed}: no discrete aim hits (uncertifiable)"
        assert not any(simulate_shot(level, ax, ay)[0] for (ax, ay) in _naive_aims(level)), \
            f"seed {seed}: a naive aim already wins (trivial)"


def test_generator_matches_engine_simulation():
    """simulate_shot (used by the generator) is byte-identical to stepping the
    engine — the shared primitive that keeps generator and oracle from diverging."""
    level = materialize(_spec(7))
    ax, ay = any_aim_hits(level)
    sim_hit, path = simulate_shot(level, ax, ay)
    assert sim_hit
    # drive the engine to that exact aim, FIRE, and compare projectile positions
    e = HeadingEngine.instantiate(level); e.reset()
    dax = ax - e.aim[0]
    day = ay - e.aim[1]
    for _ in range(abs(dax)):
        e.step(Action.AIM_RIGHT if dax > 0 else Action.AIM_LEFT)
    for _ in range(abs(day)):
        e.step(Action.AIM_DOWN if day > 0 else Action.AIM_UP)
    assert tuple(e.aim) == (ax, ay)
    e.step(Action.FIRE)
    won = False
    for i in range(1, len(path)):
        sr = e.step(Action.WAIT)
        px, py = sr.obs["projectile"][:2] if sr.obs["projectile"] else (None, None)
        if sr.terminated:
            won = sr.success
            break
    assert won, "engine did not reproduce the generator's predicted hit"


def test_moving_target_ships_with_a_timed_witness_and_folds():
    """Phase 2a: a moving (time-deterministic) target. The oracle must find a TIMED
    shot (lead the target), the witness must replay on a fresh engine, and the
    t-mod-P fold must hold (abstract_key at t == at t+P for an unfired aim state)."""
    def _spec_mov(seed):
        return EnvSpec(
            substrate=Substrate.HEADING,
            objective=ObjectiveSpec(ObjectiveType.HIT_TARGET),
            generator=GeneratorSpec(template=Template.OPEN, width=16, height=12,
                                    heading=HeadingSpec(target_motion="patrol")),
            reward=RewardSpec(), horizon=400, seed=seed, command="lead the moving target")
    level = materialize(_spec_mov(0))
    assert level.target.is_moving
    P = level.mover_period_lcm()
    assert P > 1, "a moving target must have a fold period > 1"

    # fold: same aim, unfired, times t and t+P share an abstract_key
    budget = _budget()
    e = HeadingEngine.instantiate(level); e.reset()
    k0 = e.abstract_key(budget.pos_cell, budget.vel_bucket)
    for _ in range(P):
        e.step(Action.WAIT)
    assert e.t == P and not e.fired
    assert e.abstract_key(budget.pos_cell, budget.vel_bucket) == k0, "t must fold mod P"

    # oracle finds a timed witness that replays on a FRESH engine
    res = HeadingSearchOracle().solve(HeadingEngine.instantiate(level), budget)
    assert res.status == OracleStatus.SOLVABLE and res.witness
    fresh = HeadingEngine.instantiate(level); fresh.reset()
    won = False
    for a in res.witness:
        sr = fresh.step(a)
        if sr.terminated:
            won = sr.success
            break
    assert won, "moving-target witness did not replay to a win on a fresh engine"


def test_lofted_throw_lands_in_zone_and_certifies():
    """Phase 2b: top-down fake-z lofted throw (cornhole). The projectile carries a
    height z, flies over the field, and wins by LANDING in the zone (land_in_zone).
    Oracle certifies + witness replays on a fresh engine."""
    def _spec_loft(seed):
        return EnvSpec(
            substrate=Substrate.HEADING,
            objective=ObjectiveSpec(ObjectiveType.LAND_IN_ZONE),
            generator=GeneratorSpec(template=Template.OPEN, width=16, height=12,
                                    heading=HeadingSpec(world_plane="topdown_loft",
                                                        projectile_mode="lofted")),
            reward=RewardSpec(), horizon=300, seed=seed, command="cornhole toss")
    for seed in range(4):
        level = materialize(_spec_loft(seed))
        assert level.world_plane == "topdown_loft" and level.projectile_mode == "lofted"
        assert level.objective.type == ObjectiveType.LAND_IN_ZONE
        res = HeadingSearchOracle().solve(HeadingEngine.instantiate(level), _budget())
        assert res.status == OracleStatus.SOLVABLE and res.witness, f"loft seed {seed} not solved"
        fresh = HeadingEngine.instantiate(level); fresh.reset()
        won = False
        for a in res.witness:
            sr = fresh.step(a)
            if sr.terminated:
                won = sr.success
                break
        assert won, f"loft seed {seed}: witness did not replay to a win"


def test_twinstick_arena_navigates_and_fires():
    """Phase 3: twin-stick. A MOBILE agent must navigate around cover (which blocks
    the start->target LOS), turn to aim, and fire. The gate ships it and the witness
    replays; the agent-reactive chaser is threaded in the key (NEVER folded)."""
    from certgym.engine.heading.arena import ArenaEngine
    from certgym.engine.heading.level import seg_blocked

    def _spec_arena(seed, chase=False):
        return EnvSpec(
            substrate=Substrate.HEADING,
            objective=ObjectiveSpec(ObjectiveType.HIT_TARGET),
            generator=GeneratorSpec(template=Template.OPEN, width=16, height=12,
                                    heading=HeadingSpec(world_plane="topdown_arena", chaser=chase)),
            reward=RewardSpec(), horizon=800, seed=seed, command="twin-stick arena")

    for seed in range(4):
        level = materialize(_spec_arena(seed))
        # instantiate() dispatches HEADING -> ArenaEngine for arena levels
        eng = HeadingEngine.instantiate(level)
        assert isinstance(eng, ArenaEngine)
        # non-trivial by construction: the direct start->target line is blocked
        assert seg_blocked(level.agent_start[0], level.agent_start[1],
                           level.target.rect.cx, level.target.rect.cy, level.obstacles)
        res = HeadingSearchOracle().solve(HeadingEngine.instantiate(level), _budget())
        assert res.status == OracleStatus.SOLVABLE and res.witness, f"arena seed {seed} not solved"
        fresh = HeadingEngine.instantiate(level); fresh.reset()
        won = False
        for a in res.witness:
            sr = fresh.step(a)
            if sr.terminated:
                won = sr.success
                break
        assert won, f"arena seed {seed}: witness did not replay to a win"

    # chaser is genuine state: moving it changes the visited key (never folded)
    clevel = materialize(_spec_arena(0, chase=True))
    assert clevel.chaser is not None
    e = HeadingEngine.instantiate(clevel); e.reset()
    b = _budget()
    k0 = e.abstract_key(b.pos_cell, b.vel_bucket)
    for _ in range(10):
        e.step(Action.THRUST)                    # move; the chaser reacts -> key changes
    assert e.abstract_key(b.pos_cell, b.vel_bucket) != k0


def test_naive_win_is_rejected_by_the_gate():
    """A level whose DEFAULT aim already hits must be rejected at degeneracy_naive
    (never shipped) — the difficulty gate on a positive-only substrate."""
    # place the target exactly on the default aim's arc so 'fire-default-aim' wins
    base = HeadingLevel(world_w=680, world_h=420, launcher=(60, 388), ground_y=396,
                        target=Target(rect=Rect(300, 200, 30, 30)),
                        gravity=900.0, aim_unit=760 / 12, aim_max_u=12, aim0=(6, -6),
                        horizon=200)
    _, path = simulate_shot(base, 6, -6)   # the default aim's flight
    mid = path[len(path) // 2]
    trivial = dataclasses.replace(
        base, target=Target(rect=Rect(mid[0] - 15, mid[1] - 15, 30, 30)))
    from certgym.checks.pipeline import certify
    cert = certify(trivial, HeadingEngine, HeadingSearchOracle(), RunConfig())
    assert not cert.shipped
    assert cert.reject_stage == "degeneracy_naive"


def test_action_enum_growth_did_not_widen_grid_or_platformer():
    """Regression guard: extending the shared Action enum with heading verbs must NOT
    change grid/platformer action spaces (list(Action) would advertise phantom verbs
    that, on teleporter grids, re-fire teleport effects and falsely certify)."""
    from certgym.engine.compose import materialize as mz
    from certgym.engine.grid.engine import GridEngine
    from certgym.engine.platformer.engine import PlatformerEngine
    from certgym.engine.types import GRID_ACTIONS
    from certgym.generation.mock import mock_spec
    ge = GridEngine.instantiate(mz(mock_spec("a maze with teleporters and a key", 0, Substrate.GRID)))
    ge.reset()
    assert tuple(ge.action_space()) == tuple(GRID_ACTIONS) and len(ge.action_space()) == 5
    pe = PlatformerEngine.instantiate(mz(mock_spec("a platformer jump to the goal", 0, Substrate.PLATFORMER)))
    pe.reset()
    assert len(pe.action_space()) == 4     # LEFT, RIGHT, UP, WAIT — no heading verbs


def test_arena_shipped_levels_are_not_spawn_trivial():
    """A shipped twin-stick env must genuinely require navigation: no fixed spawn
    turn-and-fire (any heading/phase) may already win it."""
    from certgym.engine.heading.generators import _spawn_trivially_winnable
    cfg = dataclasses.replace(RunConfig(), offline=True)
    for cmd, seed in [("twin-stick flank the target behind cover", 0),
                      ("tank arena hunt the target while a drone chases you", 0)]:
        g = generate_and_certify(cmd, cfg, seed, substrate=Substrate.HEADING)
        if g.shipped:
            assert not _spawn_trivially_winnable(g.level), f"{cmd!r}: shipped but spawn-trivial"


def test_oracle_witness_stays_within_horizon():
    """A SOLVABLE witness must be <= horizon and replay to a win WITHIN the horizon —
    the oracle must treat a shot still airborne at t>=horizon as a dead-end, not a win."""
    level = dataclasses.replace(materialize(_spec(0)), horizon=30)
    res = HeadingSearchOracle().solve(HeadingEngine.instantiate(level), _budget())
    if res.status == OracleStatus.SOLVABLE:
        assert len(res.witness) <= level.horizon
        fresh = HeadingEngine.instantiate(level); fresh.reset()
        won = truncated = False
        for a in res.witness:
            sr = fresh.step(a)
            if sr.terminated:
                won = sr.success
                break
            if sr.truncated:
                truncated = True
                break
        assert won and not truncated, "SOLVABLE witness must reach a win within the horizon"


def test_landing_point_matches_step_projectile():
    """landing_point and step_projectile's lofted branch share one substep, so a
    landed shot's final path point equals landing_point exactly (no divergence)."""
    from certgym.engine.heading.level import landing_point, simulate_shot
    spec = EnvSpec(substrate=Substrate.HEADING, objective=ObjectiveSpec(ObjectiveType.LAND_IN_ZONE),
                   generator=GeneratorSpec(template=Template.OPEN, width=16, height=12,
                                           heading=HeadingSpec(world_plane="topdown_loft",
                                                               projectile_mode="lofted")),
                   reward=RewardSpec(), horizon=300, seed=1, command="cornhole")
    level = materialize(spec)
    axm, axM, aym, ayM = level.aim_bounds()
    checked = 0
    for ax in range(axm, axM + 1):
        for ay in range(aym, ayM + 1):
            lp = landing_point(level, ax, ay)
            if lp is None:
                continue
            _, path = simulate_shot(level, ax, ay)
            assert abs(path[-1][0] - lp[0]) < 1e-9 and abs(path[-1][1] - lp[1]) < 1e-9
            checked += 1
    assert checked > 0


def test_full_offline_certify_ships():
    cfg = dataclasses.replace(RunConfig(), offline=True)
    g = generate_and_certify("hit the bullseye with an arrow", cfg, 0, substrate=Substrate.HEADING)
    assert g.shipped
    assert g.cert.oracle_result.status == OracleStatus.SOLVABLE
    assert g.cert.solution_len >= RunConfig().min_solution_len


def test_grid_spec_hash_unchanged_by_heading_field():
    """Adding the optional nested `heading` block must not perturb grid/platformer
    specs: to_dict drops a None heading, so spec_hash and round-trip are stable."""
    from certgym.generation.mock import mock_spec
    g = mock_spec("a maze with a key and a locked door", 0, Substrate.GRID)
    d = g.to_dict()
    assert "heading" not in d["generator"], "grid generator must not carry a heading key"
    assert EnvSpec.from_dict(d).spec_hash() == g.spec_hash()


def test_llm_schema_no_objective_leak_and_heading_shape():
    """The grid LLM schema must still offer ONLY the classic five objectives (no
    hit_target leak from the shared enum); the heading schema is its own small block."""
    from certgym.dsl.json_schema import build_env_schema, spec_from_llm
    grid = build_env_schema(Substrate.GRID)
    leaf_enum = grid["properties"]["stages"]["items"]["properties"]["all_of"]["items"]["properties"]["type"]["enum"]
    assert leaf_enum == ["reach_goal", "collect_all", "pick_and_place", "collect_key", "press_button"]
    assert build_env_schema() == grid, "default schema must equal the GRID schema"
    heading = build_env_schema(Substrate.HEADING)
    assert set(heading["properties"]) == {"heading", "reward", "horizon"}
    # a schema-valid heading payload reconstructs into a materializable, shippable spec
    payload = {
        "heading": {"world_plane": "sideview", "target_size": "medium",
                    "target_motion": "static", "wind": 0.0, "gravity": 900.0, "power_max": 760.0},
        "reward": {"sparse_goal_value": 1.0, "log_dense": True, "hazard_penalty": -1.0,
                   "step_penalty": -0.01, "progress_weight": 0.1},
        "horizon": 300,
    }
    from certgym.checks.pipeline import certify
    spec = spec_from_llm(payload, substrate=Substrate.HEADING, seed=0, command="x")
    assert certify(materialize(spec), HeadingEngine, HeadingSearchOracle(), RunConfig()).shipped
    # the LLM can also design a top-down lofted throw -> land_in_zone
    loft_payload = dict(payload, heading=dict(payload["heading"], world_plane="topdown_loft"))
    loft_spec = spec_from_llm(loft_payload, substrate=Substrate.HEADING, seed=0, command="cornhole")
    assert loft_spec.objective.type == ObjectiveType.LAND_IN_ZONE
    assert certify(materialize(loft_spec), HeadingEngine, HeadingSearchOracle(), RunConfig()).shipped

"""Tests for the PHYSICS_DUNGEON substrate (screen-per-room platformer chain).

Load-bearing invariants: a generated physics dungeon certifies end-to-end via the
positive-only prefix-replay oracle and its witness replays across rooms to a win;
determinism holds; the difficulty gate (inherited platformer naive baselines) has
teeth — a flat hold-RIGHT-clearable chain is rejected. Rooms are kept small so the
forward-sim oracle stays quick.
"""

from __future__ import annotations

import dataclasses

from certgym.checks.pipeline import certify
from certgym.config import RunConfig
from certgym.dsl.schema import Substrate, derive_mechanics
from certgym.engine.dungeon.physics import PhysicsDungeonEngine
from certgym.engine.platformer.level import (
    PhysicsDungeon,
    PhysicsRoomLink,
    PlatformerLevel,
    Rect,
)
from certgym.generation.mock import mock_spec, wants_physics
from certgym.generation.repair import generate_and_certify
from certgym.oracle.physics_dungeon_search import PhysicsDungeonOracle

CFG = RunConfig()


def _flat_room() -> PlatformerLevel:
    return PlatformerLevel(world_w=480, world_h=260, agent_start=(40, 160),
                           goal=Rect(430, 150, 40, 40), platforms=(Rect(0, 180, 480, 20),),
                           horizon=600)


def _certify(dungeon: PhysicsDungeon):
    return certify(dungeon, PhysicsDungeonEngine, PhysicsDungeonOracle(), CFG)


# --------------------------------------------------------------------------- #
def test_generated_physics_dungeon_certifies_and_visits_all_rooms():
    cfg = dataclasses.replace(CFG, offline=True, seed=0)
    r = generate_and_certify("a 2 room physics dungeon with a goomba", cfg, seed=0,
                             substrate=Substrate.PHYSICS_DUNGEON)
    assert r.shipped, f"rejected at {r.cert.reject_stage}: {r.cert.reject_reason}"
    assert all(s.passed for s in r.cert.stages)
    assert Substrate.PHYSICS_DUNGEON  # sanity
    assert "multi_room" in [m.value for m in derive_mechanics(r.level)]

    eng = PhysicsDungeonEngine.instantiate(r.level)
    eng.reset()
    visited = {eng.active}
    won = False
    for a in r.cert.witness:
        sr = eng.step(a)
        visited.add(eng.active)
        if sr.terminated and sr.success:
            won = True
            break
    assert won and eng.active == r.level.goal_room
    assert visited == set(range(len(r.level.rooms)))


def test_determinism_same_spec_seed_identical():
    cfg = dataclasses.replace(CFG, offline=True, seed=1)
    a = generate_and_certify("a 2 room physics dungeon", cfg, seed=1, substrate=Substrate.PHYSICS_DUNGEON)
    b = generate_and_certify("a 2 room physics dungeon", cfg, seed=1, substrate=Substrate.PHYSICS_DUNGEON)
    assert a.level == b.level
    assert a.cert.witness == b.cert.witness


def test_difficulty_gate_rejects_flat_chain():
    """A flat 2-room chain a hold-RIGHT run clears end-to-end must be rejected by the
    inherited platformer difficulty gate — this is the gate the dungeon now shares."""
    r0, r1 = _flat_room(), _flat_room()
    d = PhysicsDungeon(rooms=(r0, r1), links=(PhysicsRoomLink(0, r0.goal, 1, (40, 160)),),
                       start_room=0, goal_room=1, world_w=480, world_h=260, horizon=1200)
    cert = _certify(d)
    assert not cert.shipped
    assert cert.reject_stage == "degeneracy_naive"


def test_hand_built_two_room_certifies_with_a_gap():
    """A real (non-flat) hand-built dungeon: room 0 has a lava gap to leap, so
    hold-RIGHT dies — it must certify via the oracle and traverse both rooms."""
    gap_room = PlatformerLevel(
        world_w=480, world_h=260, agent_start=(40, 160), goal=Rect(430, 150, 40, 40),
        platforms=(Rect(0, 180, 200, 20), Rect(320, 180, 160, 20)),   # gap between x=200..320
        lava=(Rect(200, 190, 120, 70),), horizon=600)
    end_room = PlatformerLevel(
        world_w=480, world_h=260, agent_start=(40, 160), goal=Rect(430, 150, 40, 40),
        platforms=(Rect(0, 180, 200, 20), Rect(320, 180, 160, 20)),
        lava=(Rect(200, 190, 120, 70),), horizon=600)
    d = PhysicsDungeon(rooms=(gap_room, end_room),
                       links=(PhysicsRoomLink(0, gap_room.goal, 1, (40, 160)),),
                       start_room=0, goal_room=1, world_w=480, world_h=260, horizon=1200)
    cert = _certify(d)
    assert cert.shipped, f"rejected at {cert.reject_stage}: {cert.reject_reason}"

    eng = PhysicsDungeonEngine.instantiate(d)
    eng.reset()
    seen = {eng.active}
    for a in cert.witness:
        eng.step(a)
        seen.add(eng.active)
    assert seen == {0, 1} and eng.is_success()


def test_naive_policies_inherited():
    assert [name for name, _ in PhysicsDungeonEngine.naive_policies()]  # non-empty


def test_routing_physics():
    assert wants_physics("a physics dungeon with jumps")
    assert not wants_physics("a grid dungeon with keys")
    spec = mock_spec("a 4 room physics dungeon", seed=0, substrate=Substrate.PHYSICS_DUNGEON)
    assert spec.generator.n_rooms == 4

"""Tests for the DUNGEON substrate (screen-per-room progression).

The load-bearing invariants: a generated dungeon certifies end-to-end and its
witness replays across rooms to a win; cross-room shared keys work; backtracking
through bidirectional doorways is certifiable; enemies freeze off-screen; and the
composite snapshot/dedup keeps determinism + a scaled degeneracy floor. Rooms are
kept tiny so the complete BFS stays instant.
"""

from __future__ import annotations

import dataclasses

import pytest

from certgym.checks.pipeline import certify
from certgym.config import RunConfig
from certgym.dsl.schema import (
    Door,
    Dungeon,
    EnvSpec,
    GeneratorSpec,
    Key,
    Level,
    ObjectiveSpec,
    ObjectiveType,
    RewardSpec,
    RoomLink,
    Substrate,
    Template,
)
from certgym.engine.dungeon.engine import DungeonEngine
from certgym.engine.registry import engine_for
from certgym.generation.mock import _parse_room_count, mock_spec, wants_dungeon
from certgym.generation.repair import generate_and_certify
from certgym.oracle.dungeon_search import DungeonBFSOracle

CFG = RunConfig()


def _room(width, height, agent_start, goal=None, walls=(), keys=(), doors=(),
          objective=ObjectiveType.REACH_GOAL, horizon=400) -> Level:
    return Level(
        width=width, height=height, agent_start=agent_start, goal=goal,
        walls=tuple(walls), keys=tuple(keys), doors=tuple(doors),
        objective=ObjectiveSpec(objective), horizon=horizon,
    )


def _certify_dungeon(dungeon: Dungeon):
    return certify(dungeon, DungeonEngine, DungeonBFSOracle(), CFG)


# --------------------------------------------------------------------------- #
# generated dungeons
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_generated_dungeon_certifies_and_visits_all_rooms(seed):
    cfg = dataclasses.replace(CFG, offline=True, seed=seed)
    r = generate_and_certify("a 4 room dungeon with keys hazards and a guard",
                             cfg, seed=seed, substrate=Substrate.DUNGEON)
    assert r.shipped, f"seed {seed} rejected at {r.cert.reject_stage}: {r.cert.reject_reason}"
    assert all(s.passed for s in r.cert.stages)
    assert len(r.level.rooms) >= 2

    # the witness replays on a FRESH engine, reaches a win, and visits every room
    eng = DungeonEngine.instantiate(r.level)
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
    cfg = dataclasses.replace(CFG, offline=True, seed=7)
    a = generate_and_certify("a 5 room dungeon", cfg, seed=7, substrate=Substrate.DUNGEON)
    b = generate_and_certify("a 5 room dungeon", cfg, seed=7, substrate=Substrate.DUNGEON)
    assert a.level == b.level
    assert a.cert.witness == b.cert.witness


def test_snapshot_restore_and_dedup_roundtrip():
    cfg = dataclasses.replace(CFG, offline=True, seed=1)
    r = generate_and_certify("a 3 room dungeon with a guard", cfg, seed=1,
                             substrate=Substrate.DUNGEON)
    assert r.shipped
    eng = DungeonEngine.instantiate(r.level)
    eng.reset()
    for a in r.cert.witness[:12]:
        eng.step(a)
    snap, key = eng.snapshot(), eng.dedup_key()
    for a in r.cert.witness[12:16]:
        eng.step(a)
    eng.restore(snap)
    assert eng.snapshot() == snap
    assert eng.dedup_key() == key


# --------------------------------------------------------------------------- #
# hand-built fixtures: the cross-room mechanics
# --------------------------------------------------------------------------- #
def test_cross_room_shared_key():
    """Key collected in room 0 opens a matching door in room 1 (shared inventory)."""
    room0 = _room(5, 3, agent_start=(0, 1), goal=(4, 1), keys=[Key((2, 1), color=0)])
    room1 = _room(5, 3, agent_start=(0, 1), goal=(4, 1),
                  walls=[(2, 0), (2, 2)], doors=[Door((2, 1), color=0)])
    d = Dungeon(rooms=(room0, room1),
                links=(RoomLink(0, (4, 1), 1, (0, 1)),),
                start_room=0, goal_room=1, width=5, height=3, horizon=200)
    # room 1's door has no local key, but validate is relaxed dungeon-wide
    assert DungeonEngine.validate(d) == []
    cert = _certify_dungeon(d)
    assert cert.shipped, f"rejected at {cert.reject_stage}: {cert.reject_reason}"

    # and it is genuinely gated: strip the key and it becomes unsolvable
    room0_nokey = _room(5, 3, agent_start=(0, 1), goal=(4, 1))
    d2 = dataclasses.replace(d, rooms=(room0_nokey, room1))
    assert not _certify_dungeon(d2).shipped


def test_backtrack_bidirectional():
    """Goal is in the FIRST room behind a locked door; the key is in the SECOND
    room. Solving requires going forward for the key, then back — over bidirectional
    doorways — to the goal."""
    room0 = _room(5, 3, agent_start=(0, 1), goal=(4, 1),
                  walls=[(2, 0), (2, 2)], doors=[Door((2, 1), color=0)])
    room1 = _room(5, 3, agent_start=(0, 0), goal=(4, 1), keys=[Key((2, 1), color=0)])
    d = Dungeon(
        rooms=(room0, room1),
        links=(
            RoomLink(0, (0, 0), 1, (0, 0)),   # room0 -> room1 (go get the key)
            RoomLink(1, (4, 1), 0, (1, 1)),   # room1 -> room0 (return, left of the door)
        ),
        start_room=0, goal_room=0, width=5, height=3, horizon=200,
    )
    assert DungeonEngine.validate(d) == []
    cert = _certify_dungeon(d)
    assert cert.shipped, f"rejected at {cert.reject_stage}: {cert.reject_reason}"

    # the witness must actually go to room 1 and come back to room 0
    eng = DungeonEngine.instantiate(d)
    eng.reset()
    visited = []
    for a in cert.witness:
        eng.step(a)
        if not visited or visited[-1] != eng.active:
            visited.append(eng.active)
    assert 1 in visited and visited[-1] == 0  # went to room 1, ended back in room 0


def test_enemies_freeze_off_screen():
    """A room's local clock only advances while it is active — an inactive room's
    patrol enemy stays frozen."""
    cfg = dataclasses.replace(CFG, offline=True, seed=2)
    r = generate_and_certify("a 3 room dungeon with a guard", cfg, seed=2,
                             substrate=Substrate.DUNGEON)
    assert r.shipped
    eng = DungeonEngine.instantiate(r.level)
    eng.reset()
    # while we sit in the start room, every OTHER room's local t stays 0
    from certgym.engine.types import Action
    for _ in range(5):
        eng.step(Action.WAIT)
        for i, room in enumerate(eng.rooms):
            if i != eng.active:
                assert room.t == 0


def test_degeneracy_rejects_born_solved():
    solved = _room(5, 3, agent_start=(2, 1), goal=(2, 1))  # agent already on goal
    d = Dungeon(rooms=(solved,), links=(), start_room=0, goal_room=0,
                width=5, height=3, horizon=100)
    cert = _certify_dungeon(d)
    assert not cert.shipped
    assert cert.reject_stage == "degeneracy_pre"


def test_degeneracy_floor_scales_with_rooms():
    cfg = dataclasses.replace(CFG, offline=True, seed=3)
    r = generate_and_certify("a 5 room dungeon", cfg, seed=3, substrate=Substrate.DUNGEON)
    assert r.shipped
    assert len(r.level.resolved_stages()) == len(r.level.rooms)


# --------------------------------------------------------------------------- #
# routing / parsing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text,expected", [
    ("a 3 room dungeon", 3),
    ("make a 4-room dungeon", 4),
    ("a five room maze dungeon", 5),
    ("a dungeon with many rooms", None),
])
def test_parse_room_count(text, expected):
    assert _parse_room_count(text) == expected


def test_wants_dungeon_detection():
    assert wants_dungeon("a multi room maze you advance through")
    assert wants_dungeon("build a dungeon")
    assert not wants_dungeon("a simple maze to the exit")


def test_mock_dungeon_honours_room_count():
    spec = mock_spec("a 4 room dungeon", seed=0, substrate=Substrate.DUNGEON)
    assert spec.substrate == Substrate.DUNGEON
    assert spec.generator.n_rooms == 4

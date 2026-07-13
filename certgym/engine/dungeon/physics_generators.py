"""Procedural composer: EnvSpec -> PhysicsDungeon (a forward-linear platformer chain).

Each room is built by the EXISTING platformer ``materialize`` with a per-room
challenge archetype (chosen via the room's command keyword — gaps / enemy / key /
spring) and a difficulty that ramps along the chain. A room's right-edge ``goal``
becomes its EXIT doorway (the dungeon transitions on contact); only the final
room's goal is the real win. Rooms share uniform world dimensions.

Determinism: per-room seeds are a pure function of the dungeon seed + index.
"""

from __future__ import annotations

import random
from dataclasses import replace
from typing import List

from ...dsl.schema import (
    EnvSpec,
    GeneratorSpec,
    ObjectiveSpec,
    ObjectiveType,
    RewardSpec,
    Substrate,
    Template,
)
from ..platformer.generators import materialize as plat_materialize
from ..platformer.level import PhysicsDungeon, PhysicsRoomLink, PlatformerLevel

# archetype -> the command keyword the platformer generator keys off of. Springs are
# deliberately excluded: precise-bounce rooms are frequently near-unsolvable for the
# forward-sim oracle, so they burn the search budget. gaps / enemy / key certify fast.
_ARCH_CMD = {
    "gaps": "leap the gaps to the exit",
    "enemy": "a goomba enemy patrols the path",
    "key": "a key opens the locked gate",
}
_ARCH = ("gaps", "enemy", "key")


def _room_seed(seed: int, i: int) -> int:
    return (seed * 2654435761 ^ ((i + 1) * 40503)) & 0x7FFFFFFF


def _room_spec(arch: str, tier: int, w: int, h: int, seed: int) -> EnvSpec:
    n_haz = 1 + tier if arch == "gaps" else (1 if arch == "gaps" else 0)
    gen = GeneratorSpec(
        template=Template.OPEN, width=w, height=h,
        wall_density=min(0.35, 0.15 + 0.07 * tier),  # more gaps deeper in
        n_hazards=n_haz,
    )
    return EnvSpec(
        substrate=Substrate.PLATFORMER,
        objective=ObjectiveSpec(ObjectiveType.REACH_GOAL),
        generator=gen,
        reward=RewardSpec(),
        horizon=800,
        seed=seed,
        command=_ARCH_CMD.get(arch, "run to the exit"),
    )


def materialize(spec: EnvSpec) -> PhysicsDungeon:
    g = spec.generator
    n = max(2, min(5, g.n_rooms if g.n_rooms else 3))
    # small rooms keep the forward-sim oracle fast (shorter prefixes to replay)
    w, h = 9, 8
    rng = random.Random(spec.seed)

    order = list(_ARCH)
    rng.shuffle(order)
    # The GOAL room is always a naive-defeating archetype (a spring lifts the goal
    # above jump height, or a key gates it behind a too-tall door) — so a brain-dead
    # hold-RIGHT / RIGHT+jump run always fails at the finish and the difficulty gate
    # (degeneracy_naive) passes. Earlier rooms vary for texture.
    archetypes: List[str] = [order[i % len(order)] for i in range(n - 1)]
    archetypes.append("key")  # reliably-solvable naive-defeating gate on the finish

    rooms: List[PlatformerLevel] = []
    for i in range(n):
        tier = min(3, i)
        rooms.append(plat_materialize(_room_spec(archetypes[i], tier, w, h, _room_seed(spec.seed, i))))

    world_w, world_h = rooms[0].world_w, rooms[0].world_h
    horizon = sum(r.horizon for r in rooms) + 100

    links: List[PhysicsRoomLink] = []
    engine_rooms: List[PlatformerLevel] = []
    for i, room in enumerate(rooms):
        engine_rooms.append(replace(room, horizon=horizon))  # no premature per-room truncation
        if i < n - 1:
            links.append(PhysicsRoomLink(
                from_room=i, from_region=room.goal,       # right-edge goal = the exit doorway
                to_room=i + 1, to_entry=rooms[i + 1].agent_start))

    return PhysicsDungeon(
        rooms=tuple(engine_rooms), links=tuple(links),
        start_room=0, goal_room=n - 1,
        world_w=world_w, world_h=world_h, horizon=horizon, seed=spec.seed,
    )

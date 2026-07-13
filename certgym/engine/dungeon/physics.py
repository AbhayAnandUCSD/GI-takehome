"""PhysicsDungeonEngine — the PLATFORMER instantiation of the room-chain.

Composes one ``PlatformerEngine`` per room on the substrate-agnostic
``ProgressionEngine``. Platformer specifics:

* a doorway fires when the agent's RECT intersects a trigger region (continuous),
  and the agent is placed at the target's entry with velocity ZEROED (a clean,
  replay-safe hand-off — you don't fly blind into the next screen);
* the shared inventory is a union of key IDs; entering a room opens any of its doors
  whose key is already held (removes the solid body);
* the visited-set key discretises the ACTIVE room's continuous state
  (``abstract_key``) plus every room's logical state — so the positive-only
  prefix-replay oracle (never ``restore``, per the platformer determinism rule)
  can dedup and certify the whole dungeon.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from ..platformer.engine import PlatformerEngine
from ..platformer.level import FPos, PhysicsDungeon
from ..progression import ProgressionEngine
from ..types import Observation, StateKey


class PlatformerRoomEngine(PlatformerEngine):
    """A platformer room inside a dungeon. Only change: an INTERMEDIATE room never
    self-wins (reaching its goal is a doorway), so the agent transitions out instead
    of the episode ending. The goal room terminates on its real win."""

    def __init__(self, level, dungeon: "PhysicsDungeonEngine", is_goal_room: bool):
        self._is_goal_room = is_goal_room
        super().__init__(level)  # PlatformerEngine.__init__ builds space + reset()

    def is_terminal(self) -> bool:
        return self.dead or (self._is_goal_room and self.won)


class PhysicsDungeonEngine(ProgressionEngine):
    # ------------------------------------------------------------------ #
    @classmethod
    def validate(cls, dungeon: PhysicsDungeon) -> List[str]:
        reasons: List[str] = []
        n = len(dungeon.rooms)
        if n == 0:
            return ["physics dungeon has no rooms"]
        if not (0 <= dungeon.start_room < n):
            reasons.append(f"start_room {dungeon.start_room} out of range")
        if not (0 <= dungeon.goal_room < n):
            reasons.append(f"goal_room {dungeon.goal_room} out of range")
        for i, room in enumerate(dungeon.rooms):
            for r in PlatformerEngine.validate(room):
                reasons.append(f"room {i}: {r}")
        for lk in dungeon.links:
            if not (0 <= lk.from_room < n and 0 <= lk.to_room < n):
                reasons.append(f"link references missing room: {lk}")
        return reasons

    @classmethod
    def instantiate(cls, dungeon: PhysicsDungeon) -> "PhysicsDungeonEngine":
        return cls(dungeon)

    @classmethod
    def naive_policies(cls):
        """Inherit the platformer's brain-dead baselines (hold-RIGHT, RIGHT+jump
        rhythms) so the difficulty gate has TEETH on physics dungeons: a chain a
        hold-RIGHT run clears end-to-end (flat rooms, no real obstacles) is rejected
        as trivial. The composite obs carries 't', which the rhythm policies read."""
        return PlatformerEngine.naive_policies()

    def __init__(self, dungeon: PhysicsDungeon):
        self.level = dungeon
        self.rooms: List[PlatformerRoomEngine] = [
            PlatformerRoomEngine(room, self, is_goal_room=(i == dungeon.goal_room))
            for i, room in enumerate(dungeon.rooms)
        ]
        self._start_room = dungeon.start_room
        self._goal_room = dungeon.goal_room
        # active-room -> list of (from_region, to_room, to_entry)
        self._exits: List[List[Tuple[Any, int, FPos]]] = [[] for _ in dungeon.rooms]
        for lk in dungeon.links:
            self._exits[lk.from_room].append((lk.from_region, lk.to_room, lk.to_entry))
        self.reset()

    # ------------------------------------------------------------------ #
    # progression hooks
    # ------------------------------------------------------------------ #
    def _transition(self, room: PlatformerRoomEngine) -> Optional[Tuple[int, FPos]]:
        rect = room._agent_rect()
        for region, to_room, to_entry in self._exits[self.active]:
            if rect.intersects(region):
                return (to_room, to_entry)
        return None

    def _apply_entry(self, room: PlatformerRoomEngine, to_entry: FPos) -> None:
        room.body.position = to_entry
        room.body.velocity = (0.0, 0.0)
        # open any of this room's doors whose key is already held dungeon-wide
        held = self.all_held_keys()
        for di, dr in enumerate(room.level.doors):
            if di not in room.doors_open and dr.key_id in held:
                room.doors_open = room.doors_open | {di}
                if di in room._door_bodies:
                    room.space.remove(*room._door_bodies[di])
                    del room._door_bodies[di]

    # ------------------------------------------------------------------ #
    def all_held_keys(self) -> frozenset:
        ks = set()
        for r in getattr(self, "rooms", ()):
            ks |= set(r.keys_held)
        return frozenset(ks)

    def abstract_key(self, pos_cell: float, vel_bucket: float) -> StateKey:
        """Composite visited-set key: the active room's discretised continuous state
        + every room's logical (collected/stomped/keys/doors) state + which room is
        active. Inactive rooms freeze, so this stays finite along a run."""
        active_key = self.rooms[self.active].abstract_key(pos_cell, vel_bucket)
        logical = tuple((r.collected, r.stomped, r.keys_held, r.doors_open) for r in self.rooms)
        return (self.active, active_key, logical)

    # ------------------------------------------------------------------ #
    def state(self) -> Observation:
        s = self._base_state()
        s["substrate"] = "physics_dungeon"
        return s

    def ascii(self) -> str:
        return f"[room {self.active + 1}/{len(self.rooms)}] (physics)"

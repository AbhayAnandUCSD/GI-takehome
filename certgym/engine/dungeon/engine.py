"""DungeonEngine — the GRID instantiation of the screen-per-room progression.

Composes one ``GridEngine`` per room (so every grid mechanic is reused) on top of
the substrate-agnostic ``ProgressionEngine``. Grid specifics live here:

* transitions fire when the agent steps onto a discrete doorway TILE;
* the shared inventory is a union of key COLOURS across rooms (a key found in one
  room opens a matching door in another);
* the visited-set key is the discrete ``dedup_key`` (folds each room's ``t mod P``),
  which makes the reused complete restore-BFS oracle certify the whole dungeon.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from ...dsl.schema import Dungeon, Pos
from ..grid.engine import GridEngine
from ..progression import ProgressionEngine
from ..types import Observation, StateKey

# grid validate_level flags a door whose key isn't in the SAME room. In a dungeon
# the key may live in another room (shared inventory / backtracking), so we relax
# that one check dungeon-wide — the oracle still proves the ordering is solvable.
_DOOR_KEY_RE = re.compile(r"needs key color (\d+)")


class RoomEngine(GridEngine):
    """A grid room inside a dungeon. Two changes from ``GridEngine``:

    * held keys are the dungeon-wide union, not just this room's collected keys;
    * an INTERMEDIATE room is never terminal — reaching its ``goal`` is a doorway,
      not a win — so the agent transitions out (and can re-enter on a backtrack)
      instead of the room locking up. Only the goal room terminates on its win.
    """

    def __init__(self, level, dungeon: "DungeonEngine", is_goal_room: bool):
        self._dungeon = dungeon
        self._is_goal_room = is_goal_room
        super().__init__(level)  # GridEngine.__init__ calls reset()

    def _held_colors(self) -> frozenset:
        return self._dungeon.all_held_colors()

    def is_terminal(self) -> bool:
        return self.dead or (self._is_goal_room and self.won)


class DungeonEngine(ProgressionEngine):
    # ------------------------------------------------------------------ #
    @classmethod
    def validate(cls, dungeon: Dungeon) -> List[str]:
        reasons: List[str] = []
        n = len(dungeon.rooms)
        if n == 0:
            return ["dungeon has no rooms"]
        if not (0 <= dungeon.start_room < n):
            reasons.append(f"start_room {dungeon.start_room} out of range")
        if not (0 <= dungeon.goal_room < n):
            reasons.append(f"goal_room {dungeon.goal_room} out of range")
        if dungeon.rooms[dungeon.goal_room].goal is None:
            reasons.append("goal room has no goal tile")
        dungeon_key_colors = {k.color for room in dungeon.rooms for k in room.keys}
        for i, room in enumerate(dungeon.rooms):
            for r in GridEngine.validate(room):
                m = _DOOR_KEY_RE.search(r)
                if m and int(m.group(1)) in dungeon_key_colors:
                    continue  # key for this door lives in another room — still solvable
                reasons.append(f"room {i}: {r}")
        for lk in dungeon.links:
            if not (0 <= lk.from_room < n and 0 <= lk.to_room < n):
                reasons.append(f"link references missing room: {lk}")
                continue
            src, dst = dungeon.rooms[lk.from_room], dungeon.rooms[lk.to_room]
            if not src.in_bounds(lk.from_tile) or lk.from_tile in src.wall_set:
                reasons.append(f"link from_tile not passable: {lk}")
            if not dst.in_bounds(lk.to_tile) or lk.to_tile in dst.wall_set:
                reasons.append(f"link to_tile not passable: {lk}")
        return reasons

    @classmethod
    def instantiate(cls, dungeon: Dungeon) -> "DungeonEngine":
        return cls(dungeon)

    def __init__(self, dungeon: Dungeon):
        self.level = dungeon
        self.rooms: List[RoomEngine] = [
            RoomEngine(room, self, is_goal_room=(i == dungeon.goal_room))
            for i, room in enumerate(dungeon.rooms)
        ]
        self._start_room = dungeon.start_room
        self._goal_room = dungeon.goal_room
        # active-room -> {from_tile: (to_room, to_tile)}
        self._exits: List[Dict[Pos, Tuple[int, Pos]]] = [dict() for _ in dungeon.rooms]
        for lk in dungeon.links:
            self._exits[lk.from_room][lk.from_tile] = (lk.to_room, lk.to_tile)
        self.reset()

    # ------------------------------------------------------------------ #
    # progression hooks
    # ------------------------------------------------------------------ #
    def _transition(self, room: RoomEngine) -> Optional[Tuple[int, Pos]]:
        return self._exits[self.active].get(room.agent)

    def _apply_entry(self, room: RoomEngine, to_tile: Pos) -> None:
        room.agent = to_tile

    # ------------------------------------------------------------------ #
    def all_held_colors(self) -> frozenset:
        """Union of key colours collected in ANY room (the shared inventory)."""
        cols = set()
        for r in getattr(self, "rooms", ()):  # tolerate partial construction
            for i in r.keys_collected:
                cols.add(r.level.keys[i].color)
        return frozenset(cols)

    def dedup_key(self) -> StateKey:
        """Drop the global step counter (monotonic); keep the active room and each
        room's folded key. dead/won are derivable from those, so they're omitted."""
        return (self.active,) + tuple(r.dedup_key() for r in self.rooms)

    # ------------------------------------------------------------------ #
    def state(self) -> Observation:
        s = self._base_state()
        room = self.rooms[self.active]
        if self.active != self._goal_room:
            exits = list(self._exits[self.active].keys())
            if exits:
                s["goal"] = list(min(exits, key=lambda e: abs(e[0] - room.agent[0]) + abs(e[1] - room.agent[1])))
        s["objective"] = "reach_goal"
        s["exits"] = [list(e) for e in self._exits[self.active].keys()]
        s["inventory"] = {
            "key_colors": sorted(self.all_held_colors()),
            "holding_item": room.holding_item,
        }
        s["ascii"] = self.ascii()
        return s

    def ascii(self) -> str:
        return f"[room {self.active + 1}/{len(self.rooms)}]\n" + self.rooms[self.active].ascii()

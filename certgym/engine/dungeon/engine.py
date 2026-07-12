"""DungeonEngine — composes per-room GridEngines into one screen-per-room world.

Design (see engine/dungeon/__init__.py):

* One ``RoomEngine`` (a thin GridEngine subclass) per room. The subclass's only
  change is that door-opening consults the SHARED key inventory — the union of key
  colours collected in *any* room — so a key found in one room opens a matching
  door in another (and backtracking works).
* Exactly one room is ``active``; ``step`` delegates to that room's grid logic.
  Stepping onto a ``RoomLink`` tile swaps the active room and repositions the
  agent (a cross-room doorway; auto-resolves on entry like every grid interaction).
* Only the goal room carries a real ``goal`` and can self-win; intermediate rooms
  have ``goal=None`` so they never self-terminate (which would break backtracking).
* ``snapshot`` composes each room's faithful snapshot (real per-room ``t``);
  ``dedup_key`` folds each room's ``t -> t mod P`` and drops the global step
  counter, so the BFS visited-set stays finite. Off-room enemies FREEZE: a room's
  local clock only advances while it is active, so an inactive room contributes a
  constant to the dedup key.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from ...dsl.schema import Dungeon, Pos
from ..base import Engine
from ..grid.engine import GridEngine
from ..types import Action, Event, Observation, StateKey, StepResult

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
        # intermediate rooms: only death is terminal (their "win" is just the exit)
        return self.dead or (self._is_goal_room and self.won)


class DungeonEngine(Engine):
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
        self.level = dungeon  # the "level" is a Dungeon (duck-typed through the pipeline)
        self.rooms: List[RoomEngine] = [
            RoomEngine(room, self, is_goal_room=(i == dungeon.goal_room))
            for i, room in enumerate(dungeon.rooms)
        ]
        # active-room -> {from_tile: (to_room, to_tile)}
        self._exits: List[Dict[Pos, Tuple[int, Pos]]] = [dict() for _ in dungeon.rooms]
        for lk in dungeon.links:
            self._exits[lk.from_room][lk.from_tile] = (lk.to_room, lk.to_tile)
        self.reset()

    # ------------------------------------------------------------------ #
    def all_held_colors(self) -> frozenset:
        """Union of key colours collected in ANY room (the shared inventory)."""
        cols = set()
        for r in getattr(self, "rooms", ()):  # tolerate partial construction
            for i in r.keys_collected:
                cols.add(r.level.keys[i].color)
        return frozenset(cols)

    def reset(self) -> Observation:
        for r in self.rooms:
            r.reset()
        self.active: int = self.level.start_room
        self.t: int = 0
        self.dead: bool = False
        self.won: bool = self._goal_reached()
        return self.state()

    def _goal_reached(self) -> bool:
        gr = self.level.goal_room
        return self.active == gr and self.rooms[gr].is_success()

    def action_space(self) -> List[Action]:
        return list(Action)

    def is_success(self) -> bool:
        return self.won

    def is_terminal(self) -> bool:
        return self.won or self.dead

    # ------------------------------------------------------------------ #
    def step(self, action: Action) -> StepResult:
        if self.is_terminal():
            return self._result(Event.WAIT, 0.0)

        self.t += 1
        room = self.rooms[self.active]
        sr = room.step(action)
        event = sr.event

        if room.dead:
            self.dead = True

        # cross-room doorway: stepping onto an exit tile warps to the linked room
        if not self.dead and room.agent in self._exits[self.active]:
            to_room, to_tile = self._exits[self.active][room.agent]
            self.active = to_room
            self.rooms[to_room].agent = to_tile
            event = Event.TELEPORT

        if not self.dead:
            self.won = self._goal_reached()
            if self.won:
                event = Event.WIN

        reward = self.level.rooms[self.level.goal_room].reward.sparse_goal_value if self.won else 0.0
        return self._result(event, reward)

    def _result(self, event: Event, reward: float) -> StepResult:
        truncated = (self.t >= self.level.horizon) and not self.is_terminal()
        if truncated and event != Event.WIN:
            event = Event.TIMEOUT
        info = {
            "success": self.won,
            "dead": self.dead,
            "t": self.t,
            "dense": 0.0,          # dense signal not modelled cross-room (logged-only anyway)
            "room": self.active,
        }
        return StepResult(
            obs=self.state(),
            reward=reward,
            terminated=self.is_terminal(),
            truncated=truncated,
            event=event,
            info=info,
        )

    # ------------------------------------------------------------------ #
    # snapshot / restore                                                  #
    # ------------------------------------------------------------------ #
    def snapshot(self) -> StateKey:
        return (
            self.t,
            self.active,
            self.dead,
            self.won,
            tuple(r.snapshot() for r in self.rooms),
        )

    def restore(self, snap: StateKey) -> None:
        self.t, self.active, self.dead, self.won, room_snaps = snap
        for r, rs in zip(self.rooms, room_snaps):
            r.restore(rs)

    def dedup_key(self) -> StateKey:
        """Drop the global step counter (monotonic); keep the active room and each
        room's folded key. dead/won are derivable from those, so they're omitted."""
        return (self.active,) + tuple(r.dedup_key() for r in self.rooms)

    # ------------------------------------------------------------------ #
    # observation + rendering                                             #
    # ------------------------------------------------------------------ #
    def state(self) -> Observation:
        room = self.rooms[self.active]
        s = dict(room.state())
        is_goal_room = self.active == self.level.goal_room
        # Give the policy a per-room target: the real goal in the goal room, else
        # the nearest exit doorway of the current room.
        if not is_goal_room:
            exits = list(self._exits[self.active].keys())
            if exits:
                s["goal"] = list(min(exits, key=lambda e: abs(e[0] - room.agent[0]) + abs(e[1] - room.agent[1])))
        s["objective"] = "reach_goal"
        s["room_index"] = self.active
        s["n_rooms"] = len(self.rooms)
        s["goal_room"] = self.level.goal_room
        s["exits"] = [list(e) for e in self._exits[self.active].keys()]
        s["inventory"] = {
            "key_colors": sorted(self.all_held_colors()),
            "holding_item": room.holding_item,
        }
        s["t"] = self.t
        s["horizon"] = self.level.horizon
        s["ascii"] = self.ascii()
        return s

    def ascii(self) -> str:
        room = self.rooms[self.active]
        header = f"[room {self.active + 1}/{len(self.rooms)}]"
        grid = room.ascii()
        # mark exit doorways not otherwise occupied
        return header + "\n" + grid

    def render(self) -> np.ndarray:
        # the active room's goal flag already marks the exit (or the final goal);
        # the "Room i/N" indicator carries progress. Just render the active screen.
        return self.rooms[self.active].render()

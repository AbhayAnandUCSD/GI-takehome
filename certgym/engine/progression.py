"""ProgressionEngine — the substrate-agnostic screen-per-room core.

Both the grid dungeon and the physics dungeon are "a chain of rooms, one active at
a time, a shared goal in the last room, transitions between rooms." That skeleton
lives here, parametrised by a few hooks; each substrate supplies the room engine
type, how a doorway fires, and how the agent is placed on entry.

Deliberately NOT part of this base: the visited-set key (grid folds a discrete
`dedup_key`; the platformer discretises a continuous `abstract_key`) and the oracle
(grid is a complete restore-BFS; physics is a positive-only prefix-replay search) —
those diverge by *determinism class*, so each substrate owns them.

Invariants shared with the single-room engines:
* only the goal room can self-win; intermediate rooms are non-terminal, so reaching
  a room's goal is a doorway, not an episode end (keeps re-entry / backtrack sound);
* off-room rooms freeze — only the active room is stepped, so an inactive room's
  local clock (and its enemies) stand still and contribute a constant to any key;
* the composite snapshot nests each room's faithful snapshot, so restore round-trips.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np

from .base import Engine
from .types import Action, Event, Observation, StateKey, StepResult


class ProgressionEngine(Engine):
    # subclasses MUST set these in __init__ before calling reset():
    #   self.level        — the concrete progression level (has .horizon, .rooms, ...)
    #   self.rooms        — List[Engine], one per room
    #   self._start_room  — int
    #   self._goal_room   — int
    rooms: List[Engine]

    # ------------------------------------------------------------------ #
    # hooks a substrate must implement
    # ------------------------------------------------------------------ #
    def _transition(self, room: Engine) -> Optional[Tuple[int, Any]]:
        """If the active room's agent has stepped into a doorway, return
        ``(to_room, entry_spec)``; else ``None``. ``entry_spec`` is opaque and passed
        straight to ``_apply_entry``."""
        raise NotImplementedError

    def _apply_entry(self, room: Engine, entry_spec: Any) -> None:
        """Place the agent at the entry point of the newly-active room."""
        raise NotImplementedError

    # ------------------------------------------------------------------ #
    # shared machinery
    # ------------------------------------------------------------------ #
    def reset(self) -> Observation:
        for r in self.rooms:
            r.reset()
        self.active: int = self._start_room
        self.t: int = 0
        self.dead: bool = False
        self.won: bool = self._goal_reached()
        return self.state()

    def _goal_reached(self) -> bool:
        gr = self._goal_room
        return self.active == gr and self.rooms[gr].is_success()

    def _goal_reward(self) -> float:
        return self.rooms[self._goal_room].level.reward.sparse_goal_value

    def action_space(self) -> List[Action]:
        return self.rooms[self.active].action_space()

    def is_success(self) -> bool:
        return self.won

    def is_terminal(self) -> bool:
        return self.won or self.dead

    def step(self, action: Action) -> StepResult:
        if self.is_terminal():
            return self._result(Event.WAIT, 0.0)

        self.t += 1
        room = self.rooms[self.active]
        sr = room.step(action)
        event = sr.event

        if getattr(room, "dead", False):
            self.dead = True

        if not self.dead:
            tr = self._transition(room)
            if tr is not None:
                to_room, entry = tr
                self.active = to_room
                self._apply_entry(self.rooms[to_room], entry)
                event = Event.TELEPORT

        if not self.dead:
            self.won = self._goal_reached()
            if self.won:
                event = Event.WIN

        reward = self._goal_reward() if self.won else 0.0
        return self._result(event, reward)

    def _result(self, event: Event, reward: float) -> StepResult:
        truncated = (self.t >= self.level.horizon) and not self.is_terminal()
        if truncated and event != Event.WIN:
            event = Event.TIMEOUT
        info = {
            "success": self.won,
            "dead": self.dead,
            "t": self.t,
            "dense": 0.0,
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
    def snapshot(self) -> StateKey:
        return (self.t, self.active, self.dead, self.won,
                tuple(r.snapshot() for r in self.rooms))

    def restore(self, snap: StateKey) -> None:
        self.t, self.active, self.dead, self.won, room_snaps = snap
        for r, rs in zip(self.rooms, room_snaps):
            r.restore(rs)

    # ------------------------------------------------------------------ #
    def _base_state(self) -> Observation:
        """Common observation: the active room's obs + progression fields. Subclasses
        wrap this and add substrate-specific bits (inventory, per-room goal, ascii)."""
        s = dict(self.rooms[self.active].state())
        s["room_index"] = self.active
        s["n_rooms"] = len(self.rooms)
        s["goal_room"] = self._goal_room
        s["t"] = self.t
        s["horizon"] = self.level.horizon
        return s

    def state(self) -> Observation:
        return self._base_state()

    def render(self) -> np.ndarray:
        return self.rooms[self.active].render()

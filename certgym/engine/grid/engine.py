"""The grid engine.

A deterministic tile world. Every interaction auto-resolves on entering a tile,
so the action space is just {up,down,left,right,wait}. State is fully discrete,
which is what lets the oracle be a *complete* BFS.

Determinism contract: given a Level and a sequence of actions, the trajectory is
identical every time. No wall-clock, no global RNG in ``step``. ``snapshot`` folds
the timestep into ``t mod P`` (P = lcm of enemy periods) so the reachable state
set is finite even with moving enemies; the oracle caps search depth at the
horizon separately.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ...dsl.schema import Level, ObjectiveType, Pos
from ..base import Engine
from ..types import Action, Event, Observation, StateKey, StepResult


class GridEngine(Engine):
    def __init__(self, level: Level):
        self.level = level
        self._P = max(1, level.enemy_period_lcm())
        # static lookups
        self._walls = level.wall_set
        self._hazards = level.hazard_set
        self._key_at: Dict[Pos, int] = {k.pos: i for i, k in enumerate(level.keys)}
        self._door_at: Dict[Pos, int] = {d.pos: i for i, d in enumerate(level.doors)}
        self._button_at: Dict[Pos, int] = {b: i for i, b in enumerate(level.buttons)}
        self._pickup_at: Dict[Pos, int] = {p: i for i, p in enumerate(level.pickups)}
        self._tp_dest: Dict[Pos, Pos] = {}
        for tp in level.teleporters:
            self._tp_dest[tp.a] = tp.b
            self._tp_dest[tp.b] = tp.a
        self._required_pickups = (
            level.objective.count if level.objective.count is not None else len(level.pickups)
        )
        self.reset()

    # ------------------------------------------------------------------ #
    @classmethod
    def validate(cls, level: Level):
        from ...dsl.validators import validate_level
        return validate_level(level)

    @classmethod
    def instantiate(cls, level: Level) -> "GridEngine":
        return cls(level)

    def reset(self) -> Observation:
        self.t = 0
        self.agent: Pos = self.level.agent_start
        self.keys_collected: frozenset = frozenset()
        self.doors_open: frozenset = frozenset()
        self.pickups_collected: frozenset = frozenset()
        self.boxes: Tuple[Pos, ...] = tuple(self.level.boxes)
        self.holding_item: bool = False
        self.item_pos: Optional[Pos] = self.level.item
        self.item_placed: bool = False
        self.dead: bool = False
        self.won: bool = self._goal_satisfied()
        return self.state()

    # ------------------------------------------------------------------ #
    def action_space(self) -> List[Action]:
        return list(Action)

    def _held_colors(self) -> frozenset:
        return frozenset(self.level.keys[i].color for i in self.keys_collected)

    def enemy_positions(self, t: Optional[int] = None) -> List[Pos]:
        tt = self.t if t is None else t
        return [e.position_at(tt) for e in self.level.enemies]

    def _goal_satisfied(self) -> bool:
        obj = self.level.objective.type
        if obj == ObjectiveType.REACH_GOAL:
            return self.level.goal is not None and self.agent == self.level.goal
        if obj == ObjectiveType.COLLECT_ALL:
            return len(self.pickups_collected) >= self._required_pickups
        if obj == ObjectiveType.PICK_AND_PLACE:
            return self.item_placed
        return False

    def is_success(self) -> bool:
        return self.won

    def is_terminal(self) -> bool:
        return self.won or self.dead

    # ------------------------------------------------------------------ #
    def step(self, action: Action) -> StepResult:
        if self.is_terminal():
            # stepping a terminal state is a no-op (defensive)
            return self._result(Event.WAIT, 0.0)

        self.t += 1
        event = self._resolve_move(action)

        # enemies move with time; collision is death
        if not self.dead:
            enemy_cells = self.enemy_positions(self.t)
            if self.agent in enemy_cells:
                self.dead = True
                event = Event.DIE_ENEMY

        if not self.dead:
            self.won = self._goal_satisfied()
            if self.won:
                event = Event.WIN

        reward = self.level.reward.sparse_goal_value if self.won else 0.0
        return self._result(event, reward)

    def _resolve_move(self, action: Action) -> Event:
        if action == Action.WAIT:
            return Event.WAIT

        dx, dy = action.delta
        tgt = (self.agent[0] + dx, self.agent[1] + dy)

        if not self.level.in_bounds(tgt) or tgt in self._walls:
            return Event.BLOCKED

        # closed door?
        if tgt in self._door_at:
            di = self._door_at[tgt]
            if di not in self.doors_open:
                door = self.level.doors[di]
                if door.button_controlled:
                    return Event.BLOCKED  # only a button opens it
                if door.color in self._held_colors():
                    self.doors_open = self.doors_open | {di}
                    self.agent = tgt
                    self._enter_effects(tgt)
                    return Event.OPEN_DOOR
                return Event.BLOCKED

        # box push?
        box_set = set(self.boxes)
        if tgt in box_set:
            beyond = (tgt[0] + dx, tgt[1] + dy)
            if (
                self.level.in_bounds(beyond)
                and beyond not in self._walls
                and beyond not in self._hazards
                and beyond not in box_set
                and not (beyond in self._door_at and self._door_at[beyond] not in self.doors_open)
            ):
                new_boxes = list(self.boxes)
                new_boxes[new_boxes.index(tgt)] = beyond
                self.boxes = tuple(new_boxes)
                self.agent = tgt
                return Event.PUSH_BOX
            return Event.BLOCKED

        # hazard = death
        if tgt in self._hazards:
            self.agent = tgt
            self.dead = True
            return Event.DIE_HAZARD

        # plain move onto floor / special tile
        self.agent = tgt
        return self._enter_effects(tgt)

    def _enter_effects(self, cell: Pos, allow_teleport: bool = True) -> Event:
        event = Event.MOVE

        if cell in self._key_at:
            ki = self._key_at[cell]
            if ki not in self.keys_collected:
                self.keys_collected = self.keys_collected | {ki}
                event = Event.COLLECT_KEY

        if cell in self._pickup_at:
            pi = self._pickup_at[cell]
            if pi not in self.pickups_collected:
                self.pickups_collected = self.pickups_collected | {pi}
                event = Event.COLLECT_PICKUP

        if cell in self._button_at:
            # press: open every button-controlled door
            newly = {i for i, d in enumerate(self.level.doors) if d.button_controlled}
            if not newly <= self.doors_open:
                self.doors_open = self.doors_open | newly
                event = Event.PRESS_BUTTON

        # pick / place item
        if self.item_pos is not None and not self.item_placed:
            if not self.holding_item and cell == self.item_pos:
                self.holding_item = True
                event = Event.PICK_ITEM
        if self.holding_item:
            self.item_pos = cell  # item follows the agent
            if self.level.target is not None and cell == self.level.target:
                self.holding_item = False
                self.item_placed = True
                event = Event.PLACE_ITEM

        # teleport last (single hop, no re-trigger)
        if allow_teleport and cell in self._tp_dest:
            dest = self._tp_dest[cell]
            box_set = set(self.boxes)
            if dest not in self._walls and dest not in box_set:
                self.agent = dest
                self._enter_effects(dest, allow_teleport=False)
                event = Event.TELEPORT

        return event

    # ------------------------------------------------------------------ #
    def _result(self, event: Event, reward: float) -> StepResult:
        truncated = (self.t >= self.level.horizon) and not self.is_terminal()
        if truncated and event not in (Event.WIN,):
            event = Event.TIMEOUT
        info = {
            "success": self.won,
            "dead": self.dead,
            "t": self.t,
            "dense": self._dense_reward(reward),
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
        """Faithful, fully-restorable state (keeps the REAL timestep)."""
        return (
            self.t,
            self.agent,
            self.keys_collected,
            self.doors_open,
            self.pickups_collected,
            self.boxes,
            self.holding_item,
            self.item_pos,
            self.item_placed,
            self.dead,
            self.won,
        )

    def restore(self, snap: StateKey) -> None:
        (
            self.t, self.agent, self.keys_collected, self.doors_open,
            self.pickups_collected, self.boxes, self.holding_item,
            self.item_pos, self.item_placed, self.dead, self.won,
        ) = snap

    def dedup_key(self) -> StateKey:
        """Canonical key for the oracle's visited-set. Folds the timestep into
        ``t mod P`` (P = lcm of enemy periods) so the reachable-state set stays
        finite with moving enemies, while ``snapshot`` keeps the real t. When
        there are no enemies (P=1) the timestep drops out entirely."""
        return (self.t % self._P,) + self.snapshot()[1:]

    # ------------------------------------------------------------------ #
    # observation                                                         #
    # ------------------------------------------------------------------ #
    def state(self) -> Observation:
        lv = self.level
        return {
            "grid_size": [lv.width, lv.height],
            "agent": list(self.agent),
            "goal": list(lv.goal) if lv.goal is not None else None,
            "walls": [list(w) for w in lv.walls],
            "hazards": [list(h) for h in lv.hazards],
            "keys": [
                {"pos": list(k.pos), "color": k.color, "collected": i in self.keys_collected}
                for i, k in enumerate(lv.keys)
            ],
            "doors": [
                {"pos": list(d.pos), "color": d.color, "button": d.button_controlled,
                 "open": i in self.doors_open}
                for i, d in enumerate(lv.doors)
            ],
            "buttons": [list(b) for b in lv.buttons],
            "pickups": [
                {"pos": list(p), "collected": i in self.pickups_collected}
                for i, p in enumerate(lv.pickups)
            ],
            "item": (
                {"pos": list(self.item_pos), "held": self.holding_item, "placed": self.item_placed}
                if self.item_pos is not None or self.item_placed else None
            ),
            "target": list(lv.target) if lv.target is not None else None,
            "boxes": [list(b) for b in self.boxes],
            "enemies": [list(p) for p in self.enemy_positions()],
            "teleporters": [{"a": list(t.a), "b": list(t.b)} for t in lv.teleporters],
            "inventory": {
                "key_colors": sorted(self._held_colors()),
                "holding_item": self.holding_item,
            },
            "objective": lv.objective.type.value,
            "objective_count": self._required_pickups if lv.objective.type == ObjectiveType.COLLECT_ALL else None,
            "t": self.t,
            "horizon": lv.horizon,
            "ascii": self.ascii(),
            "legal_actions": [a.value for a in self.action_space()],
        }

    def ascii(self) -> str:
        """A compact glyph map — greatly helps the LLM agent 'see' the layout."""
        lv = self.level
        grid = [["." for _ in range(lv.width)] for _ in range(lv.height)]

        def put(p, ch):
            if lv.in_bounds(p):
                grid[p[1]][p[0]] = ch

        for w in lv.walls:
            put(w, "#")
        for h in lv.hazards:
            put(h, "^")
        for tp in lv.teleporters:
            put(tp.a, "O"); put(tp.b, "O")
        for i, k in enumerate(lv.keys):
            if i not in self.keys_collected:
                put(k.pos, "k")
        for i, d in enumerate(lv.doors):
            put(d.pos, "/" if i in self.doors_open else "D")
        for b in lv.buttons:
            put(b, "b")
        for i, p in enumerate(lv.pickups):
            if i not in self.pickups_collected:
                put(p, "*")
        for bx in self.boxes:
            put(bx, "$")
        if lv.target is not None:
            put(lv.target, "x")
        if self.item_pos is not None and not self.holding_item and not self.item_placed:
            put(self.item_pos, "i")
        if lv.goal is not None:
            put(lv.goal, "G")
        for e in self.enemy_positions():
            put(e, "E")
        put(self.agent, "@")
        return "\n".join("".join(row) for row in grid)

    # ------------------------------------------------------------------ #
    def _subgoal_target(self) -> Optional[Pos]:
        obj = self.level.objective.type
        if obj == ObjectiveType.REACH_GOAL:
            return self.level.goal
        if obj == ObjectiveType.PICK_AND_PLACE:
            if self.holding_item:
                return self.level.target
            return self.item_pos
        if obj == ObjectiveType.COLLECT_ALL:
            remaining = [p for i, p in enumerate(self.level.pickups) if i not in self.pickups_collected]
            if not remaining:
                return None
            return min(remaining, key=lambda p: abs(p[0] - self.agent[0]) + abs(p[1] - self.agent[1]))
        return None

    def _dense_reward(self, sparse: float) -> float:
        """LOGGED-ONLY shaped signal. Never used by the agent or the oracle."""
        r = self.level.reward
        val = r.step_penalty
        if self.dead:
            val += r.hazard_penalty
        tgt = self._subgoal_target()
        if tgt is not None:
            d = abs(tgt[0] - self.agent[0]) + abs(tgt[1] - self.agent[1])
            val += -r.progress_weight * d * 0.01
        return val + sparse

    # ------------------------------------------------------------------ #
    def render(self) -> np.ndarray:
        from .render import render_frame
        return render_frame(self)

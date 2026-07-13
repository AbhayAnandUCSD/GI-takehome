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
from ..types import Action, Event, GRID_ACTIONS, Observation, StateKey, StepResult


def _manhattan(a: Pos, b: Pos) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class GridEngine(Engine):
    def __init__(self, level: Level):
        self.level = level
        # P folds t for PATROL enemies only; chase enemies carry live state.
        self._P = max(1, level.patrol_period_lcm())
        self._chase_idx = [i for i, e in enumerate(level.enemies) if e.is_chase]
        # static lookups
        self._walls = level.wall_set
        self._hazards = level.hazard_set
        self._ice = level.ice_set          # slide terrain (empty => no behavior change)
        self._mud = level.mud_set          # slow terrain (a move INTO mud costs 2 ticks)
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
        self._stages = level.resolved_stages()  # ((leaf,...), ...) — degenerate => ((objective,),)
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
        # live positions of chase enemies (patrol enemies stay a function of t)
        self.chase_pos: Tuple[Pos, ...] = tuple(
            self.level.enemies[i].start for i in self._chase_idx
        )
        self.stage: int = 0
        self._advance_stages()
        self.won: bool = self.stage >= len(self._stages)
        return self.state()

    # ------------------------------------------------------------------ #
    def action_space(self) -> List[Action]:
        # ONLY the 5 grid verbs. (The shared Action enum also carries heading verbs;
        # returning list(Action) would advertise them as legal and — on teleporter
        # grids — a re-enter-current-cell no-op actually re-fires teleport effects,
        # falsely certifying otherwise-unsolvable grids. Keep this pinned to GRID_ACTIONS.)
        return list(GRID_ACTIONS)

    def _held_colors(self) -> frozenset:
        return frozenset(self.level.keys[i].color for i in self.keys_collected)

    def enemy_positions(self, t: Optional[int] = None) -> List[Pos]:
        tt = self.t if t is None else t
        out: List[Pos] = []
        ci = 0
        for e in self.level.enemies:
            if e.is_chase:
                out.append(self.chase_pos[ci])
                ci += 1
            else:
                out.append(e.position_at(tt))
        return out

    def _chase_next(self, epos: Pos, agent: Pos, aggro: int) -> Pos:
        """Memoryless, deterministic pursuit: step one cell toward the agent when
        it is within line-of-sight aggro range, else hold. A pure function of
        (epos, agent, walls, doors, boxes) with a fixed neighbour tie-break — so
        no per-enemy memory enters state and witnesses stay reproducible."""
        if _manhattan(epos, agent) > aggro or not self._los_clear(epos, agent):
            return epos
        best, bestd = epos, _manhattan(epos, agent)
        box_set = set(self.boxes)
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):  # UP, DOWN, LEFT, RIGHT
            n = (epos[0] + dx, epos[1] + dy)
            if not self.level.in_bounds(n) or n in self._walls or n in box_set:
                continue
            if n in self._door_at and self._door_at[n] not in self.doors_open:
                continue  # a closed door blocks the enemy too
            d = _manhattan(n, agent)
            if d < bestd:
                best, bestd = n, d
        return best

    def _los_clear(self, a: Pos, b: Pos) -> bool:
        """Bresenham line-of-sight: blocked if any intermediate cell is a wall."""
        x0, y0 = a
        x1, y1 = b
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        x, y = x0, y0
        while (x, y) != (x1, y1):
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy
            if (x, y) != (x1, y1) and (x, y) in self._walls:
                return False
        return True

    def _advance_chasers(self, agent: Pos) -> None:
        if not self._chase_idx:
            return
        self.chase_pos = tuple(
            self._chase_next(self.chase_pos[ci], agent, self.level.enemies[i].aggro)
            for ci, i in enumerate(self._chase_idx)
        )

    def _leaf_satisfied(self, leaf) -> bool:
        """Is a single sub-goal leaf true right now? All predicates read ONLY
        state that already lives in snapshot() (agent / collected sets / doors /
        placement), so no leaf needs new engine state."""
        obj = leaf.type
        if obj == ObjectiveType.REACH_GOAL:
            return self.level.goal is not None and self.agent == self.level.goal
        if obj == ObjectiveType.COLLECT_ALL:
            need = leaf.count if leaf.count is not None else len(self.level.pickups)
            return len(self.pickups_collected) >= need
        if obj == ObjectiveType.PICK_AND_PLACE:
            return self.item_placed
        if obj == ObjectiveType.COLLECT_KEY:
            return leaf.ref in self._held_colors()
        if obj == ObjectiveType.PRESS_BUTTON:
            controlled = [i for i, d in enumerate(self.level.doors) if d.button_controlled]
            return bool(controlled) and all(i in self.doors_open for i in controlled)
        return False

    def _stage_satisfied(self, i: int) -> bool:
        return all(self._leaf_satisfied(leaf) for leaf in self._stages[i])

    def _advance_stages(self) -> None:
        """Monotonically advance past every already-satisfied leading stage."""
        while self.stage < len(self._stages) and self._stage_satisfied(self.stage):
            self.stage += 1

    def is_success(self) -> bool:
        return self.won

    def is_terminal(self) -> bool:
        return self.won or self.dead

    # ------------------------------------------------------------------ #
    def step(self, action: Action) -> StepResult:
        if self.is_terminal():
            # stepping a terminal state is a no-op (defensive)
            return self._result(Event.WAIT, 0.0)

        agent_old = self.agent
        self.t += 1
        event = self._resolve_move(action)

        # enemies move; stepping onto any enemy is death. A CHASE enemy that
        # trades cells with the agent in one tick (a "swap") also kills — you
        # can't phase through a pursuer. Patrol semantics are unchanged (a
        # no-op swap check when there are no chasers), so existing envs and
        # their witnesses replay identically.
        if not self.dead:
            chase_old = self.chase_pos                     # pre-move chaser cells
            self._advance_chasers(self.agent)              # chasers home on the new agent cell
            enemy_new = self.enemy_positions(self.t)
            swapped = any(self.agent == co and agent_old == cn
                          for co, cn in zip(chase_old, self.chase_pos))
            if self.agent in enemy_new or swapped:
                self.dead = True
                event = Event.DIE_ENEMY

        if not self.dead:
            self._advance_stages()
            self.won = self.stage >= len(self._stages)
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
        event = self._enter_effects(tgt)
        # ICE: if we landed on ice (and didn't teleport off it), slide.
        if tgt in self._ice and not self.dead and self.agent == tgt:
            event = self._slide(dx, dy)
        # MUD: a move that comes to rest ON mud costs an extra tick (slow).
        if not self.dead and self.agent in self._mud:
            self.t += 1
        return event

    def _slide(self, dx, dy) -> Event:
        """Hybrid ice slide: keep moving in (dx, dy) while on ice; stop on the first
        non-ice walkable cell, or on the last ice cell before a wall/box/closed-door/
        edge. Resolves tile effects at each cell entered; a slid-into hazard is death;
        a teleport ends the slide."""
        while True:
            cur = self.agent
            nxt = (cur[0] + dx, cur[1] + dy)
            if (not self.level.in_bounds(nxt) or nxt in self._walls
                    or nxt in set(self.boxes)
                    or (nxt in self._door_at and self._door_at[nxt] not in self.doors_open)):
                return Event.SLIDE                     # blocked ahead -> stop on this ice cell
            if nxt in self._hazards:
                self.agent = nxt
                self.dead = True
                return Event.DIE_HAZARD                 # slid into lava
            self.agent = nxt
            self._enter_effects(nxt)                    # collect/key/button/item/teleport
            if self.agent != nxt or nxt not in self._ice:
                return Event.SLIDE                       # teleported OR reached solid ground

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
        """Faithful, fully-restorable state (keeps the REAL timestep). The
        monotonic ``stage`` index rides along so it flows into ``dedup_key`` for
        free — the oracle then distinguishes 'same cell, different quest progress'
        and BFS stays complete."""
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
            self.stage,
            self.chase_pos,
        )

    def restore(self, snap: StateKey) -> None:
        (
            self.t, self.agent, self.keys_collected, self.doors_open,
            self.pickups_collected, self.boxes, self.holding_item,
            self.item_pos, self.item_placed, self.dead, self.won, self.stage,
            self.chase_pos,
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
            "ice": [list(c) for c in lv.ice],
            "mud": [list(c) for c in lv.mud],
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
            "stage": self.stage,
            "n_stages": len(self._stages),
            "stage_goals": self._stage_goals_obs(),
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
        for c in lv.ice:
            put(c, "~")
        for c in lv.mud:
            put(c, "%")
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
    def _leaf_target(self, leaf) -> Optional[Pos]:
        """A cell that, if reached/acted-on, makes progress toward ``leaf`` — used
        for navigation hints (obs) and the logged dense signal only."""
        obj = leaf.type
        if obj == ObjectiveType.REACH_GOAL:
            return self.level.goal
        if obj == ObjectiveType.PICK_AND_PLACE:
            return self.level.target if self.holding_item else self.item_pos
        if obj == ObjectiveType.COLLECT_ALL:
            remaining = [p for i, p in enumerate(self.level.pickups) if i not in self.pickups_collected]
            if not remaining:
                return None
            return min(remaining, key=lambda p: abs(p[0] - self.agent[0]) + abs(p[1] - self.agent[1]))
        if obj == ObjectiveType.COLLECT_KEY:
            for i, k in enumerate(self.level.keys):
                if k.color == leaf.ref and i not in self.keys_collected:
                    return k.pos
            return None
        if obj == ObjectiveType.PRESS_BUTTON:
            if not self.level.buttons:
                return None
            return min(self.level.buttons, key=lambda p: abs(p[0] - self.agent[0]) + abs(p[1] - self.agent[1]))
        return None

    def _stage_goals_obs(self):
        """Describe the CURRENT stage's leaves (kind/count/ref/done + a resolved
        target cell) so a policy can navigate an ordered quest."""
        if self.stage >= len(self._stages):
            return []
        out = []
        for leaf in self._stages[self.stage]:
            g = {"type": leaf.type.value, "count": leaf.count, "ref": leaf.ref,
                 "done": self._leaf_satisfied(leaf)}
            tgt = self._leaf_target(leaf)
            if tgt is not None:
                g["target"] = list(tgt)
            out.append(g)
        return out

    def _subgoal_target(self) -> Optional[Pos]:
        """Nearest cell advancing the current stage's first unmet leaf."""
        if self.stage >= len(self._stages):
            return None
        for leaf in self._stages[self.stage]:
            if not self._leaf_satisfied(leaf):
                tgt = self._leaf_target(leaf)
                if tgt is not None:
                    return tgt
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

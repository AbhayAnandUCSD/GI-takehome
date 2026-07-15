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


# --------------------------------------------------------------------------- #
# Shared ray primitive (aim-and-shoot). ONE Bresenham used by _los_clear, the   #
# engine's FIRE, the oracle's hittability, and the generator's placement check  #
# — so prediction and replay cannot diverge.                                    #
# --------------------------------------------------------------------------- #
_AIM0: Pos = (1, 0)              # default aim (points +x); a naive fire misses oblique targets
_AIM_VERBS = (Action.AIM_LEFT, Action.AIM_RIGHT, Action.AIM_UP, Action.AIM_DOWN)  # FREE (no time cost)
_RANGED_VERBS = (Action.AIM_LEFT, Action.AIM_RIGHT, Action.AIM_UP, Action.AIM_DOWN, Action.FIRE)


def _bresenham(x0: int, y0: int, x1: int, y1: int):
    """Yield integer cells from (x0,y0) to (x1,y1) inclusive, Bresenham order."""
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    x, y = x0, y0
    while True:
        yield (x, y)
        if (x, y) == (x1, y1):
            return
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy


def _raycast(start: Pos, aim: Pos, walls, targets, width: int, height: int):
    """March a ray from ``start`` in integer direction ``aim`` (reduced by gcd).
    Returns the FIRST cell in ``targets`` reached before any wall / the border, or
    None (miss). Blocked ONLY by walls — hazards/floors are transparent, which is
    what lets a shot cross a lava lane the agent cannot walk. Pure + deterministic."""
    dx, dy = aim
    if dx == 0 and dy == 0:
        return None
    from math import gcd
    g = gcd(abs(dx), abs(dy)) or 1
    rx, ry = dx // g, dy // g
    n = width + height + 2
    end = (start[0] + rx * n, start[1] + ry * n)
    first = True
    for c in _bresenham(start[0], start[1], end[0], end[1]):
        if first:                       # skip the origin cell
            first = False
            continue
        if not (0 <= c[0] < width and 0 <= c[1] < height):
            return None
        if c in walls:
            return None
        if c in targets:
            return c
    return None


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
        # aim-and-shoot (mouse-delta channel). Only a ranged level exposes AIM_*/FIRE
        # and carries aim/neutralized state; everything else is byte-identical.
        self._has_ranged = level.is_ranged()
        self._switch_at: Dict[Pos, int] = {s.pos: i for i, s in enumerate(level.switches)}
        self._aim_max = max(1, level.aim_max)
        # Turret firing station. None => fire-anywhere (legacy, byte-identical). Set =>
        # FIRE only neutralises while agent == turret (the agent must navigate to it).
        self.turret: Optional[Pos] = level.turret
        # a plate (BOX_ON_TARGET drop target) reads differently from a carry drop-target
        self._target_is_plate = any(
            leaf.type == ObjectiveType.BOX_ON_TARGET
            for stage in level.resolved_stages() for leaf in stage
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

    @classmethod
    def naive_policies(cls):
        """Brain-dead aim-shoot baselines for `degeneracy_naive`: fire from the start
        without navigating, or nudge-then-fire. A ranged level any of these solves is
        rejected as too easy. Each policy GATES on ``obs['aim_max']`` (only ranged
        levels set it) and returns WAIT otherwise — so on non-ranged grids they are
        inert no-ops (never emit FIRE, which would otherwise route through the move
        path and re-fire teleporters)."""
        def fire_now(obs):
            return Action.FIRE if obs.get("aim_max") else Action.WAIT

        def nudge_fire(k):
            def act(obs):
                if not obs.get("aim_max"):
                    return Action.WAIT
                return Action.FIRE if int(obs.get("t", 0)) % (k + 1) == k else Action.AIM_RIGHT
            return act

        return [("fire-default", fire_now),
                ("nudgeR-fire@2", nudge_fire(2)),
                ("nudgeR-fire@4", nudge_fire(4))]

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
        # aim-and-shoot mutable state (scrubbed every reset so the oracle's reused
        # engine can't carry a stale aim/kill). ``neutralized`` holds ("s",i)/("e",i)
        # tags of downed switches/guards.
        self.aim: Pos = _AIM0
        self.neutralized: frozenset = frozenset()
        # PRESENTATION-ONLY: the cell a shot connected with on THIS tick, else None.
        # Deliberately NOT in snapshot/dedup_key — it is not state the search may branch
        # on, and adding it would change the ranged snapshot and blow the visited-set up
        # (every fired/not-fired tick would become a distinct state). It exists because a
        # shot is otherwise invisible: `_aim_overlay` traces to the first LIVE target, so
        # the instant a switch is hit it leaves `_target_cells()` and the ray overshoots
        # through it. The renderer cannot recompute the endpoint either — `_best_hitting_aim`
        # aims to hit first among LIVE targets, so a ray may pass through an already-dead
        # switch, and re-raycasting against all-ever-targets would stop the beam at the corpse.
        self.last_shot: Optional[Pos] = None
        self.stage: int = 0
        self._advance_stages()
        self.won: bool = self.stage >= len(self._stages)
        return self.state()

    # ------------------------------------------------------------------ #
    def action_space(self) -> List[Action]:
        # Non-ranged: ONLY the 5 grid verbs. (The shared Action enum also carries
        # the aim/fire verbs; returning list(Action) would advertise them as legal and —
        # on teleporter grids — a re-enter-current-cell no-op actually re-fires
        # teleport effects, falsely certifying otherwise-unsolvable grids.)
        # Ranged: add the aim/fire verbs (the mouse-delta channel). AIM_*/FIRE are
        # resolved at the TOP of step(), before _resolve_move, so they never touch the
        # movement/teleport path. Existing (non-ranged) levels stay byte-identical.
        if self._has_ranged:
            return list(GRID_ACTIONS) + list(_RANGED_VERBS)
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
        """Bresenham line-of-sight: blocked if any intermediate cell is a wall.
        Shares the module ``_bresenham`` walk with the FIRE raycast."""
        cells = list(_bresenham(a[0], a[1], b[0], b[1]))
        for c in cells[1:-1]:               # intermediates only
            if c in self._walls:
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
        if obj == ObjectiveType.OPEN_DOOR:
            # the door IS the goal: win when every keyed (non-button) door is open.
            keyed = [i for i, d in enumerate(self.level.doors) if not d.button_controlled]
            return bool(keyed) and all(i in self.doors_open for i in keyed)
        if obj == ObjectiveType.BOX_ON_TARGET:
            # sokoban-to-plate: win when a box has been pushed onto the target plate.
            return self.level.target is not None and self.level.target in self.boxes
        if obj == ObjectiveType.SHOOT_TARGET:
            # a specific switch (leaf.ref) if given, else EVERY shootable target
            # (switch or guard) neutralised
            if leaf.ref is not None:
                return ("s", leaf.ref) in self.neutralized
            targets = [("s", i) for i in range(len(self.level.switches))]
            if self.level.shoot_enemies:
                targets += [("e", i) for i in range(len(self.level.enemies))]
            return bool(targets) and all(t in self.neutralized for t in targets)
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

        # Cleared for EVERY action, before the aim branch returns: a beam marks exactly the
        # tick it fires. Aiming is free and returns early below, so clearing further down
        # would leave the beam lit across a re-aim (`fire, aim_*, ...` — how you dial onto a
        # second target), drawing a shot on a frame where nothing fired.
        self.last_shot = None

        # Aiming is FREE: adjust the aim vector (mouse deltaX/deltaY) WITHOUT advancing
        # time or moving enemies. A shot is instant relative to the mouse; enemies move
        # only on MOVE/WAIT/FIRE. This is what keeps the oracle COMPLETE for MOVING
        # targets — you can always line the aim up, so "killable" reduces to a clear
        # line-of-sight at some reachable moment (no dial-timing race to lose).
        if self._has_ranged and action in _AIM_VERBS:
            self._nudge_aim(action)
            return self._result(Event.MOVE, 0.0)

        agent_old = self.agent
        self.t += 1
        # FIRE resolves at the TOP (before any movement/teleport path). Only ranged
        # levels ever return it from action_space.
        if self._has_ranged and action == Action.FIRE:
            event = self._fire()
        else:
            event = self._resolve_move(action)

        # enemies move; stepping onto any LIVE enemy is death. A CHASE enemy that
        # trades cells with the agent in one tick (a "swap") also kills — you
        # can't phase through a pursuer. Patrol semantics are unchanged (a
        # no-op swap check when there are no chasers), so existing envs and
        # their witnesses replay identically. A SHOT-neutralised enemy is gone and
        # can neither kill nor swap (``neutralized`` is empty on non-ranged levels,
        # so this filter is a no-op there).
        if not self.dead:
            chase_old = self.chase_pos                     # pre-move chaser cells
            self._advance_chasers(self.agent)              # chasers home on the new agent cell
            enemy_new = {p for i, p in enumerate(self.enemy_positions(self.t))
                         if ("e", i) not in self.neutralized}
            swapped = any(self.agent == co and agent_old == cn
                          for ci, (co, cn) in enumerate(zip(chase_old, self.chase_pos))
                          if ("e", self._chase_idx[ci]) not in self.neutralized)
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
    # aim-and-shoot (mouse-delta channel)                                 #
    # ------------------------------------------------------------------ #
    def _nudge_aim(self, action: Action) -> None:
        """Adjust the integer aim (mouse deltaX/deltaY), clamped to [-K,K]. FREE — the
        caller does not advance time or move enemies. FIRE is handled separately."""
        dx, dy = self.aim
        if action == Action.AIM_LEFT:
            dx -= 1
        elif action == Action.AIM_RIGHT:
            dx += 1
        elif action == Action.AIM_UP:
            dy -= 1
        elif action == Action.AIM_DOWN:
            dy += 1
        k = self._aim_max
        self.aim = (max(-k, min(k, dx)), max(-k, min(k, dy)))

    def _fire(self) -> Event:
        # Turret gate: FIRE only neutralises while the agent stands ON the firing
        # station — a spent (inert) shot otherwise, so the agent must navigate to the
        # turret. Every ranged level carries a turret; removing it (coherence ablation)
        # makes FIRE impossible ⇒ the turret is provably load-bearing.
        if self.turret is None or self.agent != self.turret:
            return Event.WAIT
        hit = _raycast(self.agent, self.aim, self._walls, self._target_cells(),
                       self.level.width, self.level.height)
        if hit is None:
            return Event.WAIT                       # spent shot (missed) — a dead end
        self.last_shot = hit                        # presentation-only; see reset()
        if hit in self._switch_at:
            si = self._switch_at[hit]
            tag = ("s", si)
            if tag not in self.neutralized:
                self.neutralized = self.neutralized | {tag}
                ref = self.level.switches[si].ref   # open every matching switch-door
                newly = {i for i, d in enumerate(self.level.doors)
                         if d.switch_controlled and d.color == ref}
                self.doors_open = self.doors_open | newly
            return Event.SHOOT
        for i, cell in enumerate(self.enemy_positions(self.t)):   # else a live guard
            if cell == hit and ("e", i) not in self.neutralized:
                self.neutralized = self.neutralized | {("e", i)}
                break
        return Event.SHOOT

    def _target_cells(self) -> set:
        """Live shootable cells right now (switches + guards not yet neutralised)."""
        cells = {pos for pos, i in self._switch_at.items()
                 if ("s", i) not in self.neutralized}
        if self.level.shoot_enemies:
            for i, cell in enumerate(self.enemy_positions(self.t)):
                if ("e", i) not in self.neutralized:
                    cells.add(cell)
        return cells

    def _best_hitting_aim(self, tcell: Pos, live: set) -> Optional[Pos]:
        """The hitting aim with the SMALLEST dial cost from the current aim (fewest
        AIM nudges), tie-broken deterministically. Because the oracle's search never
        dials aim outside a macro, every searched cell has aim==aim0, so min-dial =
        the globally cheapest shot from here → the macro witness is OPTIMAL and the
        oracle stays complete even at a tight horizon. None => unhittable from here."""
        k = self._aim_max
        w, h = self.level.width, self.level.height
        cx, cy = self.aim
        best, best_cost = None, None
        for ay in range(-k, k + 1):
            for ax in range(-k, k + 1):
                if ax == 0 and ay == 0:
                    continue
                if _raycast(self.agent, (ax, ay), self._walls, live, w, h) == tcell:
                    cost = abs(ax - cx) + abs(ay - cy)
                    if best_cost is None or cost < best_cost or (cost == best_cost and (ax, ay) < best):
                        best, best_cost = (ax, ay), cost
        return best

    @staticmethod
    def _dial_seq(cur: Pos, tgt: Pos) -> List[Action]:
        """Minimal AIM_* nudges from ``cur`` aim to ``tgt`` aim."""
        seq: List[Action] = []
        cx, cy = cur
        tx, ty = tgt
        seq += [Action.AIM_RIGHT] * max(0, tx - cx) + [Action.AIM_LEFT] * max(0, cx - tx)
        seq += [Action.AIM_DOWN] * max(0, ty - cy) + [Action.AIM_UP] * max(0, cy - ty)
        return seq

    def _shot_macros(self):
        """Atomic shot macros: ``[dial aim (FREE)] + [FIRE (1 tick)]`` for each live
        target the agent has a clear, in-envelope line to when the shot resolves.
        Because aiming is FREE, no leading/timing is needed — you dial straight onto
        the target's fire-tick cell and fire. So this is complete for STATIC, PATROL
        and CHASE alike: the search's MOVE/WAIT transitions carry a moving guard into
        (or out of) a clear line, and the shot fires the instant a line exists. The
        fire tick is t+1 (FIRE is the only time-advancing action in the macro): a
        patrol has moved to ``position_at(t+1)``; a chaser is still at its current cell
        (it advances AFTER the shot resolves)."""
        # The aim for EACH target is chosen against the FULL fire-tick live set, so the
        # emitted ray provably hits THAT target FIRST — matching what _fire() really
        # does (it raycasts against every live target). Using only {cell} could pick a
        # ray that another target blocks, so the search would miss the clean alternate
        # ray and wrongly report UNSOLVABLE (the multi-target interference bug).
        # Turret gate: shot macros are only reachable while the agent stands on the
        # firing station, so the search must navigate to the turret before firing
        # (keeps aim out of dedup; BFS stays complete).
        if self.turret is None or self.agent != self.turret:
            return []
        fire_live = self._fire_target_cells()
        macros = []
        for i, s in enumerate(self.level.switches):
            if ("s", i) in self.neutralized:
                continue
            aim = self._best_hitting_aim(s.pos, fire_live)
            if aim is not None:
                macros.append((f"shoot:s{i}", self._dial_seq(self.aim, aim) + [Action.FIRE]))
        if self.level.shoot_enemies:
            for i, e in enumerate(self.level.enemies):
                if ("e", i) in self.neutralized:
                    continue
                if e.is_chase:
                    cell = self.chase_pos[self._chase_idx.index(i)]    # resolves before it advances
                else:
                    cell = e.position_at(self.t + 1)                   # patrol has moved by the FIRE tick
                aim = self._best_hitting_aim(cell, fire_live)
                if aim is not None:
                    macros.append((f"shoot:e{i}", self._dial_seq(self.aim, aim) + [Action.FIRE]))
        return macros

    def _fire_target_cells(self) -> set:
        """Live target cells AS ``_fire`` will see them at the FIRE tick (t+1): a patrol
        has moved to ``position_at(t+1)``; a chaser resolves before it advances; a
        switch/immobile guard is fixed. Used so a shot macro's aim hits its intended
        target first among ALL live targets on the ray."""
        cells = {s.pos for i, s in enumerate(self.level.switches)
                 if ("s", i) not in self.neutralized}
        if self.level.shoot_enemies:
            for i, e in enumerate(self.level.enemies):
                if ("e", i) in self.neutralized:
                    continue
                cells.add(self.chase_pos[self._chase_idx.index(i)] if e.is_chase
                          else e.position_at(self.t + 1))
        return cells

    def oracle_transitions(self):
        """Search transitions for grid_bfs. Non-ranged => None (default action_space
        single-steps, byte-identical). Ranged => grid moves + atomic shot MACROS
        (aim is FREE, so a shot is one FIRE tick); the visited-set carries no aim."""
        if not self._has_ranged:
            return None
        trans = [(a.value, [a]) for a in GRID_ACTIONS]
        trans.extend(self._shot_macros())
        return trans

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
        and BFS stays complete. A ranged level appends ``neutralized`` (genuine
        state, deduped) and ``aim`` (real, restorable, but EXCLUDED from dedup_key);
        non-ranged levels return the exact 13-tuple as before (byte-identical)."""
        base = (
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
        if self._has_ranged:
            return base + (self.neutralized, self.aim)
        return base

    def restore(self, snap: StateKey) -> None:
        # A restored state has no just-fired shot: `last_shot` is presentation-only and
        # rides outside the snapshot, so restoring must not resurrect a stale beam.
        self.last_shot = None
        if self._has_ranged:
            base = snap[:13]
            self.neutralized, self.aim = snap[13], snap[14]
        else:
            base = snap
        (
            self.t, self.agent, self.keys_collected, self.doors_open,
            self.pickups_collected, self.boxes, self.holding_item,
            self.item_pos, self.item_placed, self.dead, self.won, self.stage,
            self.chase_pos,
        ) = base

    def dedup_key(self) -> StateKey:
        """Canonical key for the oracle's visited-set. Folds the timestep into
        ``t mod P`` (P = lcm of PATROL periods) so the reachable-state set stays
        finite with moving enemies, while ``snapshot`` keeps the real t. When
        there are no patrol enemies (P=1) the timestep drops out entirely. For a
        ranged level the AIM vector is DROPPED (aim is freely re-dialable and only
        matters at FIRE — searched via shot-macros, not enumerated), while
        ``neutralized`` is KEPT; the aim-free state is what keeps BFS finite."""
        core = self.snapshot()
        if self._has_ranged:
            core = core[:14]                    # drop aim (index 14); keep neutralized (13)
        return (core[0] % self._P,) + core[1:]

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
                 "switch": d.switch_controlled, "open": i in self.doors_open}
                for i, d in enumerate(lv.doors)
            ],
            "buttons": [list(b) for b in lv.buttons],
            "switches": [
                {"pos": list(s.pos), "ref": s.ref, "down": ("s", i) in self.neutralized}
                for i, s in enumerate(lv.switches)
            ],
            "aim": list(self.aim),
            "aim_max": lv.aim_max if self._has_ranged else None,
            # The firing station. FIRE only connects while agent == turret, so a policy that
            # cannot see this rule will fire into the void forever — the frame draws the
            # turret, but a picture cannot explain the rule. The web UI is already handed
            # this for the same reason (server.py::_play_view); an in-process policy gets it
            # too. None <=> non-ranged.
            "turret": list(self.turret) if self.turret is not None else None,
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
            "enemies": [list(p) for i, p in enumerate(self.enemy_positions())
                        if ("e", i) not in self.neutralized],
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
        if lv.turret is not None:
            put(lv.turret, "T")                # firing station (aim-shoot)
        for bx in self.boxes:
            put(bx, "$")
        if lv.target is not None:
            put(lv.target, "=" if self._target_is_plate else "x")   # plate vs carry drop-target
        if self.item_pos is not None and not self.holding_item and not self.item_placed:
            put(self.item_pos, "i")
        for i, s in enumerate(lv.switches):
            put(s.pos, "s" if ("s", i) in self.neutralized else "S")   # S = live remote switch
        if lv.goal is not None:
            put(lv.goal, "G")
        for i, e in enumerate(self.enemy_positions()):
            if ("e", i) not in self.neutralized:                       # shot guards vanish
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
        if obj == ObjectiveType.OPEN_DOOR:
            closed = [d.pos for i, d in enumerate(self.level.doors)
                      if not d.button_controlled and i not in self.doors_open]
            if not closed:
                return None
            return min(closed, key=lambda p: abs(p[0] - self.agent[0]) + abs(p[1] - self.agent[1]))
        if obj == ObjectiveType.BOX_ON_TARGET:
            return self.level.target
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

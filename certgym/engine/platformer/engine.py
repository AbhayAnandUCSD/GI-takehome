"""The platformer engine — continuous 2D physics via pymunk.

Arcade-style control (horizontal velocity is set each frame; jump is an upward
velocity when grounded) over a fixed timestep, so the world is deterministic and
witnesses replay exactly. The action set reuses the shared enum: LEFT/RIGHT move,
UP jumps, WAIT/DOWN idle — the same controller vocabulary the agent already
speaks.

Grounded-detection uses a short downward segment query (no version-fragile
collision callbacks). Lava is a geometric death region (no physics body).
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import pymunk

from ...dsl.schema import ObjectiveType
from ..base import Engine
from ..types import Action, Event, Observation, StateKey, StepResult
from .level import PlatformerLevel, Rect

# Brings the normalized-distance potential onto the same ~[-1, 0] scale as the
# sparse goal value (=1.0), so the shaped dense gradient is a real signal rather
# than the old ~flat term (which was == step_penalty and thus invisible). With the
# default progress_weight=0.1 the per-target potential spans ~[-1, 0].
DENSE_GAIN = 10.0
# Potential cost of each still-uncollected coin beyond the current target. Kept
# above the max normalized distance (~1.42 = diagonal) so collecting a coin ALWAYS
# raises the potential (a monotonic pickup bump), even when the next coin is far.
COIN_NOTCH = 2.0


class PlatformerEngine(Engine):
    def __init__(self, level: PlatformerLevel):
        self.level = level
        self._required = (level.objective.count if level.objective.count is not None
                          else len(level.coins))
        self.doors_open: frozenset = frozenset()   # needed by _build_space
        self.keys_held: frozenset = frozenset()
        self._build_space()
        self.reset()

    # ------------------------------------------------------------------ #
    @classmethod
    def validate(cls, level: PlatformerLevel) -> List[str]:
        r: List[str] = []
        if level.world_w <= 0 or level.world_h <= 0:
            r.append("non-positive world dimensions")
        if level.horizon <= 0:
            r.append("horizon must be positive")
        ax, ay = level.agent_start
        if not (0 <= ax <= level.world_w and 0 <= ay <= level.world_h):
            r.append(f"agent_start {level.agent_start} out of world bounds")
        if not level.platforms:
            r.append("no platforms — agent would fall forever")
        if level.objective.type == ObjectiveType.COLLECT_ALL and not level.coins:
            r.append("collect_all objective but no coins")
        if level.objective.type == ObjectiveType.PICK_AND_PLACE:
            r.append("pick_and_place not supported on platformer substrate")
        return r

    @classmethod
    def instantiate(cls, level: PlatformerLevel) -> "PlatformerEngine":
        return cls(level)

    @classmethod
    def naive_policies(cls):
        """Brain-dead baselines the difficulty gate probes. The naive platformer
        strategy is 'run right and hop', so we cover hold-RIGHT plus RIGHT+jump at a
        spread of fixed rhythms. A level any of these wins is rejected as trivial."""
        def hold_right(obs):
            return Action.RIGHT

        def right_jump(period):
            def act(obs):
                return Action.UP if int(obs.get("t", 0)) % period == 0 else Action.RIGHT
            return act

        return [
            ("hold-RIGHT", hold_right),
            ("RIGHT+jump@10", right_jump(10)),
            ("RIGHT+jump@20", right_jump(20)),
            ("RIGHT+jump@35", right_jump(35)),
            ("RIGHT+jump@55", right_jump(55)),
        ]

    # ------------------------------------------------------------------ #
    def _build_space(self):
        space = pymunk.Space()
        space.gravity = (0.0, self.level.gravity)  # y grows downward (screen coords)
        for p in self.level.platforms:
            body = pymunk.Body(body_type=pymunk.Body.STATIC)
            body.position = (p.cx, p.cy)
            shape = pymunk.Poly.create_box(body, (p.w, p.h))
            shape.friction = 0.9
            space.add(body, shape)
        # closed doors are solid static bodies; opening one removes its body
        self._door_bodies = {}
        for i, dr in enumerate(self.level.doors):
            if i in self.doors_open:
                continue
            body = pymunk.Body(body_type=pymunk.Body.STATIC)
            body.position = (dr.rect.cx, dr.rect.cy)
            shape = pymunk.Poly.create_box(body, (dr.rect.w, dr.rect.h))
            shape.friction = 0.5
            space.add(body, shape)
            self._door_bodies[i] = (body, shape)
        # agent: box with infinite moment so it never tips
        abody = pymunk.Body(1.0, float("inf"))
        abody.position = self.level.agent_start
        ashape = pymunk.Poly.create_box(abody, (self.level.agent_w, self.level.agent_h))
        ashape.friction = 0.4
        space.add(abody, ashape)
        self.space = space
        self.body = abody
        self.shape = ashape

    def reset(self) -> Observation:
        self.t = 0
        self.collected: frozenset = frozenset()
        self.stomped: frozenset = frozenset()
        self.keys_held = frozenset()
        self.doors_open = frozenset()
        # Persistent space (proven deterministic): reposition the agent and re-add
        # any door bodies removed last episode, so every door is closed again — far
        # cheaper than rebuilding the whole space on each of the oracle's resets.
        self._restore_doors()
        self.body.position = self.level.agent_start
        self.body.velocity = (0.0, 0.0)
        self.dead = False
        self.won = self._goal_satisfied()
        return self.state()

    def _restore_doors(self) -> None:
        for i, dr in enumerate(self.level.doors):
            if i not in self._door_bodies:
                body = pymunk.Body(body_type=pymunk.Body.STATIC)
                body.position = (dr.rect.cx, dr.rect.cy)
                shape = pymunk.Poly.create_box(body, (dr.rect.w, dr.rect.h))
                shape.friction = 0.5
                self.space.add(body, shape)
                self._door_bodies[i] = (body, shape)

    # ------------------------------------------------------------------ #
    def action_space(self) -> List[Action]:
        return [Action.LEFT, Action.RIGHT, Action.UP, Action.WAIT]

    def _agent_rect(self) -> Rect:
        x, y = self.body.position
        return Rect(x - self.level.agent_w / 2, y - self.level.agent_h / 2,
                    self.level.agent_w, self.level.agent_h)

    def _enemy_rects(self) -> List[Rect]:
        """Live (un-stomped) enemy rects at the current timestep."""
        return [en.rect_at(self.t) for i, en in enumerate(self.level.enemies)
                if i not in self.stomped]

    def _grounded(self) -> bool:
        x, y = self.body.position
        bottom = y + self.level.agent_h / 2
        info = self.space.segment_query_first(
            (x, bottom + 1.0), (x, bottom + 6.0), 0.0, pymunk.ShapeFilter())
        return info is not None and self.body.velocity[1] > -10.0

    def _goal_satisfied(self) -> bool:
        if self.level.objective.type == ObjectiveType.COLLECT_ALL:
            return len(self.collected) >= self._required
        return self._agent_rect().intersects(self.level.goal)

    # ------------------------------------------------------------------ #
    def step(self, action: Action) -> StepResult:
        if self.is_terminal():
            return self._result(Event.WAIT, 0.0)
        self.t += 1
        vx, vy = self.body.velocity
        grounded = self._grounded()
        if action == Action.UP:
            vx = 0.0
            if grounded:
                vy = -self.level.jump_speed
        elif action == Action.LEFT:
            vx = -self.level.move_speed
        elif action == Action.RIGHT:
            vx = self.level.move_speed
        else:  # WAIT / DOWN
            vx = 0.0
        self.body.velocity = (vx, vy)

        sub = max(1, self.level.substeps)
        for _ in range(sub):
            self.space.step(self.level.dt / sub)

        event = self._post()
        reward = self.level.reward.sparse_goal_value if self.won else 0.0
        return self._result(event, reward)

    def _post(self) -> Event:
        rect = self._agent_rect()
        # fell out of the world
        if rect.y > self.level.world_h:
            self.dead = True
            return Event.DIE_HAZARD
        for lv in self.level.lava:
            if rect.intersects(lv):
                self.dead = True
                return Event.DIE_HAZARD
        event = Event.MOVE
        # springs: landing on a bounce pad (falling onto its top) launches you high.
        # Walking across it (vy ~ 0) does NOT fire — you must come DOWN onto it, so a
        # spring is a deliberate mechanic, never a freebie for a hold-RIGHT run.
        if self.body.velocity[1] > 40.0:
            for sp in self.level.springs:
                if rect.intersects(sp) and rect.y + rect.h <= sp.y + sp.h:
                    self.body.velocity = (self.body.velocity[0], -self.level.spring_speed)
                    break
        # coins
        for i, c in enumerate(self.level.coins):
            if i not in self.collected and rect.contains_point(c[0], c[1]):
                self.collected = self.collected | {i}
                event = Event.COLLECT_PICKUP
        # keys: collecting one opens every door of the matching id and removes its
        # solid body (monotonic — a door never re-closes within an episode).
        for key in self.level.keys:
            if key.key_id not in self.keys_held and rect.contains_point(key.pos[0], key.pos[1]):
                self.keys_held = self.keys_held | {key.key_id}
                event = Event.COLLECT_KEY
                for di, dr in enumerate(self.level.doors):
                    if di not in self.doors_open and dr.key_id == key.key_id:
                        self.doors_open = self.doors_open | {di}
                        if di in self._door_bodies:
                            self.space.remove(*self._door_bodies[di])
                            del self._door_bodies[di]
        # enemies (Goombas): stomping from above (falling onto the head) kills the
        # enemy and bounces you; any other contact is death. Enemy position is a pure
        # function of t, so this is deterministic and replays exactly.
        for i, en in enumerate(self.level.enemies):
            if i in self.stomped:
                continue
            er = en.rect_at(self.t)
            if not rect.intersects(er):
                continue
            if self.body.velocity[1] > 40.0 and rect.y + rect.h <= er.y + er.h * 0.6:
                self.stomped = self.stomped | {i}
                self.body.velocity = (self.body.velocity[0], -self.level.jump_speed * 0.6)
            else:
                self.dead = True
                return Event.DIE_ENEMY
        self.won = self._goal_satisfied()
        if self.won:
            event = Event.WIN
        return event

    def _result(self, event: Event, reward: float) -> StepResult:
        truncated = (self.t >= self.level.horizon) and not self.is_terminal()
        if truncated and event != Event.WIN:
            event = Event.TIMEOUT
        info = {"success": self.won, "dead": self.dead, "t": self.t,
                "dense": self._dense(reward)}
        return StepResult(self.state(), reward, self.is_terminal(), truncated, event, info)

    def is_success(self) -> bool:
        return self.won

    def is_terminal(self) -> bool:
        return self.won or self.dead

    # ------------------------------------------------------------------ #
    def snapshot(self) -> StateKey:
        x, y = self.body.position
        vx, vy = self.body.velocity
        return (self.t, float(x), float(y), float(vx), float(vy),
                self.collected, self.stomped, self.keys_held, self.doors_open,
                self.dead, self.won)

    def restore(self, snap: StateKey) -> None:
        # Restores logical state only; door solid-bodies are reconstructed via the
        # oracle's reset()+prefix-replay path (never restore), same reason pymunk
        # solver state isn't snapshot-able. The platformer oracle never calls this.
        (t, x, y, vx, vy, collected, stomped, keys_held, doors_open, dead, won) = snap
        self.t = t
        self.body.position = (x, y)
        self.body.velocity = (vx, vy)
        self.collected = collected
        self.stomped = stomped
        self.keys_held = keys_held
        self.doors_open = doors_open
        self.dead = dead
        self.won = won

    def abstract_key(self, pos_cell: float, vel_bucket: float):
        """Discretised state for the oracle's visited-set (dedups continuous space).

        Folds the timestep into ``t mod P`` (P = lcm of patrol periods) so states are
        equivalent iff every moving enemy is at the same phase — the continuous
        analogue of the grid's dedup_key fold. With no enemies P=1 and the timestep
        drops out (so WAIT-loops still dedup instead of blowing up the frontier)."""
        x, y = self.body.position
        vx, vy = self.body.velocity
        P = self.level.patrol_period_lcm()
        return (round(x / pos_cell), round(y / pos_cell),
                round(vx / vel_bucket), round(vy / vel_bucket),
                self.t % P,
                self.collected, self.stomped, self.keys_held, self.doors_open,
                self.dead, self.won, self._grounded())

    # ------------------------------------------------------------------ #
    def state(self) -> Observation:
        x, y = self.body.position
        vx, vy = self.body.velocity
        return {
            "world": [self.level.world_w, self.level.world_h],
            "agent": [round(float(x), 1), round(float(y), 1)],
            "velocity": [round(float(vx), 1), round(float(vy), 1)],
            "grounded": self._grounded(),
            "platforms": [[p.x, p.y, p.w, p.h] for p in self.level.platforms],
            "lava": [[r.x, r.y, r.w, r.h] for r in self.level.lava],
            "springs": [[s.x, s.y, s.w, s.h] for s in self.level.springs],
            "enemies": [[round(er.x, 1), round(er.y, 1), er.w, er.h] for er in self._enemy_rects()],
            "keys": [[k.pos[0], k.pos[1], k.key_id] for k in self.level.keys
                     if k.key_id not in self.keys_held],
            "doors": [[d.rect.x, d.rect.y, d.rect.w, d.rect.h] for i, d in enumerate(self.level.doors)
                      if i not in self.doors_open],
            "goal": [self.level.goal.x, self.level.goal.y, self.level.goal.w, self.level.goal.h],
            "coins": [list(c) for i, c in enumerate(self.level.coins) if i not in self.collected],
            "objective": self.level.objective.type.value,
            "t": self.t,
            "horizon": self.level.horizon,
            "legal_actions": [a.value for a in self.action_space()],
        }

    def _subgoal_point(self) -> Optional[Tuple[float, float]]:
        """The active continuous target for shaping — the *resolver*.

        reach_goal -> the goal centre; collect_all -> the nearest UNCOLLECTED coin
        (2D Euclidean); None once the objective is satisfied. This is the seam future
        mechanics extend into a dependency chain: a locked door on the path makes its
        key the active sub-goal, a spring/moving-platform becomes an intermediate
        waypoint, etc. — so the dense reward composes over mechanics instead of
        needing a per-mechanic hack."""
        if self.level.objective.type == ObjectiveType.COLLECT_ALL:
            ax, ay = self.body.position
            remaining = [c for i, c in enumerate(self.level.coins) if i not in self.collected]
            if not remaining:
                return None
            return min(remaining, key=lambda c: (c[0] - ax) ** 2 + (c[1] - ay) ** 2)
        return (self.level.goal.cx, self.level.goal.cy)

    def _dense(self, sparse: float) -> float:
        """LOGGED-ONLY shaped signal (``info['dense']``). Never read by ``agent/`` or
        ``oracle/`` and never an optimisation target — a data channel for RM training.

        A 2D potential over the active sub-goal (vertical-aware, unlike the old
        horizontal-only term), sub-goal-aware for collect_all (nearest uncollected
        coin, with each still-pending coin a notch of missing potential so a pickup
        bumps it up), scaled by DENSE_GAIN so the per-step gradient clears the
        step-penalty floor instead of being ~flat."""
        r = self.level.reward
        val = r.step_penalty
        if self.dead:
            val += r.hazard_penalty
        target = self._subgoal_point()
        if target is not None:
            ax, ay = self.body.position
            diag = math.hypot(self.level.world_w, self.level.world_h) or 1.0
            dist_norm = math.hypot(target[0] - ax, target[1] - ay) / diag  # ~[0, 1]
            remaining_beyond = 0
            if self.level.objective.type == ObjectiveType.COLLECT_ALL:
                remaining_beyond = max(0, (self._required - len(self.collected)) - 1)
            phi = -(dist_norm + remaining_beyond * COIN_NOTCH)  # 0 at goal; more negative when far/incomplete
            val += r.progress_weight * DENSE_GAIN * phi
        return val + sparse

    def render(self) -> np.ndarray:
        from .render import render_frame
        return render_frame(self)

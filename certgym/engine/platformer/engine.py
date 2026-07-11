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

from typing import List, Optional

import numpy as np
import pymunk

from ...dsl.schema import ObjectiveType
from ..base import Engine
from ..types import Action, Event, Observation, StateKey, StepResult
from .level import PlatformerLevel, Rect


class PlatformerEngine(Engine):
    def __init__(self, level: PlatformerLevel):
        self.level = level
        self._required = (level.objective.count if level.objective.count is not None
                          else len(level.coins))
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
        self.body.position = self.level.agent_start
        self.body.velocity = (0.0, 0.0)
        self.collected: frozenset = frozenset()
        self.dead = False
        self.won = self._goal_satisfied()
        return self.state()

    # ------------------------------------------------------------------ #
    def action_space(self) -> List[Action]:
        return [Action.LEFT, Action.RIGHT, Action.UP, Action.WAIT]

    def _agent_rect(self) -> Rect:
        x, y = self.body.position
        return Rect(x - self.level.agent_w / 2, y - self.level.agent_h / 2,
                    self.level.agent_w, self.level.agent_h)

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
        # coins
        for i, c in enumerate(self.level.coins):
            if i not in self.collected and rect.contains_point(c[0], c[1]):
                self.collected = self.collected | {i}
                event = Event.COLLECT_PICKUP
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
                self.collected, self.dead, self.won)

    def restore(self, snap: StateKey) -> None:
        t, x, y, vx, vy, collected, dead, won = snap
        self.t = t
        self.body.position = (x, y)
        self.body.velocity = (vx, vy)
        self.collected = collected
        self.dead = dead
        self.won = won

    def abstract_key(self, pos_cell: float, vel_bucket: float):
        """Discretised state for the oracle's visited-set (dedups continuous space)."""
        x, y = self.body.position
        vx, vy = self.body.velocity
        return (round(x / pos_cell), round(y / pos_cell),
                round(vx / vel_bucket), round(vy / vel_bucket),
                self.collected, self.dead, self.won, self._grounded())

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
            "goal": [self.level.goal.x, self.level.goal.y, self.level.goal.w, self.level.goal.h],
            "coins": [list(c) for i, c in enumerate(self.level.coins) if i not in self.collected],
            "objective": self.level.objective.type.value,
            "t": self.t,
            "horizon": self.level.horizon,
            "legal_actions": [a.value for a in self.action_space()],
        }

    def _dense(self, sparse: float) -> float:
        r = self.level.reward
        val = r.step_penalty
        if self.dead:
            val += r.hazard_penalty
        # progress toward goal (logged only)
        gx = self.level.goal.cx
        val += -r.progress_weight * abs(gx - self.body.position[0]) / max(self.level.world_w, 1) * 0.1
        return val + sparse

    def render(self) -> np.ndarray:
        from .render import render_frame
        return render_frame(self)

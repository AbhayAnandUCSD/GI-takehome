"""Twin-stick arena engine (heading Family 3): a MOBILE heading agent.

Top-down, zero-gravity, **fully analytic** (no pymunk — the determinism critic's
preference; a mobile agent is exactly where pymunk solver-state would bite, so we
avoid it). The agent has a position + an integer heading and drives with the
twin-stick controller: ``TURN_LEFT/RIGHT`` rotate the heading (mouse deltaX),
``THRUST`` moves forward, ``FIRE`` shoots a straight-line bullet along the heading.
It must NAVIGATE around cover to get line-of-sight, TURN to aim, and FIRE to destroy
the target — the "heading agent that steers AND aims" identity.

Same discipline as the rest of the substrate: ``step()`` has no RNG / wall-clock;
integer heading => exact, finite ``abstract_key``; the oracle prefix-replays from
``reset()`` (never restore); FIRE resolves within its macro so the bullet never
enters the frontier; a reactive CHASER (≤1) is genuine state threaded into the
snapshot, NEVER folded, count-capped for tractability (mirrors the grid).
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from ...dsl.schema import ObjectiveType
from ..base import Engine
from ..types import ARENA_ACTIONS, Action, Event, Observation, StateKey, StepResult
from .level import (HeadingLevel, Rect, circle_blocked, heading_dir, seg_blocked)


class ArenaEngine(Engine):
    def __init__(self, level: HeadingLevel):
        self.level = level
        self.reset()

    # ------------------------------------------------------------------ #
    @classmethod
    def validate(cls, level: HeadingLevel) -> List[str]:
        r: List[str] = []
        if level.world_w <= 0 or level.world_h <= 0:
            r.append("non-positive world dimensions")
        if level.horizon <= 0:
            r.append("horizon must be positive")
        ax, ay = level.agent_start
        if not (0 <= ax <= level.world_w and 0 <= ay <= level.world_h):
            r.append(f"agent_start {level.agent_start} out of bounds")
        if circle_blocked(ax, ay, level.agent_radius, level.obstacles):
            r.append("agent_start inside a wall")
        if level.objective.type != ObjectiveType.HIT_TARGET:
            r.append(f"arena supports hit_target (got {level.objective.type})")
        return r

    @classmethod
    def instantiate(cls, level: HeadingLevel) -> "ArenaEngine":
        return cls(level)

    @classmethod
    def naive_policies(cls):
        """Brain-dead twin-stick baselines: spin-and-fire and thrust-and-fire at a
        few rhythms. A level any of these wins is rejected as trivial (e.g. target
        already in LOS + range of a fixed spray). Actions the launcher engine can't
        read are inert there, so this list is safe to share via HeadingEngine."""
        def spin_fire(period):
            def act(obs):
                return Action.FIRE if int(obs.get("t", 0)) % period == 0 else Action.TURN_RIGHT
            return act

        def thrust_fire(period):
            def act(obs):
                return Action.FIRE if int(obs.get("t", 0)) % period == 0 else Action.THRUST
            return act

        return [
            ("spin+fire@6", spin_fire(6)),
            ("spin+fire@11", spin_fire(11)),
            ("thrust+fire@8", thrust_fire(8)),
            ("fire-at-start", lambda obs: Action.FIRE),
        ]

    # ------------------------------------------------------------------ #
    def reset(self) -> Observation:
        self.t = 0
        self.pos: Tuple[float, float] = tuple(self.level.agent_start)
        self.heading_u = int(self.level.agent_heading0_u)
        self.bullet: Optional[Tuple[float, float, float, float]] = None  # (x,y,vx,vy)
        self.hit = False           # target destroyed
        self.dead = False          # caught by the chaser
        ch = self.level.chaser
        self.chaser_pos: Optional[Tuple[float, float]] = (ch[0], ch[1]) if ch else None
        return self.state()

    def action_space(self) -> List[Action]:
        return list(ARENA_ACTIONS)

    # ------------------------------------------------------------------ #
    @property
    def won(self) -> bool:
        return self.hit

    def is_success(self) -> bool:
        return self.hit

    def is_terminal(self) -> bool:
        return self.hit or self.dead

    def _target(self) -> Rect:
        return self.level.target.rect_at(self.t)

    def step(self, action: Action) -> StepResult:
        if self.is_terminal():
            return self._result(Event.WAIT, 0.0)
        self.t += 1
        lv = self.level
        event = Event.WAIT

        if action == Action.TURN_LEFT:
            self.heading_u = (self.heading_u - lv.turn_step_u) % lv.head_units
            event = Event.MOVE
        elif action == Action.TURN_RIGHT:
            self.heading_u = (self.heading_u + lv.turn_step_u) % lv.head_units
            event = Event.MOVE
        elif action == Action.THRUST:
            dx, dy = heading_dir(lv, self.heading_u)
            nx = self.pos[0] + dx * lv.move_speed * lv.dt
            ny = self.pos[1] + dy * lv.move_speed * lv.dt
            if (0 <= nx <= lv.world_w and 0 <= ny <= lv.world_h
                    and not circle_blocked(nx, ny, lv.agent_radius, lv.obstacles)):
                self.pos = (nx, ny)
                event = Event.MOVE
            else:
                event = Event.BLOCKED
        elif action == Action.FIRE and self.bullet is None:
            dx, dy = heading_dir(lv, self.heading_u)
            bx = self.pos[0] + dx * (lv.agent_radius + 2.0)
            by = self.pos[1] + dy * (lv.agent_radius + 2.0)
            self.bullet = (bx, by, dx * lv.bullet_speed, dy * lv.bullet_speed)
            event = Event.MOVE

        self._advance_bullet()
        self._advance_chaser()

        if self.hit:
            event = Event.WIN
        elif self.dead:
            event = Event.DIE_ENEMY
        reward = lv.reward.sparse_goal_value if self.hit else 0.0
        return self._result(event, reward)

    def _advance_bullet(self) -> None:
        if self.bullet is None:
            return
        lv = self.level
        sub = max(1, lv.substeps)
        dt = lv.dt / sub
        bx, by, bvx, bvy = self.bullet
        tgt = self._target()
        from .level import _seg_rect_hit
        for _ in range(sub):
            ox, oy = bx, by
            bx += bvx * dt
            by += bvy * dt
            if _seg_rect_hit(ox, oy, bx, by, tgt):
                self.hit = True
                self.bullet = None
                return
            if seg_blocked(ox, oy, bx, by, lv.obstacles) or not (0 <= bx <= lv.world_w and 0 <= by <= lv.world_h):
                self.bullet = None          # hit cover / left the arena -> spent, may re-fire
                return
        self.bullet = (bx, by, bvx, bvy)

    def _advance_chaser(self) -> None:
        """Memoryless deterministic pursuit (mirrors the grid chaser): step toward
        the agent's CURRENT position when within aggro AND line-of-sight is clear;
        blocked by walls; NO RNG. Catch = death. Its position is genuine state."""
        if self.chaser_pos is None:
            return
        lv = self.level
        _, _, aggro, speed = lv.chaser
        cx, cy = self.chaser_pos
        ax, ay = self.pos
        d = math.hypot(ax - cx, ay - cy)
        if d <= lv.agent_radius + 8.0:
            self.dead = True
            return
        if d <= aggro and not seg_blocked(cx, cy, ax, ay, lv.obstacles):
            ux, uy = (ax - cx) / d, (ay - cy) / d
            nx, ny = cx + ux * speed * lv.dt, cy + uy * speed * lv.dt
            if not circle_blocked(nx, ny, 10.0, lv.obstacles):
                self.chaser_pos = (nx, ny)
                if math.hypot(ax - nx, ay - ny) <= lv.agent_radius + 8.0:
                    self.dead = True

    def _result(self, event: Event, reward: float) -> StepResult:
        truncated = (self.t >= self.level.horizon) and not self.is_terminal()
        if truncated and event != Event.WIN:
            event = Event.TIMEOUT
        info = {"success": self.hit, "dead": self.dead, "t": self.t, "dense": 0.0}
        return StepResult(self.state(), reward, self.is_terminal(), truncated, event, info)

    # ------------------------------------------------------------------ #
    def snapshot(self) -> StateKey:
        return (self.t, float(self.pos[0]), float(self.pos[1]), int(self.heading_u),
                self.bullet, self.hit, self.dead, self.chaser_pos)

    def restore(self, snap: StateKey) -> None:
        (t, px, py, hu, bullet, hit, dead, chaser) = snap
        self.t, self.pos, self.heading_u = t, (px, py), hu
        self.bullet, self.hit, self.dead, self.chaser_pos = bullet, hit, dead, chaser

    def abstract_key(self, pos_cell: float, vel_bucket: float):
        """Visited key: agent cell + integer heading + destroyed + CHASER cell
        (reactive => threaded, NEVER folded) + t mod P for a time-deterministic
        MOVING target (mover_period_lcm; P=1 for a static target so t drops out).
        Bullet is None at every macro boundary (FIRE resolves within its macro)."""
        ch = None
        if self.chaser_pos is not None:
            ch = (round(self.chaser_pos[0] / pos_cell), round(self.chaser_pos[1] / pos_cell))
        P = self.level.mover_period_lcm()
        return (round(self.pos[0] / pos_cell), round(self.pos[1] / pos_cell),
                int(self.heading_u), self.hit, self.dead, ch, self.t % P)

    # ------------------------------------------------------------------ #
    def state(self) -> Observation:
        lv = self.level
        tr = self._target()
        dx, dy = heading_dir(lv, self.heading_u)
        return {
            "substrate": "heading",
            "world_plane": "topdown_arena",
            "world": [lv.world_w, lv.world_h],
            "agent": [round(self.pos[0], 1), round(self.pos[1], 1)],
            "heading_u": self.heading_u,
            "heading_deg": round(math.degrees(math.atan2(-dy, dx)), 1),
            "heading_vec": [round(dx, 3), round(dy, 3)],
            "target": [round(tr.x, 1), round(tr.y, 1), tr.w, tr.h],
            "target_destroyed": self.hit,
            "obstacles": [[o.x, o.y, o.w, o.h] for o in lv.obstacles],
            "bullet": ([round(v, 1) for v in self.bullet] if self.bullet is not None else None),
            "enemies": ([[round(self.chaser_pos[0], 1), round(self.chaser_pos[1], 1), "chase"]]
                        if self.chaser_pos is not None else []),
            "objective": lv.objective.type.value,
            "t": self.t,
            "horizon": lv.horizon,
            "legal_actions": [a.value for a in self.action_space()],
        }

    def render(self) -> np.ndarray:
        from .render import render_frame
        return render_frame(self)

"""The `heading` engine — Family 1: stationary side-view aim-launch.

Fully **analytic** (no pymunk): the agent is a fixed launcher that only aims and
fires, so there is no solver state and a fresh replay is trivially bit-identical to
the oracle's reused engine. The controller is the shared ``Action`` enum's heading
verbs — ``AIM_LEFT/RIGHT/UP/DOWN`` nudge a 2D integer aim vector (maps to mouse
deltaX/deltaY), ``FIRE`` launches, ``WAIT`` idles.

Determinism rules honoured exactly (see CLAUDE.md): ``step()`` draws NO randomness
and reads NO wall-clock; the projectile is integrated via the shared
``step_projectile`` primitive so engine replay == generator prediction;
``reset()`` scrubs every mutable field; the oracle never calls ``restore()``.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from ...dsl.schema import ObjectiveType
from ..base import Engine
from ..types import Action, Event, HEADING_ACTIONS, Observation, StateKey, StepResult
from .level import HeadingLevel, Rect, launch_velocity, step_projectile

_AIM = {
    Action.AIM_LEFT: (-1, 0),
    Action.AIM_RIGHT: (1, 0),
    Action.AIM_UP: (0, -1),      # y grows downward => "up" is -y
    Action.AIM_DOWN: (0, 1),
}


class HeadingEngine(Engine):
    def __init__(self, level: HeadingLevel):
        self.level = level
        self.reset()

    # ------------------------------------------------------------------ #
    @classmethod
    def validate(cls, level: HeadingLevel) -> List[str]:
        if level.world_plane == "topdown_arena":
            from .arena import ArenaEngine
            return ArenaEngine.validate(level)
        r: List[str] = []
        if level.world_w <= 0 or level.world_h <= 0:
            r.append("non-positive world dimensions")
        if level.horizon <= 0:
            r.append("horizon must be positive")
        lx, ly = level.launcher
        if not (0 <= lx <= level.world_w and 0 <= ly <= level.world_h):
            r.append(f"launcher {level.launcher} out of world bounds")
        tr = level.target.rect
        if tr.w <= 0 or tr.h <= 0:
            r.append("target has non-positive size")
        if level.objective.type not in (ObjectiveType.HIT_TARGET, ObjectiveType.LAND_IN_ZONE):
            r.append(f"heading supports hit_target/land_in_zone (got {level.objective.type})")
        if level.aim_max_u < 1:
            r.append("aim_max_u must be >= 1")
        return r

    @classmethod
    def instantiate(cls, level: HeadingLevel):
        if level.world_plane == "topdown_arena":
            from .arena import ArenaEngine
            return ArenaEngine(level)
        return cls(level)

    @classmethod
    def naive_policies(cls):
        """Brain-dead baselines the difficulty gate probes. If ANY trivially wins,
        certify rejects the level. Returns BOTH the aim-launch baselines and the
        twin-stick arena baselines: each engine treats actions from the other family
        as no-ops, so the combined list is safe whichever world_plane instantiate()
        dispatched to (naive_policies has no level to branch on)."""
        def fire_now(obs):
            return Action.FIRE

        def sweep_fire(nudge, k):
            def act(obs):
                return nudge if int(obs.get("t", 0)) < k else Action.FIRE
            return act

        # The FULL +-1..4 nudge ladder in every aim direction (not just the +-4
        # endpoints): a target hittable by a fixed k-nudge-then-fire from the default
        # aim is trivial, so the gate must probe every rung.
        launch = [("fire-default-aim", fire_now)]
        for nud in (Action.AIM_UP, Action.AIM_DOWN, Action.AIM_LEFT, Action.AIM_RIGHT):
            for k in (1, 2, 3, 4):
                launch.append((f"{nud.value}{k}+fire", sweep_fire(nud, k)))
        from .arena import ArenaEngine
        return launch + ArenaEngine.naive_policies()

    # ------------------------------------------------------------------ #
    def reset(self) -> Observation:
        self.t = 0
        self.aim: Tuple[int, int] = tuple(self.level.aim0)  # (ax_u, ay_u)
        self.fired = False
        self.proj: Optional[Tuple[float, float, float, float, float, float]] = None  # (px,py,vx,vy,pz,vz)
        self._fire_t = 0
        self._flight = 0
        self.won = False
        self.spent = False   # single-shot fired and resolved without a win (terminal loss)
        return self.state()

    def action_space(self) -> List[Action]:
        return list(HEADING_ACTIONS)

    # ------------------------------------------------------------------ #
    def _clamp_aim(self, ax: int, ay: int) -> Tuple[int, int]:
        axm, axM, aym, ayM = self.level.aim_bounds()
        return (min(max(ax, axm), axM), min(max(ay, aym), ayM))

    def step(self, action: Action) -> StepResult:
        if self.is_terminal():
            return self._result(Event.WAIT, 0.0)
        self.t += 1
        event = Event.WAIT

        if not self.fired:
            if action in _AIM:
                dx, dy = _AIM[action]
                self.aim = self._clamp_aim(self.aim[0] + dx, self.aim[1] + dy)
                event = Event.MOVE
            elif action == Action.FIRE:
                lx, ly = self.level.launcher
                vx, vy, vz = launch_velocity(self.level, self.aim[0], self.aim[1])
                self.proj = (lx, ly, vx, vy, 0.0, vz)
                self.fired = True
                self._fire_t = self.t
                self._flight = 0
                event = Event.MOVE
        elif self.proj is not None:
            # advance the in-flight projectile ONE tick (all substeps), at the
            # flight-relative time fire_t + flight_frame (matches simulate_shot).
            px, py, vx, vy, pz, vz = self.proj
            npx, npy, nvx, nvy, npz, nvz, outcome = step_projectile(
                px, py, vx, vy, pz, vz, self.level, self._fire_t + self._flight)
            self._flight += 1
            self.proj = (npx, npy, nvx, nvy, npz, nvz)
            if outcome == "hit":
                self.proj = None
                self.won = True
                event = Event.WIN
            elif outcome == "miss":
                self.proj = None
                self.spent = True
                event = Event.BLOCKED
            else:
                event = Event.MOVE

        reward = self.level.reward.sparse_goal_value if self.won else 0.0
        return self._result(event, reward)

    def _result(self, event: Event, reward: float) -> StepResult:
        truncated = (self.t >= self.level.horizon) and not self.is_terminal()
        if truncated and event != Event.WIN:
            event = Event.TIMEOUT
        info = {"success": self.won, "dead": self.spent, "t": self.t,
                "dense": self._dense(reward)}
        return StepResult(self.state(), reward, self.is_terminal(), truncated, event, info)

    def is_success(self) -> bool:
        return self.won

    def is_terminal(self) -> bool:
        return self.won or self.spent

    # ------------------------------------------------------------------ #
    def snapshot(self) -> StateKey:
        return (self.t, int(self.aim[0]), int(self.aim[1]), self.fired,
                self._fire_t, self._flight, self.proj, self.won, self.spent)

    def restore(self, snap: StateKey) -> None:
        # Logical + analytic state only (there is no solver state for the analytic
        # slice). The oracle NEVER calls this — it prefix-replays from reset().
        (t, ax, ay, fired, fire_t, flight, proj, won, spent) = snap
        self.t = t
        self.aim = (ax, ay)
        self.fired = fired
        self._fire_t = fire_t
        self._flight = flight
        self.proj = proj
        self.won = won
        self.spent = spent

    def abstract_key(self, pos_cell: float, vel_bucket: float):
        """Visited-set key. Aim units are already integer + exact, so no bucketing.
        Time folds via ``t mod P`` (P = mover-period lcm, =1 for a static target so
        t drops out). At every FIRE-macro boundary the projectile is resolved
        (proj=None), so it never inflates the frontier."""
        P = self.level.mover_period_lcm()
        proj_key = None
        if self.proj is not None:
            px, py, vx, vy, pz, vz = self.proj
            proj_key = (round(px / pos_cell), round(py / pos_cell),
                        round(vx / vel_bucket), round(vy / vel_bucket), round(pz / pos_cell))
        return (int(self.aim[0]), int(self.aim[1]), self.fired,
                self.won, self.spent, self.t % P, proj_key)

    # ------------------------------------------------------------------ #
    def _aim_deg_power(self) -> Tuple[float, float]:
        vx, vy, vz = launch_velocity(self.level, self.aim[0], self.aim[1])
        deg = math.degrees(math.atan2(-vy, vx))     # 0 = right, +90 = up
        power = math.hypot(vx, vy)
        return round(deg, 1), round(power, 1)

    def state(self) -> Observation:
        tr = self.level.target.rect_at(self.t)
        aim_deg, power = self._aim_deg_power()
        power_max = self.level.aim_max_u * self.level.aim_unit
        return {
            "substrate": "heading",
            "world": [self.level.world_w, self.level.world_h],
            "world_plane": self.level.world_plane,
            "launcher": [self.level.launcher[0], self.level.launcher[1]],
            "aim": [int(self.aim[0]), int(self.aim[1])],
            "aim_deg": aim_deg,
            "aim_unit": round(self.level.aim_unit, 3),
            "aim_max_u": self.level.aim_max_u,
            "power": power,
            "power_max": round(power_max, 1),
            "fired": self.fired,
            "projectile": ([round(v, 1) for v in self.proj] if self.proj is not None else None),
            "target": [round(tr.x, 1), round(tr.y, 1), tr.w, tr.h],
            "target_moving": self.level.target.is_moving,
            "obstacles": [[o.x, o.y, o.w, o.h] for o in self.level.obstacles],
            "gravity": self.level.gravity,
            "wind": self.level.wind,
            "objective": self.level.objective.type.value,
            "t": self.t,
            "horizon": self.level.horizon,
            "legal_actions": [a.value for a in self.action_space()],
        }

    def _dense(self, sparse: float) -> float:
        """LOGGED-ONLY shaped signal (``info['dense']``). Never read by agent/ or
        oracle/. A crude aim/flight potential: closeness of the projectile (or the
        aim ray) to the target centre."""
        r = self.level.reward
        val = r.step_penalty
        if self.spent and not self.won:
            val += r.hazard_penalty
        tr = self.level.target.rect_at(self.t)
        diag = math.hypot(self.level.world_w, self.level.world_h) or 1.0
        if self.proj is not None:
            px, py = self.proj[0], self.proj[1]
        else:
            px, py = self.level.launcher
        dist_norm = math.hypot(tr.cx - px, tr.cy - py) / diag
        val += r.progress_weight * (-(dist_norm))
        return val + sparse

    def render(self) -> np.ndarray:
        from .render import render_frame
        return render_frame(self)

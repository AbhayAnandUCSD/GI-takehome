"""Concrete `heading` level (continuous, in pixels) — the aim/launch substrate.

The heading agent has a stored 2D **aim vector** (integer units, so state is exact
and the visited-set is finite) and launches a projectile that flies under gravity +
wind. Family 1 (this slice) is a *stationary side-view launcher*: the agent only
aims and fires, so the whole world is **fully analytic** — no pymunk, no solver
state — which makes the oracle's reused engine byte-identical to a fresh replay.

The projectile integrator lives here as a **pure module-level primitive**
(``step_projectile`` / ``simulate_shot``) so the ENGINE (tick-by-tick) and the
GENERATOR (hittable-by-construction check) share one code path and cannot diverge.
Determinism: integer aim units, fixed dt/substeps, no RNG, no wall-clock.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ...dsl.schema import ObjectiveSpec, ObjectiveType, RewardSpec

FPos = Tuple[float, float]


@dataclass(frozen=True)
class Rect:
    x: float  # left
    y: float  # top
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    def intersects(self, other: "Rect") -> bool:
        return not (self.x + self.w <= other.x or other.x + other.w <= self.x
                    or self.y + self.h <= other.y or other.y + other.h <= self.y)

    def contains_point(self, px: float, py: float) -> bool:
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h


def _lcm(a: int, b: int) -> int:
    from math import gcd
    return a * b // gcd(a, b) if a and b else max(a, b, 1)


@dataclass(frozen=True)
class Target:
    """The thing a projectile must strike. For the slice ``motion='static'``; a
    time-deterministic ``patrol`` (a pure function of ``t``, folded via
    ``mover_period_lcm``) is the Phase-2 'lead the target' variant."""
    rect: Rect
    motion: str = "static"          # static | patrol
    x0: float = 0.0                 # patrol endpoints (centre x); motion='patrol'
    x1: float = 0.0
    period: int = 80
    offset: int = 0

    def rect_at(self, t: int) -> "Rect":
        if self.motion != "patrol":
            return self.rect
        p = max(2, self.period)
        phase = ((t + self.offset) % p) / p
        tri = 2.0 * phase if phase < 0.5 else 2.0 * (1.0 - phase)   # 0 -> 1 -> 0
        cx = self.x0 + (self.x1 - self.x0) * tri
        return Rect(cx - self.rect.w / 2, self.rect.y, self.rect.w, self.rect.h)

    @property
    def is_moving(self) -> bool:
        return self.motion == "patrol"

    @property
    def period_or_zero(self) -> int:
        return self.period if self.is_moving else 0


@dataclass(frozen=True)
class HeadingLevel:
    world_w: float
    world_h: float
    launcher: FPos                     # muzzle origin (fixed pedestal for the slice)
    target: Target
    obstacles: Tuple[Rect, ...] = ()   # solid cover: a projectile that hits one misses
    ground_y: float = 0.0              # side-view floor; a projectile below it misses (0 => world_h)
    world_plane: str = "sideview"
    gravity: float = 900.0             # px/s^2, downward (y grows down)
    wind: float = 0.0                  # signed constant horizontal accel on the projectile
    objective: ObjectiveSpec = field(default_factory=lambda: ObjectiveSpec(ObjectiveType.HIT_TARGET))
    stages: Tuple[Tuple[ObjectiveSpec, ...], ...] = ()
    reward: RewardSpec = field(default_factory=RewardSpec)
    horizon: int = 300
    seed: int = 0

    # --- fixed control/physics constants (=> deterministic, replayable) ------
    aim_max_u: int = 12                # aim vector component bound (integer units)
    aim_unit: float = 60.0             # px/s per aim unit  (power_max ~= aim_max_u * aim_unit)
    aim0: Tuple[int, int] = (6, -6)    # default/initial aim (forward + up)
    proj_radius: float = 6.0
    flight_cap: int = 240              # max flight frames before a shot is declared a miss
    dt: float = 1.0 / 50.0
    substeps: int = 2

    def floor_y(self) -> float:
        return self.ground_y if self.ground_y > 0 else self.world_h

    def resolved_stages(self) -> Tuple[Tuple[ObjectiveSpec, ...], ...]:
        return self.stages if self.stages else ((self.objective,),)

    def mover_period_lcm(self) -> int:
        """P for the oracle's t-mod-P fold: lcm of TIME-DETERMINISTIC mover periods
        (a patrolling target), EXCLUDING agent-reactive movers (none yet). Returns 1
        when nothing moves, so t drops out of the visited key. Mirrors the grid /
        platformer ``patrol_period_lcm`` discipline."""
        p = 1
        if self.target.is_moving:
            p = _lcm(p, self.target.period)
        return p

    def aim_bounds(self) -> Tuple[int, int, int, int]:
        """(ax_min, ax_max, ay_min, ay_max) for the aim vector — the launch envelope.
        Forward (+x) only; up (-y) to slightly down. This IS the oracle's aim grid."""
        m = self.aim_max_u
        return (1, m, -m, 2)


# --------------------------------------------------------------------------- #
# Pure analytic projectile primitive — SHARED by engine (tick) and generator  #
# (hittable-by-construction). One code path => engine replay and generator     #
# prediction cannot disagree.                                                  #
# --------------------------------------------------------------------------- #
def _seg_rect_hit(x0: float, y0: float, x1: float, y1: float, r: Rect) -> bool:
    """Does the swept segment (x0,y0)->(x1,y1) touch rect ``r``? Liang-Barsky
    clip; also true if an endpoint is inside (covers the zero-length case)."""
    if r.contains_point(x0, y0) or r.contains_point(x1, y1):
        return True
    dx, dy = x1 - x0, y1 - y0
    p = (-dx, dx, -dy, dy)
    q = (x0 - r.x, (r.x + r.w) - x0, y0 - r.y, (r.y + r.h) - y0)
    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q):
        if pi == 0:
            if qi < 0:
                return False           # parallel and outside this slab
        else:
            t = qi / pi
            if pi < 0:
                u1 = max(u1, t)
            else:
                u2 = min(u2, t)
    return u1 <= u2


def step_projectile(px: float, py: float, vx: float, vy: float,
                    level: HeadingLevel, t: int) -> Tuple[float, float, float, float, str]:
    """Advance a projectile ONE engine tick (all substeps). Returns
    (px, py, vx, vy, outcome) where outcome is 'hit' | 'miss' | 'fly'. The target
    is evaluated at time ``t`` (matters only for a moving target). Swept collision
    each substep => no tunnelling through thin targets at high speed."""
    sub = max(1, level.substeps)
    dt = level.dt / sub
    tgt = level.target.rect_at(t)
    floor_y = level.floor_y()
    for _ in range(sub):
        ox, oy = px, py
        vx += level.wind * dt
        vy += level.gravity * dt
        px += vx * dt
        py += vy * dt
        if _seg_rect_hit(ox, oy, px, py, tgt):
            return px, py, vx, vy, "hit"
        for ob in level.obstacles:
            if _seg_rect_hit(ox, oy, px, py, ob):
                return px, py, vx, vy, "miss"
        if py >= floor_y or px < 0 or px > level.world_w or py < -level.world_h:
            return px, py, vx, vy, "miss"
    return px, py, vx, vy, "fly"


def launch_velocity(level: HeadingLevel, ax_u: int, ay_u: int) -> Tuple[float, float]:
    return (ax_u * level.aim_unit, ay_u * level.aim_unit)


def simulate_shot(level: HeadingLevel, ax_u: int, ay_u: int,
                  fire_t: int = 0) -> Tuple[bool, List[FPos]]:
    """Fire from the launcher at aim (ax_u, ay_u) and simulate the WHOLE flight
    analytically. Returns (hit, path). Byte-identical to the engine because it
    calls the same ``step_projectile`` primitive. Used by the generator to place
    a target that is provably hittable ON THE DISCRETE AIM GRID (not merely in
    continuous space) and not hittable by the default aim."""
    px, py = level.launcher
    vx, vy = launch_velocity(level, ax_u, ay_u)
    path: List[FPos] = [(px, py)]
    for f in range(level.flight_cap):
        px, py, vx, vy, outcome = step_projectile(px, py, vx, vy, level, fire_t + f)
        path.append((px, py))
        if outcome == "hit":
            return True, path
        if outcome == "miss":
            return False, path
    return False, path


def any_aim_hits(level: HeadingLevel, fire_t: int = 0) -> Optional[Tuple[int, int]]:
    """The first discrete aim (scanned deterministically) that hits, or None. This
    is the generator's hittable-by-construction oracle-consistent check."""
    ax_min, ax_max, ay_min, ay_max = level.aim_bounds()
    for ay in range(ay_min, ay_max + 1):
        for ax in range(ax_min, ax_max + 1):
            hit, _ = simulate_shot(level, ax, ay, fire_t)
            if hit:
                return (ax, ay)
    return None

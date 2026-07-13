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

    projectile_mode: str = "ballistic"  # ballistic (side-view arc) | lofted (top-down fake-z)
    loft_k: float = 0.62               # lofted: vz launched = loft_k * |ground velocity|

    # --- twin-stick arena (Family 3: mobile steer-navigate + fire) -----------
    agent_start: FPos = (0.0, 0.0)     # arena: mobile agent start
    agent_heading0_u: int = 0          # arena: initial heading (integer units)
    head_units: int = 24               # arena: heading resolution (24 => 15 deg steps)
    turn_step_u: int = 1               # arena: heading units per TURN action
    move_speed: float = 190.0          # arena: THRUST speed (px/s)
    bullet_speed: float = 900.0        # arena: straight-fire bullet speed (px/s)
    agent_radius: float = 11.0
    chaser: Optional[Tuple[float, float, float, float]] = None  # (x0,y0,aggro,speed) reactive, <=1

    # --- fixed control/physics constants (=> deterministic, replayable) ------
    aim_max_u: int = 12                # aim vector component bound (integer units)
    aim_unit: float = 60.0             # px/s per aim unit  (power_max ~= aim_max_u * aim_unit)
    aim0: Tuple[int, int] = (6, -6)    # default/initial aim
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
        """(ax_min, ax_max, ay_min, ay_max) for the aim vector — the launch envelope
        and the oracle's aim grid. Side-view (ballistic): forward (+x) + up (-y).
        Top-down (lofted): forward (+x) + symmetric lateral (±y) — deltaX = forward
        reach, deltaY = lateral aim, both landing on a 2D field."""
        m = self.aim_max_u
        if self.projectile_mode == "lofted":
            return (1, m, -m, m)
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


Proj = Tuple[float, float, float, float, float, float]  # (px, py, vx, vy, pz, vz)


def launch_velocity(level: HeadingLevel, ax_u: int, ay_u: int) -> Tuple[float, float, float]:
    """(vx, vy, vz). Ballistic (side-view): vx=horizontal, vy=vertical (down +),
    vz unused. Lofted (top-down): vx/vy are the 2D GROUND velocity and vz is the
    launch height-velocity, scaled with throw power (longer throws hang longer)."""
    import math
    vx, vy = ax_u * level.aim_unit, ay_u * level.aim_unit
    if level.projectile_mode == "lofted":
        return (vx, vy, level.loft_k * math.hypot(vx, vy))
    return (vx, vy, 0.0)


def _loft_substep(px, py, vx, vy, pz, vz, level, dt):
    """One fake-z substep (top-down ground motion + a vertical z-arc). The SINGLE
    integration used by both ``step_projectile`` (lofted) and ``landing_point`` so
    they can never diverge."""
    vx += level.wind * dt
    px += vx * dt
    py += vy * dt
    vz -= level.gravity * dt
    pz += vz * dt
    return px, py, vx, vy, pz, vz


def step_projectile(px: float, py: float, vx: float, vy: float, pz: float, vz: float,
                    level: HeadingLevel, t: int) -> Tuple[float, float, float, float, float, float, str]:
    """Advance a projectile ONE engine tick (all substeps). Returns the new 6-state
    + outcome ('hit' | 'miss' | 'fly'). Swept collision each substep => no tunnelling.
    Two modes: ballistic (side-view arc, gravity on vy, hit the target rect, miss on
    floor/obstacle/bounds) and lofted (top-down: constant ground velocity + a fake-z
    arc that flies OVER obstacles and resolves ONLY when it lands, z<=0)."""
    sub = max(1, level.substeps)
    dt = level.dt / sub
    tgt = level.target.rect_at(t)
    if level.projectile_mode == "lofted":
        for _ in range(sub):
            px, py, vx, vy, pz, vz = _loft_substep(px, py, vx, vy, pz, vz, level, dt)
            if pz <= 0.0 and vz < 0.0:                 # landed
                if tgt.contains_point(px, py):
                    return px, py, vx, vy, pz, vz, "hit"
                return px, py, vx, vy, pz, vz, "miss"
            if px < 0 or px > level.world_w or py < 0 or py > level.world_h:
                return px, py, vx, vy, pz, vz, "miss"
        return px, py, vx, vy, pz, vz, "fly"
    # ballistic (side-view)
    floor_y = level.floor_y()
    for _ in range(sub):
        ox, oy = px, py
        vx += level.wind * dt
        vy += level.gravity * dt
        px += vx * dt
        py += vy * dt
        if _seg_rect_hit(ox, oy, px, py, tgt):
            return px, py, vx, vy, pz, vz, "hit"
        for ob in level.obstacles:
            if _seg_rect_hit(ox, oy, px, py, ob):
                return px, py, vx, vy, pz, vz, "miss"
        if py >= floor_y or px < 0 or px > level.world_w or py < -level.world_h:
            return px, py, vx, vy, pz, vz, "miss"
    return px, py, vx, vy, pz, vz, "fly"


def simulate_shot(level: HeadingLevel, ax_u: int, ay_u: int,
                  fire_t: int = 0) -> Tuple[bool, List[FPos]]:
    """Fire at aim (ax_u, ay_u) and simulate the WHOLE flight analytically. Returns
    (hit, ground-path). Byte-identical to the engine (same ``step_projectile``), so
    the generator's hittable-by-construction check can't diverge from replay."""
    px, py = level.launcher
    vx, vy, vz = launch_velocity(level, ax_u, ay_u)
    pz = 0.0
    path: List[FPos] = [(px, py)]
    for f in range(level.flight_cap):
        px, py, vx, vy, pz, vz, outcome = step_projectile(px, py, vx, vy, pz, vz, level, fire_t + f)
        path.append((px, py))
        if outcome == "hit":
            return True, path
        if outcome == "miss":
            return False, path
    return False, path


def any_aim_hits(level: HeadingLevel, fire_t: int = 0) -> Optional[Tuple[int, int]]:
    """The first discrete aim (scanned deterministically) that hits at ``fire_t``,
    or None. The generator's hittable-by-construction oracle-consistent check."""
    ax_min, ax_max, ay_min, ay_max = level.aim_bounds()
    for ay in range(ay_min, ay_max + 1):
        for ax in range(ax_min, ax_max + 1):
            hit, _ = simulate_shot(level, ax, ay, fire_t)
            if hit:
                return (ax, ay)
    return None


# --------------------------------------------------------------------------- #
# Twin-stick arena geometry helpers (Family 3) — shared by engine, oracle, render #
# --------------------------------------------------------------------------- #
def heading_dir(level: HeadingLevel, heading_u: int) -> FPos:
    """Unit direction for an integer heading (0 => +x). y grows downward."""
    import math
    th = (heading_u % level.head_units) / level.head_units * 2.0 * math.pi
    return (math.cos(th), math.sin(th))


def circle_blocked(cx: float, cy: float, r: float, obstacles) -> bool:
    """Does circle (cx,cy,r) overlap any obstacle rect? (agent-wall collision)."""
    for o in obstacles:
        nx = min(max(cx, o.x), o.x + o.w)
        ny = min(max(cy, o.y), o.y + o.h)
        if (cx - nx) ** 2 + (cy - ny) ** 2 <= r * r:
            return True
    return False


def seg_blocked(x0: float, y0: float, x1: float, y1: float, obstacles) -> bool:
    """Is the segment blocked by any obstacle? (bullet path / line-of-sight)."""
    return any(_seg_rect_hit(x0, y0, x1, y1, o) for o in obstacles)


def landing_point(level: HeadingLevel, ax_u: int, ay_u: int, fire_t: int = 0):
    """For a LOFTED (top-down) throw: the ground (x,y) where it lands (z<=0),
    ignoring the target — used by the generator to place a reachable zone. Uses the
    same per-substep integration as ``step_projectile``'s lofted branch."""
    px, py = level.launcher
    vx, vy, vz = launch_velocity(level, ax_u, ay_u)
    pz = 0.0
    sub = max(1, level.substeps)
    dt = level.dt / sub
    for _ in range(level.flight_cap * sub):
        px, py, vx, vy, pz, vz = _loft_substep(px, py, vx, vy, pz, vz, level, dt)
        if pz <= 0.0 and vz < 0.0:
            return (px, py)
        if px < 0 or px > level.world_w or py < 0 or py > level.world_h:
            return None
    return None


def find_hitting_shot(level: HeadingLevel):
    """First (ax, ay, fire_t) whose flight hits, scanning the aim grid across ALL
    fire-time phases [0, P) (P = mover-period lcm). For a static target P=1 so this
    reduces to a fire_t=0 aim scan. This is the generator's hittability check for a
    MOVING target (a timed 'lead the target' shot must exist)."""
    ax_min, ax_max, ay_min, ay_max = level.aim_bounds()
    P = level.mover_period_lcm()
    for ft in range(P):
        for ay in range(ay_min, ay_max + 1):
            for ax in range(ax_min, ax_max + 1):
                if simulate_shot(level, ax, ay, ft)[0]:
                    return (ax, ay, ft)
    return None

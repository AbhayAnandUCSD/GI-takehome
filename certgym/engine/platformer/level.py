"""Concrete platformer level (continuous, in pixels).

The platformer's analogue of the grid ``Level``. Geometry is continuous, so the
oracle can't enumerate states — it must forward-simulate. Physics parameters live
here so a witness is reproducible: same level + same inputs => same trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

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
class PatrolEnemy:
    """A Goomba: patrols horizontally between x0 and x1 on a triangle wave with an
    integer frame ``period`` — a PURE function of t (the continuous analogue of the
    grid's patrol Enemy), so the world stays deterministic and witnesses replay.
    Stomp it from above to kill it; touch it from the side/below and you die."""
    x0: float           # patrol endpoints (centre x)
    x1: float
    y: float            # centre y (rides on a platform surface)
    w: float = 24.0
    h: float = 24.0
    period: int = 80    # frames for one full there-and-back cycle
    offset: int = 0

    def center_at(self, t: int) -> FPos:
        p = max(2, self.period)
        phase = ((t + self.offset) % p) / p
        tri = 2.0 * phase if phase < 0.5 else 2.0 * (1.0 - phase)   # 0 -> 1 -> 0
        return (self.x0 + (self.x1 - self.x0) * tri, self.y)

    def rect_at(self, t: int) -> "Rect":
        cx, cy = self.center_at(t)
        return Rect(cx - self.w / 2, cy - self.h / 2, self.w, self.h)


@dataclass(frozen=True)
class PlatformerKey:
    """A pickup that opens every door of the matching ``key_id`` on contact."""
    pos: FPos
    key_id: int = 0


@dataclass(frozen=True)
class PlatformerDoor:
    """A solid gate. Blocks passage until a key of ``key_id`` is collected, then it
    is removed and the way is open. Monotonic — a door never re-closes."""
    rect: Rect
    key_id: int = 0


@dataclass(frozen=True)
class PlatformerLevel:
    world_w: float
    world_h: float
    agent_start: FPos
    goal: Rect
    platforms: Tuple[Rect, ...] = ()   # solid ground / ledges
    lava: Tuple[Rect, ...] = ()        # deadly regions (no physics body; region check)
    coins: Tuple[FPos, ...] = ()       # collectibles
    springs: Tuple[Rect, ...] = ()     # bounce pads: landing on one launches you high
    enemies: Tuple[PatrolEnemy, ...] = ()   # patrolling Goombas: stomp from above, else deadly
    keys: Tuple[PlatformerKey, ...] = ()    # pickups that open matching doors
    doors: Tuple[PlatformerDoor, ...] = ()  # solid gates, opened by the matching key
    objective: ObjectiveSpec = field(default_factory=lambda: ObjectiveSpec(ObjectiveType.REACH_GOAL))
    reward: RewardSpec = field(default_factory=RewardSpec)
    horizon: int = 600
    seed: int = 0

    # physics (fixed => deterministic, replayable witnesses)
    gravity: float = 1600.0
    move_speed: float = 220.0
    jump_speed: float = 560.0
    spring_speed: float = 900.0   # launch velocity off a bounce pad (>> jump_speed)
    agent_w: float = 22.0
    agent_h: float = 30.0
    dt: float = 1.0 / 50.0
    substeps: int = 2

    def max_jump_run(self) -> float:
        """Approx horizontal distance clearable in one jump (for the generator)."""
        t_air = 2.0 * self.jump_speed / self.gravity
        return self.move_speed * t_air

    def max_jump_height(self) -> float:
        return (self.jump_speed ** 2) / (2.0 * self.gravity)

    def max_spring_height(self) -> float:
        """Approx height gained from a bounce pad (for the generator to place a
        coin reachable ONLY via a spring — above a jump, within a bounce)."""
        return (self.spring_speed ** 2) / (2.0 * self.gravity)

    def patrol_period_lcm(self) -> int:
        """P = lcm of enemy patrol periods, for the oracle's t-mod-P dedup fold.
        Returns 1 with no enemies (then the timestep drops out of the visited key)."""
        p = 1
        for e in self.enemies:
            p = _lcm(p, e.period)
        return p


# --------------------------------------------------------------------------- #
# Physics dungeon — a chain of platformer rooms (the PHYSICS_DUNGEON level)     #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PhysicsRoomLink:
    """A doorway: when the agent's rect intersects ``from_region`` in room
    ``from_room``, it warps to ``to_entry`` in room ``to_room``. Velocity is zeroed
    on entry (a deliberate, replay-safe hand-off — you don't fly blind into the next
    screen). Bidirectional passages are two links."""
    from_room: int
    from_region: Rect
    to_room: int
    to_entry: FPos


@dataclass(frozen=True)
class PhysicsDungeon:
    """A screen-per-room platformer world: a tuple of ``PlatformerLevel`` rooms
    joined by ``PhysicsRoomLink`` doorways. Only the goal room carries the real
    goal. Flows through the substrate-agnostic pipeline like any concrete level
    (duck-typed: exposes ``horizon`` and ``resolved_stages``)."""
    rooms: Tuple[PlatformerLevel, ...]
    links: Tuple[PhysicsRoomLink, ...]
    start_room: int = 0
    goal_room: int = 0
    world_w: float = 0.0
    world_h: float = 0.0
    horizon: int = 1200
    seed: int = 0

    def resolved_stages(self):
        """One pseudo-stage per room, so the degeneracy floor scales with dungeon
        length (a physics dungeon can't ship on a witness that skips rooms)."""
        leaf = (ObjectiveSpec(ObjectiveType.REACH_GOAL),)
        return tuple(leaf for _ in self.rooms)

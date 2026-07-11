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


@dataclass(frozen=True)
class PlatformerLevel:
    world_w: float
    world_h: float
    agent_start: FPos
    goal: Rect
    platforms: Tuple[Rect, ...] = ()   # solid ground / ledges
    lava: Tuple[Rect, ...] = ()        # deadly regions (no physics body; region check)
    coins: Tuple[FPos, ...] = ()       # collectibles
    objective: ObjectiveSpec = field(default_factory=lambda: ObjectiveSpec(ObjectiveType.REACH_GOAL))
    reward: RewardSpec = field(default_factory=RewardSpec)
    horizon: int = 600
    seed: int = 0

    # physics (fixed => deterministic, replayable witnesses)
    gravity: float = 1600.0
    move_speed: float = 220.0
    jump_speed: float = 560.0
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

"""Map a substrate to its oracle. Keeps the certify pipeline oracle-agnostic."""

from __future__ import annotations

from ..dsl.schema import Substrate
from .base import Oracle


def oracle_for(substrate: Substrate) -> Oracle:
    if substrate == Substrate.GRID:
        from .grid_bfs import GridBFSOracle
        return GridBFSOracle()
    if substrate == Substrate.PLATFORMER:
        from .platformer_search import PlatformerSearchOracle
        return PlatformerSearchOracle()
    if substrate == Substrate.DUNGEON:
        from .dungeon_search import DungeonBFSOracle
        return DungeonBFSOracle()
    if substrate == Substrate.PHYSICS_DUNGEON:
        from .physics_dungeon_search import PhysicsDungeonOracle
        return PhysicsDungeonOracle()
    raise ValueError(f"no oracle for substrate {substrate}")

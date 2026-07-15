"""Map a substrate to its oracle. Keeps the certify pipeline oracle-agnostic."""

from __future__ import annotations

from ..dsl.schema import Substrate
from .base import Oracle


def oracle_for(substrate: Substrate) -> Oracle:
    if substrate == Substrate.GRID:
        from .grid_bfs import GridBFSOracle
        return GridBFSOracle()
    raise ValueError(f"no oracle for substrate {substrate}")

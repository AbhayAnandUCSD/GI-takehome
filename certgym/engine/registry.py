"""Map a substrate to its Engine class. The one place substrates are enumerated."""

from __future__ import annotations

from typing import Type

from ..dsl.schema import Substrate
from .base import Engine


def engine_for(substrate: Substrate) -> Type[Engine]:
    if substrate == Substrate.GRID:
        from .grid.engine import GridEngine
        return GridEngine
    if substrate == Substrate.PLATFORMER:
        from .platformer.engine import PlatformerEngine
        return PlatformerEngine
    if substrate == Substrate.HEADING:
        from .heading.engine import HeadingEngine
        return HeadingEngine
    raise ValueError(f"unknown substrate: {substrate}")

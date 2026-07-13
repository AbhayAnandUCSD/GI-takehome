"""Substrate-dispatched materialisation: EnvSpec -> concrete level.

One entry point so the generate/repair loop is substrate-agnostic; each substrate
supplies its own procedural composer.
"""

from __future__ import annotations

from ..dsl.schema import EnvSpec, Substrate


def materialize(spec: EnvSpec):
    if spec.substrate == Substrate.GRID:
        from .grid.generators import materialize as m
    elif spec.substrate == Substrate.PLATFORMER:
        from .platformer.generators import materialize as m
    elif spec.substrate == Substrate.DUNGEON:
        from .dungeon.generators import materialize as m
    elif spec.substrate == Substrate.PHYSICS_DUNGEON:
        from .dungeon.physics_generators import materialize as m
    else:
        raise ValueError(f"no composer for substrate {spec.substrate}")
    return m(spec)

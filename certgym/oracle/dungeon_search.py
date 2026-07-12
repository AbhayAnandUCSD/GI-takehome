"""Complete BFS oracle for the DUNGEON substrate.

The ``DungeonEngine`` implements the same ``Engine`` ABC as the grid engine
(``reset/snapshot/restore/dedup_key/step/is_success`` + ``level.horizon``), and
``GridBFSOracle.solve`` is written purely against that ABC — so certifying a whole
dungeon is the *identical* complete breadth-first search, reused verbatim. The
composite ``dedup_key`` (active room + each room's folded key) keeps the reachable
state set finite, so this can still prove UNSOLVABLE, not just SOLVABLE.
"""

from __future__ import annotations

from .grid_bfs import GridBFSOracle


class DungeonBFSOracle(GridBFSOracle):
    complete = True

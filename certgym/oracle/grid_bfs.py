"""Complete BFS oracle for the grid substrate.

Breadth-first search over the engine's snapshot graph. Because the grid state
space is finite (position x inventory x doors x pickups x boxes x t-mod-P), BFS
is *complete*: if the frontier empties without reaching the goal, the env is
provably UNSOLVABLE within the horizon. BFS also yields the shortest witness,
which gives clean short demo GIFs and a meaningful triviality check.

Search is driven through the engine (reset/snapshot/restore/step), so the witness
is guaranteed replayable on the exact dynamics the agent will face.
"""

from __future__ import annotations

from collections import deque

from ..config import SearchBudget
from ..engine.base import Engine
from ..engine.types import Action
from .base import Oracle
from .result import OracleResult, OracleStatus


class GridBFSOracle(Oracle):
    complete = True

    def solve(self, engine: Engine, budget: SearchBudget) -> OracleResult:
        engine.reset()
        if engine.is_success():
            return OracleResult(OracleStatus.SOLVABLE, witness=[], expanded=0, depth=0,
                                complete=True, notes="already solved at t=0")

        depth_cap = min(engine.level.horizon, budget.max_depth)
        actions = engine.action_space()

        # visited/parent are keyed by the FOLDED dedup key (finite state set);
        # snap_of holds the FAITHFUL snapshot (real t) used to restore & search.
        start_key = engine.dedup_key()
        visited = {start_key}
        parent = {start_key: (None, None)}   # dedup_key -> (parent_key, action)
        snap_of = {start_key: engine.snapshot()}
        frontier = deque([(start_key, 0)])
        expanded = 0

        while frontier:
            key, depth = frontier.popleft()
            if depth >= depth_cap:
                continue
            expanded += 1
            if expanded > budget.max_expansions:
                return OracleResult(OracleStatus.UNKNOWN, expanded=expanded, complete=True,
                                    notes=f"expansion budget {budget.max_expansions} exhausted")
            snap = snap_of[key]
            for a in actions:
                engine.restore(snap)
                sr = engine.step(a)
                if sr.terminated and not sr.success:
                    continue  # walked into death — a dead end, do not expand
                nkey = engine.dedup_key()
                if nkey in visited:
                    continue
                visited.add(nkey)
                parent[nkey] = (key, a)
                if sr.success:
                    return self._witness(parent, nkey, expanded)
                snap_of[nkey] = engine.snapshot()
                frontier.append((nkey, depth + 1))

        return OracleResult(OracleStatus.UNSOLVABLE, expanded=expanded, complete=True,
                            notes="reachable state set exhausted within horizon")

    @staticmethod
    def _witness(parent, goal_snap, expanded) -> OracleResult:
        actions = []
        cur = goal_snap
        while True:
            prev, act = parent[cur]
            if prev is None:
                break
            actions.append(act)
            cur = prev
        actions.reverse()
        return OracleResult(OracleStatus.SOLVABLE, witness=actions, expanded=expanded,
                            depth=len(actions), complete=True,
                            notes=f"shortest solution: {len(actions)} steps")

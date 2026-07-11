"""Witness-based forward-simulation oracle for the platformer substrate.

A* over *macro-actions* (hold a control for k frames), where the transition is
literally stepping the pymunk engine — so any plan the search finds is executable
on the exact dynamics the agent faces.

Determinism note: pymunk's internal solver state is not fully captured by
position+velocity, so restoring a snapshot mid-search would diverge from a clean
replay. We therefore expand a node by RE-SIMULATING its action prefix from
``reset()`` (never restore). This makes the search transition byte-identical to
witness replay, so every witness we return is guaranteed to reproduce. The cost
is O(prefix length) per expansion, which a strong goal-directed heuristic keeps
small on these left-to-right levels.

POSITIVE-ONLY: returns SOLVABLE with a replayable per-frame witness, or UNKNOWN.
It NEVER returns UNSOLVABLE — hence the reported solvable-rate is a lower bound.
"""

from __future__ import annotations

import heapq
from typing import List

from ..config import SearchBudget
from ..engine.types import Action
from .base import Oracle
from .result import OracleResult, OracleStatus


def _macros(k: int):
    rest = max(0, k - 1)
    return [
        [Action.WAIT] * k,
        [Action.LEFT] * k,
        [Action.RIGHT] * k,
        [Action.UP] + [Action.WAIT] * rest,
        [Action.UP] + [Action.LEFT] * rest,
        [Action.UP] + [Action.RIGHT] * rest,
    ]


class PlatformerSearchOracle(Oracle):
    complete = False  # witness-based: proves SOLVABLE, never UNSOLVABLE

    def solve(self, engine, budget: SearchBudget) -> OracleResult:
        macros = _macros(budget.macro_frames)
        goal_x = engine.level.goal.cx
        px_per_frame = max(engine.level.move_speed * engine.level.dt, 1e-6)
        horizon = engine.level.horizon

        def heuristic() -> float:  # engine must be at the state being evaluated
            return abs(goal_x - engine.body.position[0]) / px_per_frame

        def replay(prefix: List[Action]):
            engine.reset()
            for a in prefix:
                engine.step(a)

        engine.reset()
        if engine.is_success():
            return OracleResult(OracleStatus.SOLVABLE, witness=[], expanded=0, notes="already at goal")
        start_key = engine.abstract_key(budget.pos_cell, budget.vel_bucket)

        prefixes: List[List[Action]] = [[]]     # node index -> action prefix from start
        visited = {start_key}
        counter = 0
        pq = [(heuristic(), 0, 0)]
        expanded = 0

        while pq:
            _, _, ni = heapq.heappop(pq)
            prefix = prefixes[ni]
            expanded += 1
            if expanded > budget.max_expansions:
                return OracleResult(OracleStatus.UNKNOWN, expanded=expanded,
                                    notes=f"expansion budget {budget.max_expansions} exhausted")
            if len(prefix) >= horizon:
                continue

            for seq in macros:
                replay(prefix)                  # re-simulate to this node (no restore)
                applied: List[Action] = []
                won = died = False
                for a in seq:
                    sr = engine.step(a)
                    applied.append(a)
                    if sr.terminated:
                        won, died = sr.success, not sr.success
                        break
                if died:
                    continue
                if won:
                    witness = prefix + applied
                    return OracleResult(OracleStatus.SOLVABLE, witness=witness, expanded=expanded,
                                        depth=len(witness), notes=f"witness {len(witness)} frames")
                key = engine.abstract_key(budget.pos_cell, budget.vel_bucket)
                if key in visited:
                    continue
                visited.add(key)
                counter += 1
                child = prefix + applied
                prefixes.append(child)
                f = len(child) + 2.0 * heuristic()  # weighted A*: fast, witness need not be optimal
                heapq.heappush(pq, (f, counter, len(prefixes) - 1))

        return OracleResult(OracleStatus.UNKNOWN, expanded=expanded,
                            notes="frontier exhausted without a witness (NOT a proof of unsolvability)")

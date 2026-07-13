"""Witness-based forward-simulation oracle for the `heading` substrate (Family 1:
stationary aim-launch).

Same skeleton as the platformer oracle (``platformer_search.py``): weighted A*,
node expansion by RE-SIMULATING the action prefix from ``reset()`` (never
``restore()``), an ``abstract_key`` visited-set, escalating budgets, and it is
POSITIVE-ONLY — SOLVABLE (with a replayable per-frame witness) or UNKNOWN, NEVER
UNSOLVABLE (a hit that lies *between* representable aim units is UNKNOWN, an honest
lower bound).

The frontier explores AIM states (the agent nudges its 2D integer aim vector). At
each aim node the oracle tries a single FIRE-to-resolution macro ([FIRE] + WAITs
until the projectile hits or misses); a hit returns the witness, a miss is a
dead-end (never a search node). So the projectile flight never enters the frontier
and the visited set is just the tiny aim grid.
"""

from __future__ import annotations

import dataclasses
import heapq
import math
from typing import List

from ..config import SearchBudget
from ..engine.types import Action
from .base import Oracle
from .result import OracleResult, OracleStatus

_AIM_MACROS = [
    [Action.AIM_LEFT],
    [Action.AIM_RIGHT],
    [Action.AIM_UP],
    [Action.AIM_DOWN],
    [Action.WAIT],        # advance time WITHOUT firing: lets the search time the
                          # shot to a MOVING target's phase. For a static target
                          # P=1, so t%P is constant and WAIT-states dedup instantly.
]


class HeadingSearchOracle(Oracle):
    complete = False  # witness-based: proves SOLVABLE, never UNSOLVABLE

    def solve(self, engine, budget: SearchBudget) -> OracleResult:
        factors = budget.escalation or (1,)
        result = OracleResult(OracleStatus.UNKNOWN, notes="no attempt")
        for factor in factors:
            b = budget if factor == 1 else dataclasses.replace(
                budget, max_expansions=budget.max_expansions * factor)
            result = self._solve_once(engine, b)
            if result.status == OracleStatus.SOLVABLE:
                return result
        return result

    def _launch_setup(self, engine, budget):
        """Family 1/2 (aim-launch): aim-nudge macros + FIRE-to-resolution, guided by
        a 'point at the target' heuristic in aim-unit space."""
        lv = engine.level
        macros = _AIM_MACROS + [[Action.FIRE] + [Action.WAIT] * (lv.flight_cap + 2)]
        lx, ly = lv.launcher
        tx, ty = lv.target.rect.cx, lv.target.rect.cy
        span = math.hypot(tx - lx, ty - ly) or 1.0
        des_ax = max(1.0, (tx - lx) / span * lv.aim_max_u)
        des_ay = (ty - ly) / span * lv.aim_max_u

        def heuristic() -> float:
            ax, ay = engine.aim
            return 0.5 * (abs(ax - des_ax) + abs(ay - des_ay))
        return macros, heuristic

    def _arena_setup(self, engine, budget):
        """Family 3 (twin-stick): turn/thrust/wait nav macros + a FIRE-to-resolution
        straight shot, guided by distance-to-target (get close => usually LOS)."""
        lv = engine.level
        k = budget.macro_frames
        bullet_cap = int(math.hypot(lv.world_w, lv.world_h) / max(1.0, lv.bullet_speed * lv.dt)) + 4
        macros = [
            [Action.TURN_LEFT] * k, [Action.TURN_RIGHT] * k, [Action.THRUST] * k,
            [Action.WAIT],
            [Action.FIRE] + [Action.WAIT] * bullet_cap,
        ]
        px_per_frame = max(lv.move_speed * lv.dt, 1e-6)

        def heuristic() -> float:
            ax, ay = engine.pos
            tr = engine._target()
            return math.hypot(tr.cx - ax, tr.cy - ay) / px_per_frame
        return macros, heuristic

    def _solve_once(self, engine, budget: SearchBudget) -> OracleResult:
        lv = engine.level
        if getattr(lv, "world_plane", "") == "topdown_arena":
            macros, heuristic = self._arena_setup(engine, budget)
        else:
            macros, heuristic = self._launch_setup(engine, budget)

        def replay(prefix: List[Action]):
            engine.reset()
            for a in prefix:
                engine.step(a)

        engine.reset()
        if engine.is_success():
            return OracleResult(OracleStatus.SOLVABLE, witness=[], expanded=0, notes="already solved")
        start_key = engine.abstract_key(budget.pos_cell, budget.vel_bucket)

        prefixes: List[List[Action]] = [[]]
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
            if len(prefix) >= lv.horizon:
                continue

            for seq in macros:
                replay(prefix)                   # re-simulate to this node (no restore)
                applied: List[Action] = []
                won = died = False
                for a in seq:
                    sr = engine.step(a)
                    applied.append(a)
                    if sr.terminated:
                        won, died = sr.success, not sr.success
                        break
                    if sr.truncated:
                        # hit the horizon without resolving (e.g. a shot still in
                        # flight at t>=horizon) -> a dead-end, NOT a win. This keeps
                        # every witness <= horizon so it replays within the horizon.
                        died = True
                        break
                if won:
                    witness = prefix + applied
                    return OracleResult(OracleStatus.SOLVABLE, witness=witness, expanded=expanded,
                                        depth=len(witness), notes=f"witness {len(witness)} frames")
                if died:
                    continue                     # a missed shot is a dead-end, not a node
                key = engine.abstract_key(budget.pos_cell, budget.vel_bucket)
                if key in visited:
                    continue
                visited.add(key)
                counter += 1
                child = prefix + applied
                prefixes.append(child)
                f = len(child) + 2.0 * heuristic()
                heapq.heappush(pq, (f, counter, len(prefixes) - 1))

        return OracleResult(OracleStatus.UNKNOWN, expanded=expanded,
                            notes="frontier exhausted without a witness (NOT a proof of unsolvability)")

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

import heapq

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

        # The HORIZON (a tick bound) is enforced by sr.truncated below; depth_cap is
        # only a transition-count safety. They differ now that a transition can cost
        # 0 ticks (a FREE aim nudge) or 2 (a mud step), so folding horizon into the
        # depth cap would wrongly starve searches that dial the aim.
        depth_cap = budget.max_depth
        # Each transition is a (label, [Action,...]) SEQUENCE. Non-ranged engines
        # return None from oracle_transitions() => we use the classic single-verb
        # action_space. Ranged engines return grid moves + shot MACROS, so aim is
        # resolved analytically and never enters the state.
        default_trans = [(a.value, [a]) for a in engine.action_space()]

        # UNIFORM-COST search ordered by real TICKS (t), not transition count. Almost
        # every transition costs 1 tick, so this is byte-identical to the old BFS on
        # 1-tick levels (ticks == depth). But a shot MACRO and a mud step cost several
        # ticks per transition, and dedup_key folds t -> t mod P — so ordering by ticks
        # and keeping only the MIN-tick arrival per dedup key is what keeps
        # SOLVABLE/UNSOLVABLE honest against the horizon (a transition-shortest path can
        # be tick-longer and would otherwise dedup a lower-tick path away).
        start_key = engine.dedup_key()
        start_t = engine.snapshot()[0]
        finalized = set()                        # dedup keys already expanded (at min tick)
        best_t = {start_key: start_t}
        parent = {start_key: (None, None)}       # dedup_key -> (parent_key, action_seq)
        snap_of = {start_key: engine.snapshot()}
        counter = 0
        frontier = [(start_t, 0, start_key, 0)]  # (real_t, tiebreak, key, depth)
        expanded = 0

        while frontier:
            _t, _, key, depth = heapq.heappop(frontier)
            if key in finalized:
                continue                         # a cheaper (fewer-tick) arrival won
            finalized.add(key)
            if depth >= depth_cap:
                continue
            expanded += 1
            if expanded > budget.max_expansions:
                return OracleResult(OracleStatus.UNKNOWN, expanded=expanded, complete=True,
                                    notes=f"expansion budget {budget.max_expansions} exhausted")
            snap = snap_of[key]
            engine.restore(snap)
            trans = engine.oracle_transitions() if hasattr(engine, "oracle_transitions") else None
            if trans is None:
                trans = default_trans
            for _label, seq in trans:
                engine.restore(snap)
                sr = None
                used = seq
                for j, a in enumerate(seq):
                    sr = engine.step(a)
                    if sr.terminated:
                        used = seq[:j + 1]
                        break
                if sr is None or (sr.terminated and not sr.success):
                    continue  # empty seq / walked (or dialed) into death — dead end
                if sr.truncated:
                    continue  # ran past the horizon in TICKS — a dead end
                nkey = engine.dedup_key()
                n_t = engine.snapshot()[0]
                if nkey in finalized or best_t.get(nkey, 1 << 62) <= n_t:
                    continue  # already expanded, or no tick improvement over a queued path
                best_t[nkey] = n_t
                parent[nkey] = (key, used)
                if sr.success:
                    return self._witness(parent, nkey, expanded)
                snap_of[nkey] = engine.snapshot()
                counter += 1
                heapq.heappush(frontier, (n_t, counter, nkey, depth + 1))

        return OracleResult(OracleStatus.UNSOLVABLE, expanded=expanded, complete=True,
                            notes="reachable state set exhausted within horizon")

    @staticmethod
    def _witness(parent, goal_key, expanded) -> OracleResult:
        seqs = []
        cur = goal_key
        while True:
            prev, seq = parent[cur]
            if prev is None:
                break
            seqs.append(seq)
            cur = prev
        seqs.reverse()
        actions = [a for seq in seqs for a in seq]
        return OracleResult(OracleStatus.SOLVABLE, witness=actions, expanded=expanded,
                            depth=len(actions), complete=True,
                            notes=f"shortest solution: {len(actions)} steps")

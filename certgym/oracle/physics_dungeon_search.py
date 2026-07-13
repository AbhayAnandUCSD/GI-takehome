"""Positive-only staged oracle for the PHYSICS_DUNGEON substrate.

The platformer can't be searched by ``restore`` (pymunk solver state isn't
snapshot-able), so certification is forward-simulation only. A *full* composite
prefix-replay search would re-simulate the whole multi-room prefix at every node
and blow up on the harder rooms.

Key structural fact we exploit instead: the doorway hand-off **zeroes velocity and
spawns the agent at the target room's own ``agent_start``** — which is byte-identical
to that room's fresh ``reset()``. So each room can be solved INDEPENDENTLY with the
existing single-room ``PlatformerSearchOracle`` (reaching the room's goal, which for
an intermediate room IS its exit doorway), and the per-room witnesses concatenate
into one cross-room witness that replays exactly on the composite engine.

POSITIVE-ONLY: SOLVABLE with a replayable witness, or UNKNOWN (if any room isn't
independently solved within budget) — never UNSOLVABLE. Honest lower bound.

Limitation (v1): a room must be solvable from its own entry with the inventory it
starts with — i.e. self-contained rooms (what the generator emits). A door whose key
lives in an *earlier* room isn't handled here (that needs the full composite search);
the generator never produces one.
"""

from __future__ import annotations

import dataclasses
from typing import List

from ..config import SearchBudget
from .base import Oracle
from .result import OracleResult, OracleStatus

# Per-room search cap. Solvable rooms need only a few hundred expansions, so a modest
# cap (no ×16 escalation) keeps the ship-rate while making a hard/unsolvable room fail
# FAST — otherwise one unsolvable room escalates to millions of prefix-replays and the
# whole dungeon (× the repair retries) grinds for minutes.
_ROOM_MAX_EXPANSIONS = 1500
_ROOM_ESCALATION = (1,)
# Per-room search DEPTH cap. Rooms carry the whole-dungeon horizon (so the composite
# never truncates mid-room), but a single room only needs ~one screen's worth of
# frames — searching to the full dungeon horizon explodes the sub-search.
_ROOM_HORIZON = 500


class PhysicsDungeonOracle(Oracle):
    complete = False  # witness-based: proves SOLVABLE, never UNSOLVABLE

    def solve(self, engine, budget: SearchBudget) -> OracleResult:
        from ..engine.platformer.engine import PlatformerEngine
        from .platformer_search import PlatformerSearchOracle

        dungeon = engine.level
        order = self._forward_order(dungeon)
        sub = PlatformerSearchOracle()
        room_budget = dataclasses.replace(
            budget,
            max_expansions=min(budget.max_expansions, _ROOM_MAX_EXPANSIONS),
            escalation=_ROOM_ESCALATION,
        )

        # 1) solve each room independently (fast — self-contained rooms).
        subwits = {}
        total_expanded = 0
        for room_idx in order:
            room_level = dataclasses.replace(
                dungeon.rooms[room_idx],
                horizon=min(dungeon.rooms[room_idx].horizon, _ROOM_HORIZON))
            res = sub.solve(PlatformerEngine.instantiate(room_level), room_budget)
            total_expanded += res.expanded
            if res.status != OracleStatus.SOLVABLE or res.witness is None:
                return OracleResult(
                    OracleStatus.UNKNOWN, expanded=total_expanded,
                    notes=f"room {room_idx} not solved within budget ({res.notes})")
            subwits[room_idx] = res.witness

        # 2) ASSEMBLE on the real composite engine, cutting each room's actions at the
        #    doorway. This trims the persistent-space trailing no-op (a fresh replay
        #    wins a step earlier), so the final witness is a valid composite replay.
        engine.reset()
        final: List = []
        for k, room_idx in enumerate(order):
            is_last = k == len(order) - 1
            transitioned = False
            for a in subwits[room_idx]:
                sr = engine.step(a)
                final.append(a)
                if sr.terminated:
                    if sr.success:
                        return OracleResult(
                            OracleStatus.SOLVABLE, witness=final, expanded=total_expanded,
                            depth=len(final),
                            notes=f"staged witness {len(final)} frames over {len(order)} rooms")
                    return OracleResult(OracleStatus.UNKNOWN, expanded=total_expanded,
                                        notes=f"assembled witness died in room {room_idx}")
                if engine.active != room_idx:
                    transitioned = True
                    break
            if not is_last and not transitioned:
                return OracleResult(
                    OracleStatus.UNKNOWN, expanded=total_expanded,
                    notes=f"room {room_idx} sub-witness did not reach the doorway on the composite")

        return OracleResult(OracleStatus.UNKNOWN, expanded=total_expanded,
                            notes="assembled witness did not reach the goal")

    @staticmethod
    def _forward_order(dungeon) -> List[int]:
        """Rooms in traversal order. For the forward-linear generator this is simply
        start..goal; falls back to the natural room order otherwise."""
        s, g = dungeon.start_room, dungeon.goal_room
        if s <= g:
            return list(range(s, g + 1))
        return list(range(len(dungeon.rooms)))

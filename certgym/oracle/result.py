"""The oracle's verdict.

Crucially there are three statuses, not two. A *complete* oracle (grid BFS) can
return SOLVABLE or UNSOLVABLE. A *witness-based* oracle (a positive-only forward-sim)
can only ever return SOLVABLE (it holds a replayable trajectory) or UNKNOWN (it
did not find one within budget) — it NEVER claims UNSOLVABLE. That asymmetry is
why our reported solvable-rate is an honest lower bound: we only ship envs we can
positively certify.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from ..engine.types import Action


class OracleStatus(str, Enum):
    SOLVABLE = "solvable"        # a witness trajectory exists (attached)
    UNSOLVABLE = "unsolvable"    # provably no solution (complete oracles only)
    UNKNOWN = "unknown"          # no witness found within budget (never == unsolvable)


@dataclass
class OracleResult:
    status: OracleStatus
    witness: Optional[List[Action]] = None   # replayable plan when SOLVABLE
    expanded: int = 0                        # nodes expanded (search effort)
    depth: int = 0                           # witness length
    complete: bool = False                   # True only if the oracle is exhaustive
    notes: str = ""

    @property
    def solvable(self) -> bool:
        return self.status == OracleStatus.SOLVABLE

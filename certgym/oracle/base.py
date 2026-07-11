"""The Oracle plug-point.

One interface; swap the solver per substrate. An oracle proves solvability
*independently of the LLM agent* (it is a planner, not the policy) — that
independence is what lets the pipeline disambiguate "env is broken" from
"agent is bad".
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..config import SearchBudget
from ..engine.base import Engine
from .result import OracleResult


class Oracle(ABC):
    #: True if this oracle can prove UNSOLVABLE (exhaustive), not just SOLVABLE.
    complete: bool = False

    @abstractmethod
    def solve(self, engine: Engine, budget: SearchBudget) -> OracleResult:
        """Search for a witness trajectory that satisfies the goal predicate.

        Must drive ``engine`` via reset/snapshot/restore/step so that any returned
        witness is guaranteed replayable on the same dynamics the agent faces.
        """

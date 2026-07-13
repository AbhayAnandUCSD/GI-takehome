"""The Engine abstraction — the substrate boundary.

Both the oracle and the agent see the world *only* through this interface, so a
new substrate (grid, platformer, ...) plugs in without touching the certify
pipeline, the agent, or the recorder. The oracle searches by driving the very
same ``step`` the agent uses (via ``snapshot``/``restore``), which is what makes
every oracle witness guaranteed-executable.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, List, Tuple

import numpy as np

from ..dsl.schema import Level
from .types import Action, Observation, StateKey, StepResult


class Engine(ABC):
    level: Level

    @classmethod
    def validate(cls, level) -> List[str]:
        """Static structural invariants for this substrate (the 'static' gate
        stage). Returns a list of machine-readable failure reasons ([] = valid).
        Overridden per substrate so certify() stays substrate-agnostic."""
        return []

    @classmethod
    def naive_policies(cls) -> List[Tuple[str, Callable[[Observation], Action]]]:
        """Dumb baseline controllers for the difficulty gate (`degeneracy_naive`).

        Each is ``(name, act)`` with ``act(obs) -> Action`` a stateless policy. If
        ANY of them trivially wins a level, certify() rejects it as too easy — so a
        shipped env provably requires more than a brain-dead strategy. Default is
        empty: a substrate that returns none opts out and the stage is a no-op, so
        existing substrates are unaffected."""
        return []

    @classmethod
    @abstractmethod
    def instantiate(cls, level: Level) -> "Engine":
        """Build a runnable engine from a concrete Level. Raises on a malformed
        level (this is gate part 1: 'instantiates')."""

    @abstractmethod
    def reset(self) -> Observation:
        """Reset to the initial state and return the first observation."""

    @abstractmethod
    def step(self, action: Action) -> StepResult:
        """Advance one step under ``action``."""

    @abstractmethod
    def state(self) -> Observation:
        """The structured (JSON-able) observation the agent plays off of."""

    @abstractmethod
    def render(self) -> np.ndarray:
        """Render the current state to an (H, W, 3) uint8 frame. Always available
        (frames are the reward-model-bridge artifact)."""

    @abstractmethod
    def action_space(self) -> List[Action]:
        """Legal actions from the current state."""

    @abstractmethod
    def snapshot(self) -> StateKey:
        """A hashable, fully-restorable snapshot (visited-set key AND restore
        token for the oracle's search)."""

    @abstractmethod
    def restore(self, snap: StateKey) -> None:
        """Restore engine to a previously-snapshotted state."""

    @abstractmethod
    def is_success(self) -> bool:
        """Does the *current* state satisfy the goal predicate?"""

    @abstractmethod
    def is_terminal(self) -> bool:
        """Is the current state terminal (win or death)?"""

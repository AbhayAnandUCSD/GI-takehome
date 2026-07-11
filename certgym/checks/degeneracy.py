"""Degeneracy / reward-hacking guards.

An env can be schema-valid, instantiable and solvable yet still useless to train
on: already solved at t=0, solvable in a trivial step or two, or set up so the
sparse reward can be farmed without doing the task. Our sparse-only canonical
reward is un-farmable by construction (it fires *only* on the goal predicate and
ends the episode), so the remaining degeneracy checks are about triviality.
"""

from __future__ import annotations

from ..engine.base import Engine


def already_solved(engine: Engine) -> bool:
    """Goal predicate already true in the initial state."""
    engine.reset()
    return engine.is_success()


def is_trivial(witness_len: int, min_len: int) -> bool:
    """Oracle's shortest solution is shorter than the minimum interesting length."""
    return witness_len < min_len

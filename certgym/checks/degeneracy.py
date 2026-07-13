"""Degeneracy / reward-hacking guards.

An env can be schema-valid, instantiable and solvable yet still useless to train
on: already solved at t=0, solvable in a trivial step or two, or set up so the
sparse reward can be farmed without doing the task. Our sparse-only canonical
reward is un-farmable by construction (it fires *only* on the goal predicate and
ends the episode), so the remaining degeneracy checks are about triviality.
"""

from __future__ import annotations

from typing import Optional, Type

from ..engine.base import Engine


def already_solved(engine: Engine) -> bool:
    """Goal predicate already true in the initial state."""
    engine.reset()
    return engine.is_success()


def is_trivial(witness_len: int, min_len: int) -> bool:
    """Oracle's shortest solution is shorter than the minimum interesting length."""
    return witness_len < min_len


def naive_solvable(engine_cls: Type[Engine], level) -> Optional[str]:
    """Difficulty gate: run each brain-dead baseline the engine exposes on a FRESH
    engine; if any reaches a winning terminal within the horizon, the level is
    trivially solvable. Returns the reason for the first policy that wins, else None.

    Substrate-agnostic and one-sided-safe: an engine with no ``naive_policies()`` is
    never trivial here (the stage is a no-op), and a level is rejected only when a
    dumb policy *demonstrably* wins it — never on suspicion — so a genuinely hard
    level is never falsely rejected."""
    policies = engine_cls.naive_policies()
    if not policies:
        return None
    horizon = int(getattr(level, "horizon", 0) or 0)
    cap = horizon if horizon > 0 else 10_000
    for name, act in policies:
        eng = engine_cls.instantiate(level)
        obs = eng.reset()
        for step in range(1, cap + 1):
            sr = eng.step(act(obs))
            obs = sr.obs
            if sr.terminated:
                if sr.success:
                    return f"trivial: naive policy '{name}' wins in {step} steps"
                break            # died — this baseline fails, try the next
            if sr.truncated:
                break            # ran out of horizon — fails
    return None

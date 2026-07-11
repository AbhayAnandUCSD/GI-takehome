"""Deterministic replay recorder.

Given an engine class, a concrete Level, and a list of actions (typically an
oracle witness or an agent rollout), re-drive the engine step-by-step and capture
the full (frame, state, event, reward, dense, action) tuple stream. This is the
reward-model-bridge artifact: aligned pixels + structured state + machine-readable
events, produced off the *same* dynamics the agent/oracle saw.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Type

import numpy as np

from ..dsl.schema import Level, Substrate
from ..engine.base import Engine
from ..engine.registry import engine_for
from ..engine.types import Action


@dataclass
class Trajectory:
    frames: List[np.ndarray] = field(default_factory=list)
    states: List[dict] = field(default_factory=list)
    events: List[str] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    dense: List[float] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)
    success: bool = False
    steps: int = 0


def record_actions(
    engine_cls: Type[Engine],
    level: Level,
    actions: List[Action],
) -> Trajectory:
    """Instantiate ``engine_cls`` on ``level``, reset, then replay ``actions``.

    The INITIAL frame and state are captured before any step, so
    ``len(frames) == steps + 1`` where ``steps`` is the number of actions actually
    executed (execution stops early once the engine reports ``done``).
    """
    engine = engine_cls.instantiate(level)
    engine.reset()

    frames: List[np.ndarray] = [engine.render()]
    states: List[dict] = [engine.state()]
    events: List[str] = []
    rewards: List[float] = []
    dense: List[float] = []
    action_log: List[str] = []

    steps = 0
    for action in actions:
        sr = engine.step(action)
        frames.append(engine.render())
        states.append(sr.obs)
        events.append(sr.event.value)
        rewards.append(sr.reward)
        dense.append(sr.info.get("dense", 0.0))
        action_log.append(action.value)
        steps += 1
        if sr.done:
            break

    return Trajectory(
        frames=frames,
        states=states,
        events=events,
        rewards=rewards,
        dense=dense,
        actions=action_log,
        success=engine.is_success(),
        steps=steps,
    )


def record_from_witness(
    level: Level,
    witness: List[Action],
    engine_cls: Type[Engine] = None,
) -> Trajectory:
    """Convenience wrapper: record a witness on ``level``.

    If ``engine_cls`` is not supplied, default to the GRID engine (this recorder's
    self-tests and the certify pipeline operate on the grid substrate).
    """
    if engine_cls is None:
        engine_cls = engine_for(Substrate.GRID)
    return record_actions(engine_cls, level, list(witness))

"""Run one agent episode against a certified level.

The loop is substrate-agnostic: it instantiates the engine, drives ``step`` with
whatever policy it is handed, and reports the outcome. It enforces the config's
horizon and LLM-call budgets so a rollout can never run away.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from ..config import RunConfig
from ..dsl.schema import Level
from ..engine.types import Action
from .policy import GreedyPolicy, LLMPolicy, VisionPolicy


@dataclass
class EpisodeResult:
    actions: List[Action] = field(default_factory=list)
    success: bool = False
    steps: int = 0
    reason: str = "timeout"  # one of: 'win', 'dead', 'timeout'


def run_episode(engine_cls, level: Level, policy, cfg: RunConfig) -> EpisodeResult:
    engine = engine_cls.instantiate(level)
    state = engine.reset()

    actions: List[Action] = []
    cap = min(int(level.horizon), int(cfg.agent_horizon_cap))
    call_cap = int(cfg.agent_max_llm_calls)
    is_vision = isinstance(policy, VisionPolicy)
    is_llm = isinstance(policy, (LLMPolicy, VisionPolicy))
    greedy_fallback = GreedyPolicy()

    last = None
    for step in range(max(cap, 0)):
        if is_llm and step >= call_cap:
            # Cost guard: past the LLM-call budget, finish deterministically.
            action = greedy_fallback.act(state)
        elif is_vision:
            # Vision policy observes the rendered frame, not the symbolic state.
            action = policy.act(state, engine.render())
        else:
            action = policy.act(state)
        last = engine.step(action)
        actions.append(action)
        state = last.obs
        if last.done:
            break

    success = engine.is_success()
    if success:
        reason = "win"
    elif last is not None and bool(last.info.get("dead", False)):
        reason = "dead"
    else:
        reason = "timeout"

    return EpisodeResult(
        actions=actions,
        success=success,
        steps=len(actions),
        reason=reason,
    )

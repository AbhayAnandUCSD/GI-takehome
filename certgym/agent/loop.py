"""Run one policy episode against a certified level.

Substrate-agnostic: instantiate the engine, drive ``step`` with whatever policy it is
handed, report what happened. It enforces the config's horizon and LLM-call budgets so a
rollout can never run away.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from ..config import RunConfig
from ..dsl.schema import Level
from ..engine.types import Action

@dataclass
class EpisodeResult:
    actions: List[Action] = field(default_factory=list)
    success: bool = False
    steps: int = 0
    # 'win'    — solved it
    # 'dead'   — walked into lava or an enemy
    # 'timeout'— ran out of horizon
    # 'budget' — hit the LLM-call cap with the puzzle unsolved
    reason: str = "timeout"
    fallbacks: int = 0


def _wants_frames(policy) -> bool:
    """Does this policy want pixels? Decided by its OWN signature, not by its type.

    `act(obs)` gets the symbolic observation; `act(obs, frame)` also gets the rendered frame.
    Asking the signature (rather than `isinstance(policy, VisionPolicy)`) is what lets a
    policy be any object at all — no base class to inherit, nothing to import from certgym.
    That is the whole plug-in contract, so it must not depend on our types.
    """
    import inspect

    try:
        params = inspect.signature(policy.act).parameters
    except (TypeError, ValueError):     # C-implemented or exotic callable: assume symbolic
        return False
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params.values()):
        return True                      # act(self, *args) — hand it everything
    positional = [p for p in params.values()
                  if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                                inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    return len(positional) >= 2 or "frame" in params


def run_episode(engine_cls, level: Level, policy, cfg: RunConfig) -> EpisodeResult:
    engine = engine_cls.instantiate(level)
    state = engine.reset()

    actions: List[Action] = []
    cap = min(int(level.horizon), int(cfg.agent_horizon_cap))
    call_cap = int(cfg.agent_max_llm_calls)
    is_vision = _wants_frames(policy)

    last = None
    reason = "timeout"
    calls = 0
    while len(actions) < cap:
        if calls >= call_cap:
            # Cost guard. The archived loop let a hand-coded planner FINISH the episode from
            # here, which quietly meant a rescued run was scored partly on that planner rather
            # than on the policy. Stop instead, and say why: an unsolved episode is a result,
            # not something to paper over.
            reason = "budget"
            break
        calls += 1
        chosen = policy.act(state, engine.render()) if is_vision else policy.act(state)

        # A policy may answer with ONE action or a BATCH. A batch is what aiming actually is:
        # pointing at a target is `[aim…, FIRE]`, and aim verbs are free, so charging a
        # separate model call per nudge would price a policy out of ever taking a shot. The
        # HTTP surface has always accepted batches for this reason (server.py::play_step).
        batch = list(chosen) if isinstance(chosen, (list, tuple)) else [chosen]
        # ...and STRINGS are first-class. `obs["legal_actions"]` hands out strings, the HTTP
        # API speaks strings, so "up" is the obvious thing for a policy to return — and it
        # must not have to import our enum to say it. Coerce here, once, rather than making
        # every plug-in author discover Action.
        try:
            batch = [a if isinstance(a, Action) else Action(str(a)) for a in batch]
        except ValueError as e:
            raise ValueError(
                f"policy returned an unknown action in {chosen!r}; "
                f"legal here: {[a.value for a in engine.action_space()]}") from e
        for action in batch:
            last = engine.step(action)
            actions.append(action)
            state = last.obs
            if last.done or len(actions) >= cap:
                break
        if last is not None and last.done:
            break

    success = engine.is_success()
    if success:
        reason = "win"
    elif reason != "budget":
        reason = "dead" if (last is not None and bool(last.info.get("dead", False))) else "timeout"

    return EpisodeResult(actions=actions, success=success, steps=len(actions),
                         reason=reason, fallbacks=getattr(policy, "fallbacks", 0))

"""Shared entity determinism-class vocabulary — both substrates draw from this.

The realization from ``docs/entity_families_idea.md``: split entities by
**determinism class, not costume**. What changes the *certification plumbing* is
not what an entity looks like (goomba vs guard vs drone) but HOW its behaviour is
determined:

- **TIME-DETERMINISTIC** (patrol, moving target, spinner) — a pure function of ``t``,
  so it folds into the oracle's visited key via ``t mod P``. Free.
- **AGENT-REACTIVE** (chase / aggro) — depends on the agent's trajectory, so it is
  *genuine state* threaded into ``snapshot`` and NEVER folded, count-capped for
  tractability. Costs oracle branching.
- **STATUS-EFFECT** (freeze/slow) — imposes a timed status on the agent.

The string VALUES are load-bearing: the grid fold string-compares ``'patrol'`` /
``'chase'`` (see ``Enemy.is_chase`` / ``Level.patrol_period_lcm``), so a migration
from the old ``Enemy.mode: str`` to ``kind: EnemyKind`` is behaviour-preserving iff
these values stay exactly ``'patrol'`` and ``'chase'``.
"""

from __future__ import annotations

from enum import Enum


class EnemyKind(str, Enum):
    PATROL = "patrol"   # time-deterministic: a pure function of t, folded via t mod P
    CHASE = "chase"     # agent-reactive: genuine state, never folded, count-capped


class HazardKind(str, Enum):
    """Determinism classes for hazards (stub for a later stage — status effects)."""
    LETHAL = "lethal"   # today's lava/spikes
    FREEZE = "freeze"   # timed status effect on the agent (frozen_until)
    SLOW = "slow"

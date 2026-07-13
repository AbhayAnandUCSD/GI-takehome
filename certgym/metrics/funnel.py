"""Funnel metrics over a batch of certification results.

The certify() gate runs a fixed sequence of stages cheapest-first, fail-fast.
Aggregating many CertResults into a funnel shows, at each stage, how many envs
*reached* it and how many *passed* it — which is the core "reliability yield"
story of the harness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from ..checks.pipeline import CertResult

# The canonical stage order the certify() gate emits. Kept in sync with
# certgym.checks.pipeline.certify.
STAGE_ORDER: List[str] = [
    "static",
    "instantiate",
    "degeneracy_pre",
    "oracle",
    "witness_replay",
    "degeneracy_naive",
    "degeneracy_post",
    "coherence",
]


@dataclass
class FunnelStats:
    total: int
    reached: Dict[str, int]
    passed: Dict[str, int]
    shipped: int
    rates: Dict[str, float]
    reject_by_stage: Dict[str, int] = field(default_factory=dict)


def build_funnel(certs: List[CertResult]) -> FunnelStats:
    """Aggregate a list of CertResult into a stage-by-stage funnel."""
    total = len(certs)
    reached: Dict[str, int] = {s: 0 for s in STAGE_ORDER}
    passed: Dict[str, int] = {s: 0 for s in STAGE_ORDER}
    reject_by_stage: Dict[str, int] = {s: 0 for s in STAGE_ORDER}

    shipped = 0
    for c in certs:
        if c.shipped:
            shipped += 1
        # Walk the actual stages recorded on this result.
        for outcome in c.stages:
            if outcome.stage in reached:
                reached[outcome.stage] += 1
                if outcome.passed:
                    passed[outcome.stage] += 1
        if c.reject_stage is not None:
            reject_by_stage[c.reject_stage] = reject_by_stage.get(c.reject_stage, 0) + 1

    # Per-stage pass rate = passed / reached (0.0 when nothing reached the stage).
    rates: Dict[str, float] = {}
    for s in STAGE_ORDER:
        rates[f"pass_rate.{s}"] = (passed[s] / reached[s]) if reached[s] else 0.0

    rates["ship_rate"] = (shipped / total) if total else 0.0
    rates["solvable_rate"] = (passed["oracle"] / max(reached["instantiate"], 1))

    return FunnelStats(
        total=total,
        reached=reached,
        passed=passed,
        shipped=shipped,
        rates=rates,
        reject_by_stage=reject_by_stage,
    )


def compute_repair_lift(shipped_first_try: int, shipped_final: int, total: int) -> Dict[str, float]:
    """How much did LLM repair raise the ship rate?

    Caller supplies the counts: how many shipped on the *first* generation, how
    many shipped *after* repair attempts, and the total number of specs attempted.
    """
    denom = max(total, 1)
    first_try_rate = shipped_first_try / denom
    final_rate = shipped_final / denom
    return {
        "first_try_rate": first_try_rate,
        "final_rate": final_rate,
        "lift": final_rate - first_try_rate,
    }

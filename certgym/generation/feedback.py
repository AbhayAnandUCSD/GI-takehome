"""Turn a certification failure into actionable, LLM-facing repair feedback.

The failure is already machine-described by the gate; this phrases it as a
concrete instruction so the next generation attempt fixes the specific problem
rather than rerolling blindly.
"""

from __future__ import annotations

from ..checks.pipeline import CertResult

_ADVICE = {
    "static": "The layout was structurally invalid. Ensure the objective's required "
              "entities exist (collect_all needs pickups; pick_and_place needs carry_item=true; "
              "locked doors need matching keys) and keep counts modest.",
    "instantiate": "The environment failed to build. Reduce counts and keep the grid within 6-24.",
    "degeneracy_pre": "The goal was already satisfied at the start. Make the objective "
                      "require real traversal (bigger grid, start far from the goal).",
    "oracle": "The environment was NOT solvable within the horizon. Make it clearly beatable: "
              "fewer hazards, lower wall density, ensure any key is reachable BEFORE its door, "
              "don't wall off the goal, and raise the horizon if needed.",
    "witness_replay": "Internal inconsistency in the solution. Simplify the mechanics used.",
    "degeneracy_post": "The solution was trivial (too few steps). Increase the grid size or the "
                       "distance between the start and the objective so it takes real effort.",
}


def describe_failure(cert: CertResult) -> str:
    stage = cert.reject_stage or "unknown"
    advice = _ADVICE.get(stage, "Regenerate a simpler, clearly-solvable environment.")
    return (
        f"Your previous environment was REJECTED at the '{stage}' check.\n"
        f"Reason: {cert.reject_reason}\n"
        f"Fix: {advice}\n"
        f"Regenerate a corrected spec for the same command."
    )

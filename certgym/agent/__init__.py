"""Bring your own policy.

The shipped artifact is a certified environment plus the oracle's proof solution. This
package is not the policy GI is meant to use — it is the SOCKET that policy plugs into,
plus two reference implementations that differ only in what they observe:

    from certgym.agent import LLMPolicy, VisionPolicy, run_episode

    result = run_episode(GridEngine, level, VisionPolicy(client), cfg)
    regret = result.steps - cert.solution_len      # vs a PROVEN optimum

Any object with ``act(observation) -> Action`` works; a policy that also takes a ``frame``
is handed ``engine.render()`` instead of the symbolic map. For a policy that is not
Python-importable, ``/api/play/*`` exposes the same loop over HTTP.
"""

from .loop import EpisodeResult, run_episode
from .policy import LLMPolicy, VisionPolicy

__all__ = ["EpisodeResult", "run_episode", "LLMPolicy", "VisionPolicy"]

"""The generate -> verify -> repair loop.

This is the engine of the reliability story: generate a spec, materialise it,
run the certify gate, and if it's rejected, feed the specific failure back to the
generator and try again — up to ``cfg.max_repairs`` times, then reject. Whether an
env shipped on the first try or needed repair is recorded, which is what makes
"repair lift" a measurable number.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..checks.pipeline import CertResult, certify
from ..config import RunConfig
from ..dsl.schema import EnvSpec, Level, Substrate
from ..engine.compose import materialize
from ..engine.registry import engine_for
from ..oracle.registry import oracle_for
from .feedback import describe_failure
from .generator import generate_spec
from .llm_client import LLMClient


@dataclass
class GenResult:
    command: str
    spec: EnvSpec
    level: Level
    cert: CertResult
    attempts: int          # number of repair rounds used (0 = shipped first try)
    shipped: bool

    @property
    def shipped_first_try(self) -> bool:
        return self.shipped and self.attempts == 0


def generate_and_certify(command: str, cfg: RunConfig, seed: int,
                         substrate: Substrate = Substrate.GRID,
                         client: Optional[LLMClient] = None) -> GenResult:
    client = client or LLMClient(cfg)
    engine_cls = engine_for(substrate)
    oracle = oracle_for(substrate)

    feedback = None
    spec = level = cert = None
    for attempt in range(cfg.max_repairs + 1):
        # Bump the materialize seed per attempt: the load-bearing construction is a
        # deterministic function of the spec, so re-materializing the SAME spec gives
        # the SAME (cosmetic) level ⇒ zero repair lift. A fresh seed explores a new
        # geometry where the carve/detour/verify can succeed (works for the offline
        # mock too, which ignores the LLM feedback text).
        gen_seed = seed * (cfg.max_repairs + 1) + attempt   # disjoint per-seed ranges
        spec = generate_spec(command, cfg, gen_seed, feedback, client=client, substrate=substrate)
        level = materialize(spec)
        cert = certify(level, engine_cls, oracle, cfg, command=command)
        if cert.shipped:
            return GenResult(command, spec, level, cert, attempt, True)
        feedback = describe_failure(cert)

    return GenResult(command, spec, level, cert, cfg.max_repairs, False)

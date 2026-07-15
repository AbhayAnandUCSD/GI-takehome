"""Run-wide configuration: provider/model resolution, search budgets, paths.

Secrets come from the environment (a local ``.env`` is auto-loaded). Nothing here
hard-codes a key. ``offline`` mode makes the whole pipeline runnable with no API
key at all (a deterministic template generator + heuristic policy stand in for the
LLM), which is what lets a reviewer run everything in one command.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:  # load .env if present; harmless if the package isn't installed
    from dotenv import load_dotenv

    load_dotenv(override=False)
except Exception:  # pragma: no cover
    pass

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs"


@dataclass(frozen=True)
class SearchBudget:
    """Oracle search limits. An oracle may escalate through these on failure before
    it gives up (and reject != 'unsolvable' — see the README)."""
    max_expansions: int = 200_000      # nodes popped before giving up
    max_depth: int = 500               # plan length ceiling
    # continuous-search abstraction knobs (retained for experiments)
    macro_frames: int = 6              # physics frames per macro-action
    pos_cell: float = 16.0             # position-abstraction cell size (px)
    vel_bucket: float = 60.0           # velocity-abstraction bucket size (px/s)
    # retry escalation multipliers applied on UNKNOWN, in order
    escalation: tuple = (1, 4, 16)


@dataclass(frozen=True)
class RunConfig:
    # --- LLM provider (OpenAI-compatible; Grok works via base_url swap) ------
    provider: str = field(default_factory=lambda: os.environ.get("LLM_PROVIDER", "openai"))
    model: str = field(default_factory=lambda: os.environ.get("OPENAI_MODEL", "gpt-4.1-mini"))
    base_url: Optional[str] = field(default_factory=lambda: os.environ.get("OPENAI_BASE_URL") or None)
    # offline => no network; deterministic mock generator + heuristic agent
    offline: bool = field(default_factory=lambda: not bool(os.environ.get("OPENAI_API_KEY")))

    # --- reliability gate knobs ---------------------------------------------
    max_repairs: int = 3               # LLM repair attempts before reject
    min_solution_len: int = 3          # shorter oracle witness => "trivial" (degenerate)
    gate_coherence: bool = True        # enforce load-bearing coherence as a certify stage
    # Use the LLM extractor for the coherence answer-key (reads only the command; independent
    # of the generator). OFF by default so the gate stays deterministic/reproducible even when
    # a key is present (the test suite). The real freeform entrypoints (CLI/web) opt in.
    gate_coherence_llm: bool = False
    seed: int = 0

    # --- agent rollout -------------------------------------------------------
    agent_horizon_cap: int = 300       # hard cap on agent episode length
    agent_max_llm_calls: int = 120     # cost guard per episode

    budget: SearchBudget = field(default_factory=SearchBudget)
    output_dir: Path = field(default_factory=lambda: DEFAULT_OUTPUT_DIR)

    def api_key(self) -> Optional[str]:
        return os.environ.get("OPENAI_API_KEY")

    def resolved_base_url(self) -> Optional[str]:
        if self.base_url:
            return self.base_url
        if self.provider == "grok":
            return "https://api.x.ai/v1"
        return None  # default OpenAI endpoint

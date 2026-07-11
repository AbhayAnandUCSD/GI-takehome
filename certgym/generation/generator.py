"""Text command -> EnvSpec.

The LLM's job is *intent*, not spatial bookkeeping: it chooses objective +
template + knobs. Procedural code (compose.materialize) turns those into a valid
layout, and the gate certifies it. Structured outputs guarantee the payload
conforms to the DSL schema, so the only failures we ever see are *semantic*
(handled by the repair loop) — never malformed JSON.

Offline (no key), a deterministic keyword generator stands in, so the pipeline
runs end-to-end with zero credentials.
"""

from __future__ import annotations

from typing import Optional

from ..config import RunConfig
from ..dsl.json_schema import build_env_schema, spec_from_llm
from ..dsl.schema import EnvSpec, Substrate
from .llm_client import LLMClient, LLMError
from .mock import mock_spec

SYSTEM = """You design 2D grid environments for training a navigation agent. You emit a STRUCTURED SPEC (not code); a deterministic engine turns your spec into a concrete, playable level, and an automatic solver then CERTIFIES it is reliably solvable before it is used.

Your only job is to translate the user's command into a spec that is (a) faithful to the request, (b) clearly SOLVABLE, and (c) non-trivial (takes real traversal).

Vocabulary you control:
- objective.type: reach_goal (walk to the goal), collect_all (gather every pickup), pick_and_place (carry the item onto the target).
- generator.template: open (sparse walls), maze (twisty corridors), rooms (rooms joined by doorways), corridors (lattice of halls).
- knobs: width/height (6-24), wall_density (open only, 0-0.35), n_rooms (rooms only), n_hazards (deadly tiles), n_keys (locked-door+key pairs), n_buttons (button+door pairs), n_pickups, n_boxes (sokoban push blocks), n_enemies (deadly patrols), n_teleporters (pairs), carry_item.

Design rules (critical for the env to pass certification):
- Match the objective to the command. If it says collect/gather -> collect_all with n_pickups>=3. If it says carry/deliver/bring/place -> pick_and_place with carry_item=true. Otherwise reach_goal.
- Keep it solvable: modest wall_density (<=0.2), few hazards (<=6 for small grids), and remember the engine guarantees keys are reachable before their doors. Do not over-constrain small grids.
- Make it non-trivial: grid at least ~10x8 for reach_goal so it takes real navigation; give a generous horizon (>= width*height).
- Prefer 1-3 mechanics that fit the theme rather than piling on everything.
- reward: sparse_goal_value=1.0, log_dense=true, hazard_penalty=-1.0, step_penalty=-0.01, progress_weight=0.1 unless the command implies otherwise.
"""


def generate_spec(command: str, cfg: RunConfig, seed: int,
                  feedback: Optional[str] = None,
                  client: Optional[LLMClient] = None,
                  substrate: Substrate = Substrate.GRID) -> EnvSpec:
    client = client or LLMClient(cfg)
    if not client.available:
        return mock_spec(command, seed, substrate)

    user = f"Command: {command!r}\nDesign the best environment for this command."
    if feedback:
        user += f"\n\n{feedback}"
    try:
        payload = client.structured(
            system=SYSTEM, user=user,
            schema=build_env_schema(), schema_name="env_spec",
        )
        return spec_from_llm(payload, substrate=substrate, seed=seed, command=command)
    except LLMError:
        # robustness: never let a transient API problem stall the batch
        return mock_spec(command, seed, substrate)

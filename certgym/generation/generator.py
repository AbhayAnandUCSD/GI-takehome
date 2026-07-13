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
- objective: an ORDERED QUEST — `stages`, a list of 1-3 stages. Each stage is `{all_of: [sub-goals]}`; ALL a stage's sub-goals must hold before the next stage unlocks, and the agent wins only after the FINAL stage. A single stage with one sub-goal is a classic objective.
- sub-goal types: reach_goal (walk to the goal), collect_all (gather every pickup; set count or leave null), pick_and_place (carry the item onto the target), collect_key (hold a key of color `ref`), press_button (open the button-doors).
- generator.template: open (sparse walls), maze (twisty corridors), rooms (rooms joined by doorways), corridors (lattice of halls).
- knobs: width/height (6-24), wall_density (open only, 0-0.35), n_rooms (rooms only), n_hazards (deadly tiles), n_keys (locked-door+key pairs), n_buttons (button+door pairs), n_pickups, n_boxes (sokoban push blocks), n_enemies (deadly patrols), n_teleporters (pairs), carry_item.

Design rules (critical for the env to pass certification):
- Match the quest to the command. A single task -> one stage, one sub-goal (collect/gather -> collect_all + n_pickups>=3; carry/deliver/place -> pick_and_place + carry_item=true; else reach_goal). When the command SEQUENCES tasks ("collect the keys THEN reach the exit", "press the switch, then escape") -> multiple stages in order.
- Put at most one reach_goal per stage, and make the FINAL stage reach_goal so there is a clear finish.
- Provide the entities each sub-goal needs: collect_key needs n_keys>=1, press_button needs n_buttons>=1, collect_all needs n_pickups>=3, pick_and_place needs carry_item=true.
- Keep it solvable: modest wall_density (<=0.2), few hazards (<=6 for small grids), and remember the engine guarantees keys are reachable before their doors. Do not over-constrain small grids.
- Make it non-trivial: grid at least ~10x8 so it takes real navigation; give a generous horizon (>= width*height). A multi-stage quest naturally needs more steps.
- Prefer 1-3 mechanics that fit the theme rather than piling on everything.
- reward: sparse_goal_value=1.0, log_dense=true, hazard_penalty=-1.0, step_penalty=-0.01, progress_weight=0.1 unless the command implies otherwise.
"""

HEADING_SYSTEM = """You design 2D AIM-LAUNCH environments (archery / cannon / Angry-Birds) for training an agent that controls a launcher with a mouse-style 2D aim vector and fires a ballistic projectile at a target. You emit a STRUCTURED SPEC (not code); a deterministic engine places the target so it is hittable, and an automatic solver then CERTIFIES the shot is reliably makeable before the env is used.

Translate the user's command into physics knobs that are (a) faithful to the theme and (b) leave a makeable-but-non-trivial shot.

Knobs you control (the `heading` object):
- world_plane: always "sideview" (a real-gravity arc).
- target_size: small (a precise/sniper/distant shot), medium, or large (an easy/point-blank shot).
- wind: horizontal wind on the projectile, -120..120. 0 for calm; use a nonzero value for "windy/gusty/storm" themes (it forces wind compensation).
- gravity: 400..1400. ~520 = floaty/moon/space, ~900 = normal, ~1240 = heavy/dense.
- power_max: 500..1000, the size of the launch envelope (higher = longer possible shots).

Also set reward (sparse_goal_value=1.0, log_dense=true, hazard_penalty=-1.0, step_penalty=-0.01, progress_weight=0.1) and horizon (120-400; ~300 is ample for a single shot). Match the numbers to the words: "precise/far/sniper" -> small target; "easy/close" -> large; "windy" -> nonzero wind; "moon/floaty" -> low gravity; "heavy" -> high gravity.
"""


def generate_spec(command: str, cfg: RunConfig, seed: int,
                  feedback: Optional[str] = None,
                  client: Optional[LLMClient] = None,
                  substrate: Substrate = Substrate.GRID) -> EnvSpec:
    client = client or LLMClient(cfg)
    if not client.available:
        return mock_spec(command, seed, substrate)

    system = HEADING_SYSTEM if substrate == Substrate.HEADING else SYSTEM
    user = f"Command: {command!r}\nDesign the best environment for this command."
    if feedback:
        user += f"\n\n{feedback}"
    try:
        payload = client.structured(
            system=system, user=user,
            schema=build_env_schema(substrate), schema_name="env_spec",
        )
        return spec_from_llm(payload, substrate=substrate, seed=seed, command=command)
    except LLMError:
        # robustness: never let a transient API problem stall the batch
        return mock_spec(command, seed, substrate)

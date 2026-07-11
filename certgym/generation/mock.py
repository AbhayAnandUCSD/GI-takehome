"""Offline deterministic generator — the no-API-key fallback.

Parses the text command for keywords and emits a *consistent, solvable-leaning*
EnvSpec. This is what makes the whole harness runnable with zero credentials
(and every offline test deterministic). The real LLM generator is a strict
superset; this stand-in keeps the demo honest and reproducible.
"""

from __future__ import annotations

import hashlib
import random

from ..dsl.schema import (
    EnvSpec,
    GeneratorSpec,
    ObjectiveSpec,
    ObjectiveType,
    RewardSpec,
    Substrate,
    Template,
)


def _stable_seed(command: str, seed: int) -> int:
    h = int(hashlib.sha1(command.lower().encode()).hexdigest()[:8], 16)
    return (h ^ (seed * 2654435761)) & 0x7FFFFFFF


def _has(text: str, *words: str) -> bool:
    return any(w in text for w in words)


def mock_spec(command: str, seed: int = 0, substrate: Substrate = Substrate.GRID) -> EnvSpec:
    text = command.lower()
    rng = random.Random(_stable_seed(command, seed))

    # --- template -------------------------------------------------------- #
    if _has(text, "maze"):
        template = Template.MAZE
    elif _has(text, "room"):
        template = Template.ROOMS
    elif _has(text, "corridor", "hall"):
        template = Template.CORRIDORS
    else:
        template = Template.OPEN

    # --- objective ------------------------------------------------------- #
    if _has(text, "carry", "deliver", "bring", "place", "pick-and-place", "pick and place", " can"):
        objective = ObjectiveType.PICK_AND_PLACE
    elif _has(text, "collect", "gather", "all the", "coins", "gems", "pickups", "every"):
        objective = ObjectiveType.COLLECT_ALL
    else:
        objective = ObjectiveType.REACH_GOAL

    # --- mechanics ------------------------------------------------------- #
    n_keys = rng.randint(1, 2) if _has(text, "key", "lock", "door", "fetch") else 0
    n_buttons = rng.randint(1, 1) if _has(text, "button", "switch", "lever", "plate") else 0
    n_hazards = rng.randint(3, 6) if _has(text, "hazard", "lava", "trap", "spike", "danger", "fire") else 0
    n_boxes = rng.randint(1, 2) if _has(text, "push", "sokoban", "crate", "block", "box") else 0
    n_enemies = rng.randint(1, 2) if _has(text, "enemy", "enemies", "guard", "monster", "patrol") else 0
    n_teleporters = rng.randint(1, 1) if _has(text, "teleport", "portal", "warp") else 0

    if objective == ObjectiveType.COLLECT_ALL:
        n_pickups = rng.randint(3, 6)
    elif _has(text, "coin", "gem", "pickup"):
        n_pickups = rng.randint(2, 4)
    else:
        n_pickups = 0

    carry_item = objective == ObjectiveType.PICK_AND_PLACE

    # --- size / difficulty ---------------------------------------------- #
    base = 12
    if _has(text, "big", "large", "huge", "sprawling"):
        base = 18
    elif _has(text, "small", "tiny", "compact"):
        base = 9
    width = min(24, base + rng.randint(0, 4))
    height = min(24, base - 2 + rng.randint(0, 4))
    n_rooms = rng.randint(3, 5) if template == Template.ROOMS else 1
    horizon = 60 + (width * height)

    gen = GeneratorSpec(
        template=template, width=width, height=height,
        wall_density=round(rng.uniform(0.08, 0.2), 2) if template == Template.OPEN else 0.0,
        n_rooms=n_rooms, n_hazards=n_hazards, n_keys=n_keys, n_buttons=n_buttons,
        n_pickups=n_pickups, n_boxes=n_boxes, n_enemies=n_enemies,
        n_teleporters=n_teleporters, carry_item=carry_item,
    )
    return EnvSpec(
        substrate=substrate,
        objective=ObjectiveSpec(type=objective, count=None),
        generator=gen,
        reward=RewardSpec(),
        horizon=horizon,
        seed=seed,
        command=command,
    )

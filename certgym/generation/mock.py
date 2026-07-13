"""Offline deterministic generator — the no-API-key fallback.

Parses the text command for keywords and emits a *consistent, solvable-leaning*
EnvSpec. This is what makes the whole harness runnable with zero credentials
(and every offline test deterministic). The real LLM generator is a strict
superset; this stand-in keeps the demo honest and reproducible.
"""

from __future__ import annotations

import hashlib
import random
import re

from ..dsl.schema import (
    EnvSpec,
    GeneratorSpec,
    ObjectiveSpec,
    ObjectiveType,
    RewardSpec,
    Substrate,
    Template,
)

_WORD_NUM = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


def _stable_seed(command: str, seed: int) -> int:
    h = int(hashlib.sha1(command.lower().encode()).hexdigest()[:8], 16)
    return (h ^ (seed * 2654435761)) & 0x7FFFFFFF


def _has(text: str, *words: str) -> bool:
    return any(w in text for w in words)


def wants_dungeon(text: str) -> bool:
    """Strong signal that the command means a screen-per-room dungeon."""
    t = text.lower()
    return _has(t, "dungeon", "multi room", "multi-room", "room to room", "room-to-room") or (
        _has(t, "room") and _has(t, "advance", "next room", "progress", "screen")
    )


def wants_physics(text: str) -> bool:
    """Within a dungeon request, is it a PHYSICS (platformer) dungeon?"""
    return _has(text.lower(), "physics", "platformer", "mario", "jump", "gravity", "bounce", "spring")


def _parse_room_count(text: str):
    """Pull the intended room count from '3 rooms' / 'four-room' / 'a 5 room ...'."""
    m = re.search(r"(\d+)\s*[- ]?\s*room", text)
    if m:
        return int(m.group(1))
    for word, n in _WORD_NUM.items():
        if re.search(rf"\b{word}\b\s*[- ]?\s*room", text):
            return n
    return None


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

    # reactive (homing) enemy instead of a fixed patrol
    enemy_chase = _has(text, "chase", "hunt", "pursue", "seek", "hunter", "chaser", "stalk", "homing")
    if enemy_chase:
        n_enemies = 1  # capped: 1 chaser keeps the complete BFS tractable

    if objective == ObjectiveType.COLLECT_ALL:
        n_pickups = rng.randint(3, 6)
    elif _has(text, "coin", "gem", "pickup"):
        n_pickups = rng.randint(2, 4)
    else:
        n_pickups = 0

    carry_item = objective == ObjectiveType.PICK_AND_PLACE

    # --- staged quest ("<gate/collect> THEN reach the exit") ------------- #
    # A sequencing cue turns the command into a 2-stage quest whose FINAL stage
    # is always reach_goal (so the headline objective stays reach_goal and the
    # generator places a goal). Stage 0 is the gate implied by the mechanics, and
    # we bump the matching knob so its entities actually exist.
    stages = ()
    if _has(text, " then", "after ", "first ", "quest", "step", "finally", "once you"):
        if objective == ObjectiveType.PICK_AND_PLACE:
            first = ObjectiveSpec(ObjectiveType.PICK_AND_PLACE)
            carry_item = True
        elif objective == ObjectiveType.COLLECT_ALL or n_pickups > 0:
            first = ObjectiveSpec(ObjectiveType.COLLECT_ALL)
            n_pickups = max(n_pickups, 3)
        elif n_buttons > 0 or _has(text, "button", "switch", "lever", "plate"):
            first = ObjectiveSpec(ObjectiveType.PRESS_BUTTON)
            n_buttons = max(n_buttons, 1)
        elif n_keys > 0 or _has(text, "key", "lock", "door"):
            first = ObjectiveSpec(ObjectiveType.COLLECT_KEY, ref=0)
            n_keys = max(n_keys, 1)
        else:
            first = ObjectiveSpec(ObjectiveType.COLLECT_ALL)
            n_pickups = max(n_pickups, 3)
        stages = ((first,), (ObjectiveSpec(ObjectiveType.REACH_GOAL),))
        objective = ObjectiveType.REACH_GOAL  # headline = the final leaf

    # --- difficulty tier: ONE lever that scales size + hazard clutter ---- #
    # A curriculum knob: request a level of difficulty; the certify gate then
    # reports the *achieved* difficulty (witness length / oracle nodes), so each
    # env carries a (requested, achieved) pair — exactly the label a post-training
    # curriculum wants.
    if _has(text, "brutal", "insane", "nightmare", "extreme", "punishing", "hardcore"):
        difficulty = "brutal"
    elif _has(text, "hard", "tough", "difficult", "challenging", "gauntlet"):
        difficulty = "hard"
    elif _has(text, "easy", "simple", "gentle", "beginner", "trivial", "cozy"):
        difficulty = "easy"
    else:
        difficulty = "medium"
    diff_base = {"easy": 8, "medium": 12, "hard": 16, "brutal": 20}[difficulty]
    diff_haz = {"easy": 0, "medium": 0, "hard": 3, "brutal": 6}[difficulty]
    diff_pick = {"easy": 0, "medium": 0, "hard": 2, "brutal": 3}[difficulty]
    n_hazards = min(12, n_hazards + diff_haz)
    n_pickups = min(8, n_pickups + diff_pick)

    # --- size ----------------------------------------------------------- #
    base = diff_base
    if _has(text, "big", "large", "huge", "sprawling"):
        base = min(22, base + 4)
    elif _has(text, "small", "tiny", "compact"):
        base = max(7, base - 3)
    width = min(24, base + rng.randint(0, 4))
    height = min(24, base - 2 + rng.randint(0, 4))
    if enemy_chase:  # cap the grid so agent x chaser state stays tractable
        width, height = min(width, 12), min(height, 12)
    n_rooms = rng.randint(3, 5) if template == Template.ROOMS else 1
    # DUNGEON / PHYSICS_DUNGEON: the room count is the chain length — honour a number.
    if substrate in (Substrate.DUNGEON, Substrate.PHYSICS_DUNGEON):
        rc = _parse_room_count(text)
        n_rooms = max(2, min(6, rc if rc else (n_rooms if n_rooms > 1 else 3)))
    horizon = 60 + (width * height)

    gen = GeneratorSpec(
        template=template, width=width, height=height,
        wall_density=round(rng.uniform(0.08, 0.2), 2) if template == Template.OPEN else 0.0,
        n_rooms=n_rooms, n_hazards=n_hazards, n_keys=n_keys, n_buttons=n_buttons,
        n_pickups=n_pickups, n_boxes=n_boxes, n_enemies=n_enemies,
        n_teleporters=n_teleporters, carry_item=carry_item, enemy_chase=enemy_chase,
    )
    return EnvSpec(
        substrate=substrate,
        objective=ObjectiveSpec(type=objective, count=None),
        generator=gen,
        reward=RewardSpec(),
        horizon=horizon,
        seed=seed,
        command=command,
        stages=stages,
    )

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
    HeadingSpec,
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


def _heading_spec(text: str, command: str, seed: int, rng: random.Random) -> EnvSpec:
    """Offline HEADING spec (Family 1: side-view aim-launch). Keywords tune the
    aim difficulty (target size / wind / gravity) exactly as the grid mock tunes
    its difficulty lever, so `--heading` runs end-to-end with no API key."""
    if _has(text, "brutal", "insane", "nightmare", "hard", "tough", "tiny",
            "pinpoint", "precise", "far", "sniper", "distant"):
        target_size = "small"
    elif _has(text, "easy", "simple", "big", "large", "close", "point-blank", "gentle"):
        target_size = "large"
    else:
        target_size = "medium"

    wind = 0.0
    if _has(text, "windy", "gust", "gale", "storm", "wind"):
        wind = rng.choice([-90.0, -70.0, 70.0, 90.0])
    elif _has(text, "breeze", "draft"):
        wind = rng.choice([-45.0, 45.0])

    gravity = 900.0
    if _has(text, "moon", "low gravity", "low-gravity", "floaty", "space", "lunar"):
        gravity = 520.0
    elif _has(text, "heavy", "dense", "high gravity", "high-gravity"):
        gravity = 1240.0

    target_motion = "static"
    if _has(text, "moving", "move", "lead the", "drone", "flying", "patrol",
            "tracking", "strafing", "runner"):
        target_motion = "patrol"
    chaser = False

    # top-down lofted throw (cornhole / beanbag / lob into a zone)
    if _has(text, "cornhole", "beanbag", "bean bag", "toss", "lob into", "into the hole",
            "into the bucket", "landing zone", "drop zone", "top-down", "top down"):
        world_plane, projectile_mode, target_motion = "topdown_loft", "lofted", "static"
    # twin-stick arena: a MOBILE agent (aircraft/vehicle) that steers to navigate + fires
    elif _has(text, "twin-stick", "twin stick", "turret", "tank", "aircraft", "vehicle",
              "drive", "dogfight", "navigate and shoot", "steer and shoot", "arena",
              "run and gun", "flank", "cover"):
        world_plane, projectile_mode = "topdown_arena", "straight"
        # a MOVING enemy the mobile agent must lead + reposition for, vs a static one
        target_motion = "patrol" if _has(text, "moving", "flying", "patrol", "strafing",
                                         "runner", "dogfight", "drone", "moving enemy") else "static"
        chaser = _has(text, "chase", "hunt", "pursue", "hunter", "stalk", "chased", "chases")
    else:
        world_plane, projectile_mode = "sideview", "ballistic"

    hs = HeadingSpec(world_plane=world_plane, control_mode="launch",
                     projectile_mode=projectile_mode, gravity=gravity, wind=wind,
                     power_max=760.0, target_size=target_size, target_motion=target_motion,
                     chaser=chaser)
    return EnvSpec(
        substrate=Substrate.HEADING,
        objective=ObjectiveSpec(ObjectiveType.HIT_TARGET),
        generator=GeneratorSpec(template=Template.OPEN, width=16, height=12, heading=hs),
        reward=RewardSpec(), horizon=300, seed=seed, command=command,
    )


def mock_spec(command: str, seed: int = 0, substrate: Substrate = Substrate.GRID) -> EnvSpec:
    text = command.lower()
    rng = random.Random(_stable_seed(command, seed))
    if substrate == Substrate.HEADING:
        return _heading_spec(text, command, seed, rng)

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

    # --- aim-and-shoot (mouse-delta channel) ----------------------------- #
    # A shooting command routes to the dedicated ranged generator. "switch"/"guard"
    # here is the SHOT TARGET, so this pre-empts the button/enemy branches below.
    is_shoot = _has(text, "shoot", "shot", "fire at", "fire a", "gun ", "gun down",
                    "laser", "blast", "snipe", "aim at", "aim and", "ranged")
    shoot_enemies = (is_shoot and _has(text, "guard", "sentry", "turret", "monster",
                     "enemy", "drone", "robot", "chaser", "hunter", "pursuer")
                     and "switch" not in text)
    n_switches = 1 if (is_shoot and not shoot_enemies) else 0
    # a MOVING shootable guard needs a timed lead shot (patrol paces / chase hunts)
    guard_motion = "still"
    if shoot_enemies:
        if _has(text, "chase", "chasing", "hunt", "hunting", "following", "homing",
                "chaser", "pursuing"):
            guard_motion = "chase"
        elif _has(text, "patrol", "patrolling", "moving", "pacing", "roaming",
                  "wandering", "marching"):
            guard_motion = "patrol"

    # --- mechanics ------------------------------------------------------- #
    n_keys = rng.randint(1, 2) if _has(text, "key", "lock", "door", "fetch") else 0
    n_buttons = rng.randint(1, 1) if _has(text, "button", "switch", "lever", "plate") else 0
    n_hazards = rng.randint(3, 6) if _has(text, "hazard", "lava", "trap", "spike", "danger", "fire") else 0
    n_boxes = rng.randint(1, 2) if _has(text, "push", "sokoban", "crate", "block", "box") else 0
    n_enemies = rng.randint(1, 2) if _has(text, "enemy", "enemies", "guard", "monster", "patrol") else 0
    n_teleporters = rng.randint(1, 1) if _has(text, "teleport", "portal", "warp") else 0
    n_ice = rng.randint(2, 4) if _has(text, "ice", "icy", "slippery", "frozen", "slick", "slide") else 0
    n_mud = rng.randint(2, 3) if _has(text, "mud", "muddy", "swamp", "bog", "sludge", "marsh") else 0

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
        if is_shoot:
            first = ObjectiveSpec(ObjectiveType.SHOOT_TARGET, ref=(None if shoot_enemies else 0))
        elif objective == ObjectiveType.PICK_AND_PLACE:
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
    horizon = 60 + (width * height)

    gen = GeneratorSpec(
        template=template, width=width, height=height,
        wall_density=round(rng.uniform(0.08, 0.2), 2) if template == Template.OPEN else 0.0,
        n_rooms=n_rooms, n_hazards=n_hazards, n_keys=n_keys, n_buttons=n_buttons,
        n_pickups=n_pickups, n_boxes=n_boxes, n_enemies=n_enemies,
        n_teleporters=n_teleporters, carry_item=carry_item, enemy_chase=enemy_chase,
        n_ice=n_ice, n_mud=n_mud, n_switches=n_switches, shoot_enemies=shoot_enemies,
        guard_motion=guard_motion,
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

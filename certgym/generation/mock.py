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

    # --- aim-and-shoot (mouse-delta channel) — computed early so a shot prompt can
    # pre-empt the button/enemy/door branches (the "switch"/"guard" is the SHOT TARGET).
    is_shoot = _has(text, "shoot", "shot", "fire at", "fire a", "gun ", "gun down",
                    "laser", "blast", "snipe", "aim at", "aim and", "ranged")

    # --- objective ------------------------------------------------------- #
    # box-onto-plate and door-is-win are terminal objectives whose win is the plate/
    # door ITSELF (no goal tile). A "plate" with a box verb is a shove target, NOT a
    # button. A key/door prompt with no exit/goal word wins by OPENING the door.
    # "block" (noun) is a sokoban box; "blocks/blocking" (verb — "a guard BLOCKS the
    # key") is an enemy obstructing, NOT a box, so require an explicit box word there.
    box_verb = (_has(text, "push", "shove", "crate", "box", "sokoban")
                or (_has(text, "block") and not _has(text, "blocks", "blocking", "blocked")))
    box_on_plate = box_verb and "plate" in text and not is_shoot
    has_key_door = _has(text, "key", "lock", "door", "fetch")
    has_goal_word = _has(text, "exit", "goal", "reach", "escape", "way out",
                         "the end", "finish", "get out")
    is_carry = _has(text, "carry", "deliver", "bring", "place", "pick-and-place",
                    "pick and place", " can")
    is_collect = _has(text, "collect", "gather", "all the", "coins", "gems", "pickups", "every")

    if box_on_plate:
        objective = ObjectiveType.BOX_ON_TARGET
    elif is_carry:
        objective = ObjectiveType.PICK_AND_PLACE
    elif is_collect:
        objective = ObjectiveType.COLLECT_ALL
    elif has_key_door and not has_goal_word and not is_shoot:
        objective = ObjectiveType.OPEN_DOOR          # the door IS the win, no goal tile
    else:
        objective = ObjectiveType.REACH_GOAL
    door_is_win = objective == ObjectiveType.OPEN_DOOR
    box_is_win = objective == ObjectiveType.BOX_ON_TARGET

    shoot_enemies = (is_shoot and _has(text, "guard", "sentry", "turret", "monster",
                     "enemy", "drone", "robot", "chaser", "hunter", "pursuer")
                     and "switch" not in text)
    n_switches = 1 if (is_shoot and not shoot_enemies) else 0
    aim_mode = "turret" if is_shoot else "still"     # ranged levels fire from a turret
    # a MOVING shootable guard needs a timed lead shot (patrol paces / chase hunts)
    guard_motion = "still"
    if shoot_enemies:
        if _has(text, "chase", "chasing", "hunt", "hunting", "following", "homing",
                "chaser", "pursuing"):
            guard_motion = "chase"
        elif _has(text, "patrol", "patrolling", "moving", "pacing", "roaming",
                  "wandering", "marching"):
            guard_motion = "patrol"

    # what a (non-shooting) patrol guard should protect — steers _patrol_anchor_cell
    if _has(text, "coin", "gem", "pickup"):
        guard_target = "coin"
    elif _has(text, "key", "lock"):
        guard_target = "key"
    elif _has(text, "door", "gate"):
        guard_target = "door"
    else:
        guard_target = "goal"

    # --- mechanics ------------------------------------------------------- #
    n_keys = rng.randint(1, 2) if has_key_door else 0
    if door_is_win:
        n_keys = max(n_keys, 1)
        if _has(text, "two", "both", "three"):       # multi-door dungeon
            n_keys = max(n_keys, 2)
    # "plate" is a button ONLY when it isn't a box's shove target; "switch" isn't a
    # button when it's the shot target.
    n_buttons = rng.randint(1, 1) if (_has(text, "button", "lever")
                                      or ("switch" in text and not is_shoot)
                                      or ("plate" in text and not box_on_plate)) else 0
    n_hazards = rng.randint(3, 6) if _has(text, "hazard", "lava", "trap", "spike", "danger", "fire") else 0
    n_boxes = rng.randint(1, 2) if box_verb else 0
    if box_is_win:
        n_boxes = max(n_boxes, 1)
    n_enemies = rng.randint(1, 2) if _has(text, "enemy", "enemies", "guard", "monster", "patrol") else 0
    n_teleporters = rng.randint(1, 1) if _has(text, "teleport", "portal", "warp") else 0
    n_ice = rng.randint(2, 4) if _has(text, "ice", "icy", "slippery", "frozen", "slick", "slide") else 0
    n_mud = rng.randint(2, 3) if _has(text, "mud", "muddy", "swamp", "bog", "sludge", "marsh") else 0

    # reactive (homing) enemy instead of a fixed patrol
    enemy_chase = _has(text, "chase", "hunt", "pursue", "seek", "hunter", "chaser", "stalk", "homing")
    if enemy_chase:
        n_enemies = 1                # capped: 1 chaser keeps the complete BFS tractable
        template = Template.OPEN     # chase needs DETOUR ROOM to be load-bearing (a maze has none)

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
    if (not door_is_win and not box_is_win
            and _has(text, " then", "after ", "first ", "quest", "step", "finally", "once you")):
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
        guard_motion=guard_motion, guard_target=guard_target, aim_mode=aim_mode,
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

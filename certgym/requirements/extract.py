"""command -> RequirementDAG (deterministic, keyword/rule based).

A stricter, auditable sibling of ``generation/mock.py``'s parser — but it emits
*requirements* (what a coherent level must contain AND make load-bearing), not
generator knobs. No RNG, no wall-clock: same command => same DAG.

Each ``Requirement`` carries whether it ``must`` be load-bearing (necessary to
the solution) and whether the intent is ``unsatisfiable`` under the substrate's
semantics (e.g. "cross the lava" when grid hazards are instant death). The
coherence audit (``checks/coherence.py``) consumes these against a materialized
``Level``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple

from ..dsl.schema import Substrate


class RequirementKind(str, Enum):
    REACH_GOAL = "reach_goal"
    KEY_GATES_DOOR = "key_gates_door"
    BUTTON_GATES_DOOR = "button_gates_door"
    BOX_PUSH = "box_push"
    HAZARD_PRESENT = "hazard_present"
    PATROL_ENEMY = "patrol_enemy"
    CHASE_ENEMY = "chase_enemy"
    TELEPORTER_USED = "teleporter_used"
    COLLECT_N = "collect_n"
    CARRY_ITEM = "carry_item"
    MULTI_ROOM = "multi_room"
    STAGE_ORDER = "stage_order"       # a staged quest whose stages must be a real ordered sequence
    ICE_PRESENT = "ice_present"       # slide terrain the solution must ride
    MUD_PRESENT = "mud_present"       # slow terrain a required crossing must pass
    SHOOT_TARGET = "shoot_target"     # a fired ray must neutralise a gating switch/guard (aim-shoot)


@dataclass(frozen=True)
class Requirement:
    kind: RequirementKind
    count: Optional[int] = None          # explicit count if the prompt named one
    load_bearing: bool = True            # must this be necessary to the solution?
    unsatisfiable: bool = False          # intent can't be met under substrate semantics
    note: str = ""
    depends_on: Tuple[RequirementKind, ...] = ()


@dataclass(frozen=True)
class RequirementDAG:
    command: str
    requirements: Tuple[Requirement, ...]
    stages: Tuple[Tuple[RequirementKind, ...], ...] = ()

    def get(self, kind: RequirementKind) -> Optional[Requirement]:
        return next((r for r in self.requirements if r.kind == kind), None)

    def kinds(self):
        return frozenset(r.kind for r in self.requirements)

    def ordered_stages(self) -> Tuple[Tuple[RequirementKind, ...], ...]:
        return self.stages


# --------------------------------------------------------------------------- #
# keyword vocab (curated; the audit's ground truth)                            #
# --------------------------------------------------------------------------- #
_NUMS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4,
         "five": 5, "six": 6, "seven": 7, "eight": 8}

_KEY = ("key", "keys", "keycard", "unlock", "locked door", "lock")
_DOOR = ("door", "doors")
_BUTTON = ("button", "switch", "lever", "pressure plate", "plate", "gate")
_BOX = ("push", "sokoban", "crate", "crates", "box", "boxes", "block", "blocks", "shove")
_HAZARD = ("lava", "hazard", "hazards", "spike", "spikes", "trap", "traps",
           "fire", "danger", "pit", "acid", "poison")
_CROSS = ("cross", "through", "across", "wade", "traverse", "over the")
_CHASE = ("chase", "chases", "chased", "chasing", "chaser", "hunt", "hunts",
          "hunting", "hunter", "pursue", "pursuing", "seek", "stalk", "homing",
          "following", "follows")
_ENEMY = ("enemy", "enemies", "guard", "guards", "patrol", "patrolling",
          "monster", "sentry", "robber", "soldier", "zombie", "ghost",
          "guardian", "drone")
_TELE = ("teleport", "teleporter", "portal", "warp")
_SHOOT = ("shoot", "shot", "fire at", "fire a", "gun ", "gun down", "laser",
          "blast", "snipe", "aim at", "aim and", "ranged")
_ICE = ("ice", "icy", "slippery", "frozen", "slick", "slide")
_MUD = ("mud", "muddy", "swamp", "bog", "sludge", "marsh", "quagmire")
_COLLECT = ("collect", "gather", "coins", "coin", "gems", "gem", "pickups",
            "pickup", "every ", "all the")
_CARRY = ("carry", "deliver", "bring", "pick-and-place", "pick and place",
          "package", "transport", "haul", " can ", "drop point", "drop-off")
_ROOMS = ("rooms", "multi-room", "dungeon", "chambers", "chamber")
_GOAL = ("exit", "goal", "reach", "escape", "way out", "the end", "finish",
         "get out", "reach the")
_STAGE = (" then", "after ", "first ", "finally", "once you", " next ", "afterwards")


_WORD_RE: dict = {}


def _has(text: str, *words: str) -> bool:
    """Whole-word (boundary-aware) match — so 'all the' doesn't fire on 'h-ALL-THE-n',
    'lock' on 'b-LOCK-ing', or 'fire' on 'camp-FIRE'-style substrings. Still fully
    deterministic (the coherence gate's auditable ground truth); no LLM in the certify
    path. Multi-word phrases and trailing-space vocab entries are handled by stripping
    + \\b anchors."""
    for w in words:
        w = w.strip()
        pat = _WORD_RE.get(w)
        if pat is None:
            pat = _WORD_RE[w] = re.compile(r"\b" + re.escape(w) + r"\b")
        if pat.search(text):
            return True
    return False


def _count_for(text: str, *nouns: str) -> Optional[int]:
    """Largest explicit count that directly qualifies one of ``nouns``
    (e.g. 'two doors' -> 2). None if no number qualifies them."""
    best = None
    for num_word, val in _NUMS.items():
        if num_word in ("a", "an", "one"):
            continue  # articles are not informative counts
        for noun in nouns:
            if f"{num_word} {noun}" in text:
                best = max(best or 0, val)
    return best


# --------------------------------------------------------------------------- #
# extraction                                                                   #
# --------------------------------------------------------------------------- #
def extract(command: str, substrate: Substrate = Substrate.GRID) -> RequirementDAG:
    text = f" {command.lower()} "
    return _extract_grid(command, text)


def _extract_grid(command: str, text: str) -> RequirementDAG:
    reqs = []

    # aim-and-shoot intent: the mouse-delta channel. When shooting is requested the
    # "switch"/"guard" noun is the SHOT TARGET, not a foot-pressed button / a patrol —
    # so suppress those misfires and emit the ranged requirement instead.
    is_shoot = _has(text, *_SHOOT)
    if is_shoot:
        reqs.append(Requirement(RequirementKind.SHOOT_TARGET,
                                note="a fired ray (mouse-delta aim) must neutralise the gating switch/guard"))

    # When shooting, "door" is the switch-controlled door the SHOT opens (no key), and
    # v1 ranged levels carry no keys — so a shooting prompt never demands a key-gated
    # door. (Also dodges the "b-lock-ing" substring false-match.)
    has_key = (_has(text, *_KEY) or _has(text, *_DOOR)) and not is_shoot

    # "block(ing)" often means a guard OBSTRUCTING (not a sokoban box) in shot prompts;
    # only an explicit box/crate word triggers BOX_PUSH when shooting. Computed BEFORE
    # the button check so a "plate" that is a box's DESTINATION isn't misread as a button.
    box_hit = _has(text, "push", "sokoban", "crate", "crates", "box", "boxes", "shove") \
        or (_has(text, "block") and not _has(text, "blocks", "blocking", "blocked") and not is_shoot)
    plate_is_target = box_hit and _has(text, "plate")          # box-onto-plate, not a button

    has_button = (_has(text, "button", "lever", "pressure plate")
                  or (_has(text, "plate") and not plate_is_target)
                  or ("switch" in text and not is_shoot))
    # "gate" alone is button-ish only when a button verb is present
    if not has_button and "gate" in text and _has(text, "press", "step on", "stand on"):
        has_button = True

    if has_button:
        reqs.append(Requirement(RequirementKind.BUTTON_GATES_DOOR,
                                count=_count_for(text, "button", "buttons", "gate", "gates"),
                                note="button must open a door that gates the objective"))
    elif has_key:
        reqs.append(Requirement(RequirementKind.KEY_GATES_DOOR,
                                count=_count_for(text, "key", "keys", "door", "doors"),
                                note="key must be required to pass a gating door"))

    if box_hit:
        reqs.append(Requirement(RequirementKind.BOX_PUSH,
                                note="a box must block the path and require pushing"))

    # "fire" is a SHOOT verb here, not lava — only real hazard words (or 'fire' with no
    # shooting intent) demand a load-bearing hazard.
    hazard_hit = _has(text, "lava", "hazard", "hazards", "spike", "spikes", "trap", "traps",
                      "danger", "pit", "acid", "poison") or (_has(text, "fire") and not is_shoot)
    if hazard_hit:
        unsat = _has(text, *_CROSS)
        reqs.append(Requirement(
            RequirementKind.HAZARD_PRESENT, load_bearing=True, unsatisfiable=unsat,
            note=("intent wants CROSSING a lethal hazard (unsatisfiable in grid) — "
                  "hazards can only force a detour") if unsat
                 else "hazard should force a detour, not be trivially avoidable"))

    if _has(text, *_CHASE):
        reqs.append(Requirement(RequirementKind.CHASE_ENEMY,
                                note="a homing enemy must threaten the solution path"))
    elif _has(text, *_ENEMY):
        reqs.append(Requirement(RequirementKind.PATROL_ENEMY,
                                note="a patrol must intersect the solution in space-time"))

    if _has(text, *_TELE):
        reqs.append(Requirement(RequirementKind.TELEPORTER_USED,
                                note="the teleporter should be the (near-)shortest route"))

    if _has(text, *_ICE):
        reqs.append(Requirement(RequirementKind.ICE_PRESENT,
                                note="ice must force a slide the solution rides"))
    if _has(text, *_MUD):
        reqs.append(Requirement(RequirementKind.MUD_PRESENT,
                                note="mud must slow a crossing the solution is forced through"))

    is_collect = _has(text, *_COLLECT)
    is_carry = _has(text, *_CARRY)
    if is_collect:
        reqs.append(Requirement(RequirementKind.COLLECT_N,
                                count=_count_for(text, "coins", "gems", "pickups"),
                                note="all target pickups must be collected (objective-enforced)"))
    if is_carry:
        reqs.append(Requirement(RequirementKind.CARRY_ITEM,
                                note="the item must be carried to the target (objective-enforced)"))

    if _has(text, *_ROOMS):
        reqs.append(Requirement(RequirementKind.MULTI_ROOM, load_bearing=False,
                                note="multiple rooms present (structural, not necessarily gating)"))

    # REACH_GOAL: present when the prompt names an exit/goal, OR as a fallback when
    # no primary terminal objective governs the win. The primary terminals now include
    # door-is-win (open the door, no exit word) and box-onto-plate — for those the win
    # is the door/plate itself, so the fallback goal tile must NOT be demanded (a
    # door-is-win level has no goal, and a phantom REACH_GOAL would read as MISSING).
    wants_goal = _has(text, *_GOAL)
    door_is_win = has_key and not wants_goal and not box_hit and not is_collect and not is_carry
    box_is_win = plate_is_target and not wants_goal
    if wants_goal or not (is_collect or is_carry or door_is_win or box_is_win):
        reqs.append(Requirement(RequirementKind.REACH_GOAL, load_bearing=wants_goal,
                                note="agent must stand on the goal tile"))

    # staged order: a sequencing cue makes the gate/collect precede the goal.
    stages: Tuple[Tuple[RequirementKind, ...], ...] = ()
    if _has(text, *_STAGE) and any(r.kind == RequirementKind.REACH_GOAL for r in reqs):
        gate_kinds = tuple(r.kind for r in reqs if r.kind != RequirementKind.REACH_GOAL)
        if gate_kinds:
            stages = (gate_kinds, (RequirementKind.REACH_GOAL,))
            reqs.append(Requirement(RequirementKind.STAGE_ORDER,
                                    note="each stage of the quest must add real work (no trivial stage)"))

    return RequirementDAG(command=command, requirements=tuple(reqs), stages=stages)

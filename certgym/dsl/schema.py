"""The DSL: the single source of truth for an environment.

Two levels of representation:

* ``EnvSpec`` — the *high-level intent* an LLM emits (a template + typed knobs).
  This is what the generator produces and what structured-output validates against.
* ``Level`` — the *concrete, materialised* environment (an explicit tile grid plus
  placed entities) that the engine actually runs and the oracle searches.

``compose.materialize(EnvSpec) -> Level`` is the deterministic, seeded bridge
between them. Keeping intent and layout separate is the whole reliability trick:
the LLM owns *what the env is about*; code owns *that the layout is structurally
valid*.

Everything here is plain data (frozen dataclasses + str enums) so it is trivially
hashable, serialisable, and comparable — which is what makes determinism,
persistence and diversity-metrics cheap.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from typing import Dict, List, Optional, Tuple

Pos = Tuple[int, int]  # (x, y): x = column 0..width-1, y = row 0..height-1


# --------------------------------------------------------------------------- #
# Vocabulary (the "fence": a fixed, closed set of primitives)                  #
# --------------------------------------------------------------------------- #
class Substrate(str, Enum):
    GRID = "grid"
    PLATFORMER = "platformer"


class ObjectiveType(str, Enum):
    REACH_GOAL = "reach_goal"        # agent stands on the goal tile
    COLLECT_ALL = "collect_all"      # every pickup has been collected
    PICK_AND_PLACE = "pick_and_place"  # the item has been carried onto the target


class Template(str, Enum):
    """Procedural layout families. Each is a deterministic generator function."""
    OPEN = "open"            # open room, sparse random walls
    MAZE = "maze"            # perfect/backtracker maze
    ROOMS = "rooms"          # several rooms joined by doorways
    CORRIDORS = "corridors"  # corridor-and-junction grid


# Mechanics are *derived* from what actually ends up in a Level (never trusted
# from the LLM), so coverage metrics reflect ground truth.
class Mechanic(str, Enum):
    WALLS = "walls"
    HAZARDS = "hazards"
    DOORS_KEYS = "doors_keys"
    BUTTONS = "buttons"
    PICKUPS = "pickups"
    CARRY = "carry"            # pick-and-place item/target
    BOXES = "boxes"            # sokoban pushing
    ENEMIES = "enemies"        # patrolling deadly entities
    TELEPORTERS = "teleporters"
    MULTI_ROOM = "multi_room"


# --------------------------------------------------------------------------- #
# EnvSpec — the high-level intent the LLM emits                                #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ObjectiveSpec:
    type: ObjectiveType
    count: Optional[int] = None  # COLLECT_ALL: how many pickups (None => all present)


@dataclass(frozen=True)
class RewardSpec:
    """Canonical reward is the sparse goal predicate. The dense fields are LOGGED
    ONLY (a separate data channel for reward-model training) and never enter the
    agent's reward or any optimisation target."""
    sparse_goal_value: float = 1.0
    log_dense: bool = True
    hazard_penalty: float = -1.0   # logged only
    step_penalty: float = -0.01    # logged only
    progress_weight: float = 0.1   # logged only (shaped distance delta)


@dataclass(frozen=True)
class GeneratorSpec:
    """A flat, fixed set of knobs — deliberately closed so it maps to a strict
    JSON schema (additionalProperties:false, all fields typed). The LLM fills
    these; ``materialize`` interprets them."""
    template: Template
    width: int
    height: int
    wall_density: float = 0.0   # OPEN template: fraction of interior tiles walled
    n_rooms: int = 1            # ROOMS template
    n_hazards: int = 0
    n_keys: int = 0             # keys (and matching locked doors)
    n_buttons: int = 0          # buttons (and matching button-doors)
    n_pickups: int = 0
    n_boxes: int = 0            # sokoban boxes
    n_enemies: int = 0          # patrolling enemies
    n_teleporters: int = 0      # teleporter PAIRS
    carry_item: bool = False    # place an ITEM + TARGET (pick-and-place)


@dataclass(frozen=True)
class EnvSpec:
    substrate: Substrate
    objective: ObjectiveSpec
    generator: GeneratorSpec
    reward: RewardSpec
    horizon: int
    seed: int
    command: str = ""  # provenance: the text command this was generated from

    # -- serialisation / identity ------------------------------------------- #
    def to_dict(self) -> dict:
        return _enumsafe(asdict(self))

    @staticmethod
    def from_dict(d: dict) -> "EnvSpec":
        return EnvSpec(
            substrate=Substrate(d["substrate"]),
            objective=ObjectiveSpec(
                type=ObjectiveType(d["objective"]["type"]),
                count=d["objective"].get("count"),
            ),
            generator=GeneratorSpec(
                template=Template(d["generator"]["template"]),
                **{k: v for k, v in d["generator"].items() if k != "template"},
            ),
            reward=RewardSpec(**d["reward"]),
            horizon=d["horizon"],
            seed=d["seed"],
            command=d.get("command", ""),
        )

    def spec_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha1(payload).hexdigest()[:12]

    def with_seed(self, seed: int) -> "EnvSpec":
        return replace(self, seed=seed)


# --------------------------------------------------------------------------- #
# Level — the concrete, materialised environment                              #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Key:
    pos: Pos
    color: int


@dataclass(frozen=True)
class Door:
    pos: Pos
    color: int             # matching key color; ignored if button_controlled
    button_controlled: bool = False


@dataclass(frozen=True)
class Enemy:
    """Patrols ``path`` (a cycle of cells) deterministically.
    position(t) = path[(t + offset) % len(path)]."""
    path: Tuple[Pos, ...]
    offset: int = 0

    def position_at(self, t: int) -> Pos:
        return self.path[(t + self.offset) % len(self.path)]

    @property
    def period(self) -> int:
        return len(self.path)


@dataclass(frozen=True)
class Teleporter:
    a: Pos
    b: Pos


@dataclass(frozen=True)
class Level:
    """A fully-resolved environment. All positions are within [0,width)x[0,height).
    Frozen + tuple-typed so it hashes and serialises trivially."""
    width: int
    height: int
    agent_start: Pos
    walls: Tuple[Pos, ...] = ()
    hazards: Tuple[Pos, ...] = ()
    goal: Optional[Pos] = None
    keys: Tuple[Key, ...] = ()
    doors: Tuple[Door, ...] = ()
    buttons: Tuple[Pos, ...] = ()
    pickups: Tuple[Pos, ...] = ()
    item: Optional[Pos] = None      # carriable item (pick-and-place)
    target: Optional[Pos] = None    # drop target
    boxes: Tuple[Pos, ...] = ()
    enemies: Tuple[Enemy, ...] = ()
    teleporters: Tuple[Teleporter, ...] = ()
    objective: ObjectiveSpec = field(default_factory=lambda: ObjectiveSpec(ObjectiveType.REACH_GOAL))
    reward: RewardSpec = field(default_factory=RewardSpec)
    horizon: int = 200
    seed: int = 0

    # -- convenience -------------------------------------------------------- #
    def in_bounds(self, p: Pos) -> bool:
        return 0 <= p[0] < self.width and 0 <= p[1] < self.height

    @property
    def wall_set(self):
        return frozenset(self.walls)

    @property
    def hazard_set(self):
        return frozenset(self.hazards)

    def enemy_period_lcm(self) -> int:
        p = 1
        for e in self.enemies:
            p = _lcm(p, e.period)
        return p


def derive_mechanics(level: Level) -> List[Mechanic]:
    """Ground-truth mechanic set present in a Level (used by coverage metrics)."""
    m: List[Mechanic] = []
    if level.walls:
        m.append(Mechanic.WALLS)
    if level.hazards:
        m.append(Mechanic.HAZARDS)
    if level.keys or any(not d.button_controlled for d in level.doors):
        m.append(Mechanic.DOORS_KEYS)
    if level.buttons:
        m.append(Mechanic.BUTTONS)
    if level.pickups:
        m.append(Mechanic.PICKUPS)
    if level.item is not None:
        m.append(Mechanic.CARRY)
    if level.boxes:
        m.append(Mechanic.BOXES)
    if level.enemies:
        m.append(Mechanic.ENEMIES)
    if level.teleporters:
        m.append(Mechanic.TELEPORTERS)
    return m


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
def _enumsafe(obj):
    if isinstance(obj, dict):
        return {k: _enumsafe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_enumsafe(v) for v in obj]
    if isinstance(obj, Enum):
        return obj.value
    return obj


def _lcm(a: int, b: int) -> int:
    from math import gcd
    return a * b // gcd(a, b) if a and b else 0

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
    DUNGEON = "dungeon"                  # a linear chain of grid rooms (screen-per-room)
    PHYSICS_DUNGEON = "physics_dungeon"  # a linear chain of platformer rooms


class ObjectiveType(str, Enum):
    REACH_GOAL = "reach_goal"        # agent stands on the goal tile
    COLLECT_ALL = "collect_all"      # every pickup has been collected
    PICK_AND_PLACE = "pick_and_place"  # the item has been carried onto the target
    COLLECT_KEY = "collect_key"      # a key of color `ref` has been collected
    PRESS_BUTTON = "press_button"    # the button-controlled door(s) are open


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
    """Doubles as a high-level objective AND as a single sub-goal *leaf* inside a
    staged quest (see ``Level.stages``)."""
    type: ObjectiveType
    count: Optional[int] = None  # COLLECT_ALL: how many pickups (None => all present)
    ref: Optional[int] = None    # COLLECT_KEY: key color; else unused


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
    enemy_chase: bool = False   # enemies HOME IN on the agent (reactive, not patrol)
    backtrack: float = 0.0      # DUNGEON: prob a room's key lives one room back (0 => forward-linear)


@dataclass(frozen=True)
class EnvSpec:
    substrate: Substrate
    objective: ObjectiveSpec
    generator: GeneratorSpec
    reward: RewardSpec
    horizon: int
    seed: int
    command: str = ""  # provenance: the text command this was generated from
    # optional staged quest (see Level.stages); empty => single-objective env
    stages: Tuple[Tuple[ObjectiveSpec, ...], ...] = ()

    # -- serialisation / identity ------------------------------------------- #
    def to_dict(self) -> dict:
        return _enumsafe(asdict(self))

    @staticmethod
    def from_dict(d: dict) -> "EnvSpec":
        def _leaf(x: dict) -> ObjectiveSpec:
            return ObjectiveSpec(type=ObjectiveType(x["type"]),
                                 count=x.get("count"), ref=x.get("ref"))
        return EnvSpec(
            substrate=Substrate(d["substrate"]),
            objective=_leaf(d["objective"]),
            generator=GeneratorSpec(
                template=Template(d["generator"]["template"]),
                **{k: v for k, v in d["generator"].items() if k != "template"},
            ),
            reward=RewardSpec(**d["reward"]),
            horizon=d["horizon"],
            seed=d["seed"],
            command=d.get("command", ""),
            stages=tuple(tuple(_leaf(l) for l in stage) for stage in d.get("stages", ())),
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
    """A deterministic adversary in one of two modes:

    * ``patrol`` — cycles ``path``: position(t) = path[(t+offset) % len(path)].
      A pure function of ``t``, so the oracle safely folds ``t -> t mod P``.
    * ``chase`` — homes in on the agent from ``start`` (memoryless, deterministic).
      Its live position is *genuine engine state* (carried in ``snapshot`` and
      NEVER folded), because it depends on the agent's trajectory, not on ``t``.
    """
    path: Tuple[Pos, ...] = ()
    offset: int = 0
    mode: str = "patrol"            # "patrol" | "chase"
    start: Optional[Pos] = None     # chase: initial cell
    aggro: int = 6                  # chase: line-of-sight range (Manhattan)

    def position_at(self, t: int) -> Pos:
        return self.path[(t + self.offset) % len(self.path)]

    @property
    def period(self) -> int:
        return len(self.path)

    @property
    def is_chase(self) -> bool:
        return self.mode == "chase"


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
    # A staged quest: an ordered tuple of stages, each a conjunction (all_of) of
    # sub-goal leaves. Empty => the single-stage/single-leaf degenerate case, i.e.
    # exactly ``objective``. ``objective`` stays the HEADLINE leaf (last stage's
    # representative) so single-objective readers keep working unchanged.
    stages: Tuple[Tuple[ObjectiveSpec, ...], ...] = ()
    reward: RewardSpec = field(default_factory=RewardSpec)
    horizon: int = 200
    seed: int = 0

    # -- convenience -------------------------------------------------------- #
    def resolved_stages(self) -> Tuple[Tuple[ObjectiveSpec, ...], ...]:
        """The quest as stages. Degenerate (no ``stages``) => one stage holding
        the single headline ``objective`` — reduces to today's semantics."""
        return self.stages if self.stages else ((self.objective,),)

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

    def patrol_period_lcm(self) -> int:
        """LCM of PATROL periods only. Chase enemies are excluded — they carry no
        period (their state is tracked live), and a zero would corrupt the LCM."""
        p = 1
        for e in self.enemies:
            if not e.is_chase:
                p = _lcm(p, e.period)
        return p


# --------------------------------------------------------------------------- #
# Dungeon — a chain of grid rooms (the DUNGEON substrate's concrete level)      #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RoomLink:
    """A one-way doorway: stepping onto ``from_tile`` in room ``from_room`` warps
    the agent to ``to_tile`` in room ``to_room``. Bidirectional passages are just
    two links. Analogous to a cross-room teleporter."""
    from_room: int
    from_tile: Pos
    to_room: int
    to_tile: Pos


@dataclass(frozen=True)
class Dungeon:
    """A screen-per-room world: a tuple of grid ``Level`` rooms joined by
    ``RoomLink`` doorways. The agent occupies one room at a time; only the goal
    room carries the real ``goal``. Shared inventory (keys) is tracked live by the
    engine, not stored here. Flows through the substrate-agnostic pipeline exactly
    like a grid ``Level`` or a ``PlatformerLevel`` (duck-typed)."""
    rooms: Tuple[Level, ...]
    links: Tuple[RoomLink, ...]
    start_room: int = 0
    goal_room: int = 0
    width: int = 0            # uniform room dims (all rooms share these in v1)
    height: int = 0
    horizon: int = 400
    seed: int = 0

    def resolved_stages(self) -> Tuple[Tuple[ObjectiveSpec, ...], ...]:
        """One pseudo-stage per room, so the degeneracy floor
        (``min_solution_len * n_stages``) scales with dungeon length — a dungeon
        can't ship on a witness that skips rooms. Only ``len()`` is read."""
        leaf = (ObjectiveSpec(ObjectiveType.REACH_GOAL),)
        return tuple(leaf for _ in self.rooms)


def derive_mechanics(level) -> List[Mechanic]:
    """Ground-truth mechanic set present in a level (used by coverage metrics).
    Polymorphic over substrates: a progression (grid ``Dungeon`` or a physics
    dungeon) unions its rooms' mechanics + MULTI_ROOM; a grid ``Level`` uses the
    field checks below; a platformer level is duck-typed by its attributes (kept
    import-free so this DSL module never imports the engine)."""
    rooms = getattr(level, "rooms", None)
    if rooms is not None:  # any screen-per-room progression
        seen: List[Mechanic] = [Mechanic.MULTI_ROOM]
        for room in rooms:
            for mech in derive_mechanics(room):
                if mech not in seen:
                    seen.append(mech)
        return seen
    if not isinstance(level, Level):  # a platformer level (continuous)
        pm: List[Mechanic] = []
        if getattr(level, "platforms", ()):
            pm.append(Mechanic.WALLS)
        if getattr(level, "lava", ()):
            pm.append(Mechanic.HAZARDS)
        if getattr(level, "coins", ()):
            pm.append(Mechanic.PICKUPS)
        if getattr(level, "keys", ()) or getattr(level, "doors", ()):
            pm.append(Mechanic.DOORS_KEYS)
        if getattr(level, "enemies", ()):
            pm.append(Mechanic.ENEMIES)
        return pm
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

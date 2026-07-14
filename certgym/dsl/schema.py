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

from .entities import EnemyKind

Pos = Tuple[int, int]  # (x, y): x = column 0..width-1, y = row 0..height-1


# --------------------------------------------------------------------------- #
# Vocabulary (the "fence": a fixed, closed set of primitives)                  #
# --------------------------------------------------------------------------- #
class Substrate(str, Enum):
    GRID = "grid"
    PLATFORMER = "platformer"
    HEADING = "heading"              # aim/steer/throw physics (mouse-delta channel)


class ObjectiveType(str, Enum):
    REACH_GOAL = "reach_goal"        # agent stands on the goal tile
    COLLECT_ALL = "collect_all"      # every pickup has been collected
    PICK_AND_PLACE = "pick_and_place"  # the item has been carried onto the target
    COLLECT_KEY = "collect_key"      # a key of color `ref` has been collected
    PRESS_BUTTON = "press_button"    # the button-controlled door(s) are open
    SHOOT_TARGET = "shoot_target"    # a fired ray neutralised the ranged target (grid aim-shoot)
    HIT_TARGET = "hit_target"        # a launched projectile struck the target (heading)
    LAND_IN_ZONE = "land_in_zone"    # a lofted throw landed in the zone (heading, top-down)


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
    ICE = "ice"                   # slide terrain
    MUD = "mud"                   # slow terrain
    RANGED = "ranged"             # aim-and-shoot: mouse-delta aim + FIRE at a switch/guard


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
class HeadingSpec:
    """The genuinely-new physics knobs the `heading` substrate needs (no grid
    analog). Nested optionally on ``GeneratorSpec`` so grid/platformer specs are
    byte-identical (see ``EnvSpec.to_dict``). All defaulted; the offline mock and
    the strict LLM schema both fill these."""
    world_plane: str = "sideview"       # sideview | topdown_loft | topdown_arena — the family selector
    control_mode: str = "launch"        # reserved (the launcher-vs-mobile split is driven by world_plane)
    projectile_mode: str = "ballistic"  # ballistic (side-view arc) | lofted (fake-z) | straight (arena bullet)
    gravity: float = 900.0              # px/s^2 (down); 0 for topdown_flat
    wind: float = 0.0                   # signed constant horizontal accel on the projectile
    power_max: float = 760.0            # launch-speed cap = aim-envelope size
    target_size: str = "medium"         # small | medium | large (hit-tolerance tier)
    target_motion: str = "static"       # static | patrol (time-deterministic moving enemy)
    chaser: bool = False                # arena only: spawn a reactive chaser (<=1)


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
    n_ice: int = 0              # floor family: ice (slide) tiles
    n_mud: int = 0              # floor family: mud (slow) tiles
    # aim-and-shoot (grid mouse-delta channel); default off => dropped from to_dict
    # so pre-ranged grid specs hash identically (from_dict defaults them back).
    n_switches: int = 0         # shootable remote switches (each opens a keyless door)
    shoot_enemies: bool = False # a guard the agent must SHOOT (objective/gate)
    guard_motion: str = "still" # still | patrol | chase — a MOVING guard needs a timed lead shot
    # heading substrate only; None for grid/platformer (dropped from to_dict so
    # existing spec_hash values are unchanged)
    heading: Optional["HeadingSpec"] = None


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
        d = _enumsafe(asdict(self))
        # Keep grid/platformer specs byte-identical: only heading specs carry the
        # nested `heading` block, so drop it when absent (preserves spec_hash).
        if self.generator.heading is None:
            d["generator"].pop("heading", None)
        # Same for the floor-family knobs — drop when unused so pre-floor grid specs
        # hash identically (from_dict defaults them back to 0).
        if self.generator.n_ice == 0:
            d["generator"].pop("n_ice", None)
        if self.generator.n_mud == 0:
            d["generator"].pop("n_mud", None)
        # Aim-and-shoot knobs: drop when unused so pre-ranged grid specs hash identically.
        if self.generator.n_switches == 0:
            d["generator"].pop("n_switches", None)
        if not self.generator.shoot_enemies:
            d["generator"].pop("shoot_enemies", None)
        if self.generator.guard_motion == "still":
            d["generator"].pop("guard_motion", None)
        return d

    @staticmethod
    def from_dict(d: dict) -> "EnvSpec":
        def _leaf(x: dict) -> ObjectiveSpec:
            return ObjectiveSpec(type=ObjectiveType(x["type"]),
                                 count=x.get("count"), ref=x.get("ref"))
        gen = dict(d["generator"])
        gen.pop("template", None)
        hd = gen.pop("heading", None)
        return EnvSpec(
            substrate=Substrate(d["substrate"]),
            objective=_leaf(d["objective"]),
            generator=GeneratorSpec(
                template=Template(d["generator"]["template"]),
                heading=(HeadingSpec(**hd) if hd else None),
                **gen,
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
    color: int             # matching key color; ignored if button/switch_controlled
    button_controlled: bool = False
    switch_controlled: bool = False   # opens only when its matching Switch is SHOT


@dataclass(frozen=True)
class Switch:
    """A remote switch the agent opens by SHOOTING it (never by walking onto it).
    When a fired ray reaches ``pos``, every ``switch_controlled`` door whose color
    equals ``ref`` opens. This is the grid analog of a button, triggered through the
    mouse-delta aim channel instead of by tile entry."""
    pos: Pos
    ref: int = 0           # matches Door.color of the door(s) it opens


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
    kind: EnemyKind = EnemyKind.PATROL   # PATROL (time-deterministic) | CHASE (agent-reactive)
    start: Optional[Pos] = None     # chase: initial cell
    aggro: int = 6                  # chase: line-of-sight range (Manhattan)

    def position_at(self, t: int) -> Pos:
        return self.path[(t + self.offset) % len(self.path)]

    @property
    def period(self) -> int:
        return len(self.path)

    @property
    def is_chase(self) -> bool:
        return self.kind is EnemyKind.CHASE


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
    # Floor family (terrain effects). Appended at the end so positional Level
    # construction is unaffected. ICE = slide (hybrid: the agent keeps moving in the
    # entry direction until it reaches non-ice floor OR a wall/obstacle). MUD = slow
    # (a step INTO mud costs 2 ticks). Both are pure functions of terrain, so the
    # oracle stays complete and witnesses stay reproducible.
    ice: Tuple[Pos, ...] = ()
    mud: Tuple[Pos, ...] = ()
    # Aim-and-shoot (grid mouse-delta channel). Appended at the end so positional
    # Level construction is unaffected and every existing Level is byte-identical.
    # ``switches`` are shootable remote switches; ``shoot_enemies`` makes standing
    # enemies neutralisable by a ray (a "guard" you must shoot to pass). ``aim_max``
    # is the aim-vector envelope K: each of dx,dy nudges within [-K, K]. A level is
    # "ranged" iff it has switches OR shoot_enemies — only then are AIM_*/FIRE legal.
    switches: Tuple[Switch, ...] = ()
    shoot_enemies: bool = False
    aim_max: int = 5

    # -- convenience -------------------------------------------------------- #
    def is_ranged(self) -> bool:
        return bool(self.switches) or self.shoot_enemies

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

    @property
    def ice_set(self):
        return frozenset(self.ice)

    @property
    def mud_set(self):
        return frozenset(self.mud)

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
    if level.ice:
        m.append(Mechanic.ICE)
    if level.mud:
        m.append(Mechanic.MUD)
    if level.is_ranged():
        m.append(Mechanic.RANGED)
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

"""Strict JSON Schema for the *generatable* part of an EnvSpec.

Fed verbatim to the LLM as an OpenAI structured-output schema. ``strict`` mode
requires every property to be listed in ``required`` and ``additionalProperties``
to be false, so "syntactically malformed spec" becomes impossible by
construction — that is our Layer-1 (schema conformance) certification, for free.

The LLM emits objective + generator + reward + horizon. We inject substrate,
seed and command ourselves (determinism and provenance are ours to control).
"""

from __future__ import annotations

from typing import Optional

from .schema import (
    EnvSpec,
    GeneratorSpec,
    HeadingSpec,
    ObjectiveSpec,
    ObjectiveType,
    RewardSpec,
    Substrate,
    Template,
)


# The grid/platformer quest objectives — the classic five. Kept explicit (not
# `[t.value for t in ObjectiveType]`) so that adding a heading objective
# (hit_target) to the shared enum does NOT leak into the grid LLM schema.
_GRID_OBJECTIVES = [
    ObjectiveType.REACH_GOAL, ObjectiveType.COLLECT_ALL, ObjectiveType.PICK_AND_PLACE,
    ObjectiveType.COLLECT_KEY, ObjectiveType.PRESS_BUTTON,
]


def _int(desc: str, minimum: int = 0, maximum: Optional[int] = None) -> dict:
    d = {"type": "integer", "description": desc, "minimum": minimum}
    if maximum is not None:
        d["maximum"] = maximum
    return d


def _num(desc: str, minimum=0.0, maximum=1.0) -> dict:
    return {"type": "number", "description": desc, "minimum": minimum, "maximum": maximum}


def _reward_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "sparse_goal_value": {"type": "number", "description": "Reward on goal (usually 1.0).", "minimum": 0.0, "maximum": 100.0},
            "log_dense": {"type": "boolean", "description": "Whether to LOG a dense channel (never trains)."},
            "hazard_penalty": {"type": "number", "description": "Logged-only hazard penalty.", "minimum": -10.0, "maximum": 0.0},
            "step_penalty": {"type": "number", "description": "Logged-only per-step penalty.", "minimum": -1.0, "maximum": 0.0},
            "progress_weight": {"type": "number", "description": "Logged-only shaping weight.", "minimum": 0.0, "maximum": 1.0},
        },
        "required": ["sparse_goal_value", "log_dense", "hazard_penalty", "step_penalty", "progress_weight"],
    }


def _heading_schema() -> dict:
    """Strict schema for the HEADING substrate (Family 1: side-view aim-launch). The
    LLM controls only the physics knobs; the objective is always hit_target and the
    target is placed hittable-by-construction by the generator. Kept intentionally
    small so structured output rarely needs the repair loop."""
    heading = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "world_plane": {"type": "string", "enum": ["sideview", "topdown_loft"],
                            "description": "sideview = a real-gravity arc that must HIT a target "
                            "(archery/cannon). topdown_loft = a top-down lofted throw that must "
                            "LAND in a zone (cornhole/beanbag/lob into the hole)."},
            "target_size": {"type": "string", "enum": ["small", "medium", "large"],
                            "description": "Hit/land tolerance: small = a precise sniper shot, large = easy."},
            "target_motion": {"type": "string", "enum": ["static", "patrol"],
                              "description": "static = fixed target. patrol = a time-deterministic "
                              "MOVING target you must lead/time (sideview only; use static for topdown_loft)."},
            "wind": {"type": "number", "minimum": -120.0, "maximum": 120.0,
                     "description": "Constant horizontal wind on the projectile (px/s^2). 0 = calm; "
                     "nonzero makes the shot need wind compensation."},
            "gravity": {"type": "number", "minimum": 400.0, "maximum": 1400.0,
                        "description": "Downward gravity (px/s^2). ~520 = floaty/moon, ~1240 = heavy."},
            "power_max": {"type": "number", "minimum": 500.0, "maximum": 1000.0,
                          "description": "Launch-speed cap = size of the aim envelope."},
        },
        "required": ["world_plane", "target_size", "target_motion", "wind", "gravity", "power_max"],
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "heading": heading,
            "reward": _reward_schema(),
            "horizon": _int("Max steps before timeout (120-400).", minimum=120, maximum=400),
        },
        "required": ["heading", "reward", "horizon"],
    }


def build_env_schema(substrate: Substrate = Substrate.GRID) -> dict:
    """Return a strict JSON Schema object for the LLM's structured output. The
    default (GRID) reproduces the historical schema byte-for-byte; HEADING gets its
    own small aim-launch schema. PLATFORMER reuses the grid schema (it reinterprets
    the grid knobs), as before."""
    if substrate == Substrate.HEADING:
        return _heading_schema()
    # A sub-goal *leaf*. Flat, typed, strict — no recursion, so structured output
    # still guarantees schema-conformance by construction.
    leaf = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "type": {
                "type": "string",
                "enum": [t.value for t in _GRID_OBJECTIVES],
                "description": "A sub-goal. reach_goal: stand on the goal. collect_all: "
                "gather pickups. pick_and_place: carry the item onto the target. "
                "collect_key: hold a key of color `ref`. press_button: open the button-doors.",
            },
            "count": {
                "type": ["integer", "null"],
                "description": "collect_all only: number of pickups to require (null = all present).",
            },
            "ref": {
                "type": ["integer", "null"],
                "description": "collect_key only: key color 0-3 (null otherwise).",
            },
        },
        "required": ["type", "count", "ref"],
    }
    stage = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "all_of": {
                "type": "array", "minItems": 1, "maxItems": 3, "items": leaf,
                "description": "Sub-goals that must ALL hold to clear this stage.",
            },
        },
        "required": ["all_of"],
    }
    stages_schema = {
        "type": "array", "minItems": 1, "maxItems": 3, "items": stage,
        "description": "The objective as an ORDERED quest: finish stage 1, then stage 2, "
        "... the agent wins only after the last stage. A single stage with a single "
        "sub-goal is a classic objective. Use at most one reach_goal per stage.",
    }

    generator = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "template": {
                "type": "string",
                "enum": [t.value for t in Template],
                "description": "Layout family: open (sparse), maze, rooms, corridors.",
            },
            "width": _int("Grid width in tiles (6-24).", minimum=6, maximum=24),
            "height": _int("Grid height in tiles (6-24).", minimum=6, maximum=24),
            "wall_density": _num("open template: fraction of interior tiles walled (0-0.35).", 0.0, 0.35),
            "n_rooms": _int("rooms template: number of rooms (1-6).", minimum=1, maximum=6),
            "n_hazards": _int("Deadly hazard tiles to scatter (0-12).", maximum=12),
            "n_keys": _int("Key+locked-door pairs (0-4).", maximum=4),
            "n_buttons": _int("Button+door pairs (0-3).", maximum=3),
            "n_pickups": _int("Collectible pickups (0-8).", maximum=8),
            "n_boxes": _int("Sokoban movable boxes (0-4).", maximum=4),
            "n_enemies": _int("Patrolling deadly enemies (0-4).", maximum=4),
            "n_teleporters": _int("Teleporter pairs (0-3).", maximum=3),
            "carry_item": {"type": "boolean", "description": "Place an item+target for pick_and_place."},
            "enemy_chase": {"type": "boolean", "description": "If true, enemies HOME IN on the "
                            "agent (reactive pursuit) instead of patrolling; use for chase/hunt "
                            "themes. Forces a single chaser and a grid <=12x12."},
            "n_ice": _int("Ice (slide) tiles — the agent slides across them (0-6).", maximum=6),
            "n_mud": _int("Mud (slow) tiles — a step into mud costs 2 ticks (0-6).", maximum=6),
        },
        "required": [
            "template", "width", "height", "wall_density", "n_rooms", "n_hazards",
            "n_keys", "n_buttons", "n_pickups", "n_boxes", "n_enemies",
            "n_teleporters", "carry_item", "enemy_chase", "n_ice", "n_mud",
        ],
    }

    reward = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "sparse_goal_value": {"type": "number", "description": "Reward on goal (usually 1.0).", "minimum": 0.0, "maximum": 100.0},
            "log_dense": {"type": "boolean", "description": "Whether to LOG a dense channel (never trains)."},
            "hazard_penalty": {"type": "number", "description": "Logged-only hazard penalty.", "minimum": -10.0, "maximum": 0.0},
            "step_penalty": {"type": "number", "description": "Logged-only per-step penalty.", "minimum": -1.0, "maximum": 0.0},
            "progress_weight": {"type": "number", "description": "Logged-only shaping weight.", "minimum": 0.0, "maximum": 1.0},
        },
        "required": ["sparse_goal_value", "log_dense", "hazard_penalty", "step_penalty", "progress_weight"],
    }

    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "stages": stages_schema,
            "generator": generator,
            "reward": reward,
            "horizon": _int("Max steps before timeout (30-400).", minimum=30, maximum=400),
        },
        "required": ["stages", "generator", "reward", "horizon"],
    }


def spec_from_llm(payload: dict, *, substrate: Substrate, seed: int, command: str) -> EnvSpec:
    """Assemble a full EnvSpec from the LLM's (schema-valid) payload + injected fields."""
    if substrate == Substrate.HEADING:
        h = payload["heading"]
        r = payload["reward"]
        loft = h["world_plane"] == "topdown_loft"
        return EnvSpec(
            substrate=Substrate.HEADING,
            objective=ObjectiveSpec(
                ObjectiveType.LAND_IN_ZONE if loft else ObjectiveType.HIT_TARGET),
            generator=GeneratorSpec(
                template=Template.OPEN, width=16, height=12,
                heading=HeadingSpec(
                    world_plane=h["world_plane"], control_mode="launch",
                    projectile_mode="lofted" if loft else "ballistic",
                    gravity=h["gravity"], wind=h["wind"], power_max=h["power_max"],
                    target_size=h["target_size"],
                    target_motion="static" if loft else h["target_motion"]),
            ),
            reward=RewardSpec(
                sparse_goal_value=r["sparse_goal_value"], log_dense=r["log_dense"],
                hazard_penalty=r["hazard_penalty"], step_penalty=r["step_penalty"],
                progress_weight=r["progress_weight"]),
            horizon=payload["horizon"], seed=seed, command=command,
        )

    g = payload["generator"]
    r = payload["reward"]
    stages = tuple(
        tuple(ObjectiveSpec(type=ObjectiveType(l["type"]), count=l.get("count"), ref=l.get("ref"))
              for l in stage["all_of"])
        for stage in payload["stages"]
    )
    last = stages[-1]
    # a sensible headline leaf (reach_goal if the last stage has one) so single-
    # objective readers/metrics keep working
    headline = next((l for l in last if l.type == ObjectiveType.REACH_GOAL), last[-1])
    # collapse a 1-stage/1-leaf quest to the degenerate (no-stages) form so it is
    # byte-identical to a classic single-objective env
    stages_field = () if (len(stages) == 1 and len(stages[0]) == 1) else stages
    return EnvSpec(
        substrate=substrate,
        objective=headline,
        generator=GeneratorSpec(
            template=Template(g["template"]),
            width=g["width"], height=g["height"],
            wall_density=g["wall_density"], n_rooms=g["n_rooms"],
            n_hazards=g["n_hazards"], n_keys=g["n_keys"], n_buttons=g["n_buttons"],
            n_pickups=g["n_pickups"], n_boxes=g["n_boxes"], n_enemies=g["n_enemies"],
            n_teleporters=g["n_teleporters"], carry_item=g["carry_item"],
            enemy_chase=g.get("enemy_chase", False),
            n_ice=g.get("n_ice", 0), n_mud=g.get("n_mud", 0),
        ),
        reward=RewardSpec(
            sparse_goal_value=r["sparse_goal_value"], log_dense=r["log_dense"],
            hazard_penalty=r["hazard_penalty"], step_penalty=r["step_penalty"],
            progress_weight=r["progress_weight"],
        ),
        horizon=payload["horizon"],
        seed=seed,
        command=command,
        stages=stages_field,
    )

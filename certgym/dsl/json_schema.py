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
    ObjectiveSpec,
    ObjectiveType,
    RewardSpec,
    Substrate,
    Template,
)


def _int(desc: str, minimum: int = 0, maximum: Optional[int] = None) -> dict:
    d = {"type": "integer", "description": desc, "minimum": minimum}
    if maximum is not None:
        d["maximum"] = maximum
    return d


def _num(desc: str, minimum=0.0, maximum=1.0) -> dict:
    return {"type": "number", "description": desc, "minimum": minimum, "maximum": maximum}


def build_env_schema() -> dict:
    """Return a strict JSON Schema object for the LLM's structured output."""
    objective = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "type": {
                "type": "string",
                "enum": [t.value for t in ObjectiveType],
                "description": "Win condition. reach_goal: stand on goal. "
                "collect_all: gather every pickup. pick_and_place: carry the item onto the target.",
            },
            "count": {
                "type": ["integer", "null"],
                "description": "collect_all only: number of pickups to require (null = all present).",
            },
        },
        "required": ["type", "count"],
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
        },
        "required": [
            "template", "width", "height", "wall_density", "n_rooms", "n_hazards",
            "n_keys", "n_buttons", "n_pickups", "n_boxes", "n_enemies",
            "n_teleporters", "carry_item",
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
            "objective": objective,
            "generator": generator,
            "reward": reward,
            "horizon": _int("Max steps before timeout (30-400).", minimum=30, maximum=400),
        },
        "required": ["objective", "generator", "reward", "horizon"],
    }


def spec_from_llm(payload: dict, *, substrate: Substrate, seed: int, command: str) -> EnvSpec:
    """Assemble a full EnvSpec from the LLM's (schema-valid) payload + injected fields."""
    o = payload["objective"]
    g = payload["generator"]
    r = payload["reward"]
    return EnvSpec(
        substrate=substrate,
        objective=ObjectiveSpec(type=ObjectiveType(o["type"]), count=o.get("count")),
        generator=GeneratorSpec(
            template=Template(g["template"]),
            width=g["width"], height=g["height"],
            wall_density=g["wall_density"], n_rooms=g["n_rooms"],
            n_hazards=g["n_hazards"], n_keys=g["n_keys"], n_buttons=g["n_buttons"],
            n_pickups=g["n_pickups"], n_boxes=g["n_boxes"], n_enemies=g["n_enemies"],
            n_teleporters=g["n_teleporters"], carry_item=g["carry_item"],
        ),
        reward=RewardSpec(
            sparse_goal_value=r["sparse_goal_value"], log_dense=r["log_dense"],
            hazard_penalty=r["hazard_penalty"], step_penalty=r["step_penalty"],
            progress_weight=r["progress_weight"],
        ),
        horizon=payload["horizon"],
        seed=seed,
        command=command,
    )

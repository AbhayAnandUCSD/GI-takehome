"""Static structural invariants over a concrete Level.

These are the cheap, deterministic checks that run *before* the expensive oracle:
required entities exist for the objective, nothing sits out of bounds or inside a
wall, doors have a way to open, the horizon is bounded, and the goal/reward are
structurally well-formed. Each failure is a short machine-readable reason string
that can be fed straight back to the LLM as repair feedback.
"""

from __future__ import annotations

from typing import List

from .schema import Level, ObjectiveType


def validate_level(level: Level) -> List[str]:
    reasons: List[str] = []
    W, H = level.width, level.height

    # --- bounds & basic sanity ------------------------------------------- #
    if W < 2 or H < 2:
        reasons.append(f"grid too small: {W}x{H}")
    if level.horizon <= 0:
        reasons.append(f"horizon must be positive, got {level.horizon}")

    walls = level.wall_set
    hazards = level.hazard_set

    def inb(p):
        return level.in_bounds(p)

    # --- agent start ----------------------------------------------------- #
    a = level.agent_start
    if not inb(a):
        reasons.append(f"agent_start {a} out of bounds")
    if a in walls:
        reasons.append(f"agent_start {a} is inside a wall")
    if a in hazards:
        reasons.append(f"agent_start {a} is on a hazard (instant death)")

    # --- per-entity placement ------------------------------------------- #
    def check_cell(p, name, allow_hazard=False):
        if p is None:
            return
        if not inb(p):
            reasons.append(f"{name} {p} out of bounds")
        elif p in walls:
            reasons.append(f"{name} {p} is inside a wall (unreachable)")
        elif p in hazards and not allow_hazard:
            reasons.append(f"{name} {p} is on a hazard")

    for k in level.keys:
        check_cell(k.pos, "key")
    for d in level.doors:
        check_cell(d.pos, "door")
    for b in level.buttons:
        check_cell(b, "button")
    for p in level.pickups:
        check_cell(p, "pickup")
    for bx in level.boxes:
        check_cell(bx, "box")
    for tp in level.teleporters:
        check_cell(tp.a, "teleporter")
        check_cell(tp.b, "teleporter")
        if tp.a == tp.b:
            reasons.append(f"teleporter endpoints coincide at {tp.a}")

    # --- objective-specific required entities ---------------------------- #
    obj = level.objective.type
    if obj == ObjectiveType.REACH_GOAL:
        if level.goal is None:
            reasons.append("reach_goal objective but no goal tile")
        else:
            check_cell(level.goal, "goal")
    elif obj == ObjectiveType.COLLECT_ALL:
        if len(level.pickups) == 0:
            reasons.append("collect_all objective but zero pickups")
        c = level.objective.count
        if c is not None and (c < 1 or c > len(level.pickups)):
            reasons.append(f"collect_all count {c} invalid for {len(level.pickups)} pickups")
    elif obj == ObjectiveType.PICK_AND_PLACE:
        if level.item is None or level.target is None:
            reasons.append("pick_and_place objective but missing item and/or target")
        else:
            check_cell(level.item, "item")
            check_cell(level.target, "target")
            if level.item == level.target:
                reasons.append("pick_and_place item and target on same tile (trivial)")

    # --- doors must be openable ------------------------------------------ #
    key_colors = {k.color for k in level.keys}
    for d in level.doors:
        if not d.button_controlled and d.color not in key_colors:
            reasons.append(f"door at {d.pos} needs key color {d.color} but no such key exists")
    if any(d.button_controlled for d in level.doors) and not level.buttons:
        reasons.append("button-controlled door exists but there is no button")

    return reasons

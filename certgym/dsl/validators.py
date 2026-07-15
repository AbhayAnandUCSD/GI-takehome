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
    for e in level.enemies:
        if e.is_chase:
            if e.start is None:
                reasons.append("chase enemy has no start cell")
            else:
                check_cell(e.start, "chase enemy start")
    # switches are shot, never walked onto — they must be on a real cell (not a wall),
    # but MAY be walk-unreachable (that's the point). Sitting on lava is allowed (the
    # ray crosses it); only reject a switch buried in a wall or out of bounds.
    for s in level.switches:
        if not inb(s.pos):
            reasons.append(f"switch {s.pos} out of bounds")
        elif s.pos in walls:
            reasons.append(f"switch {s.pos} is inside a wall")
    # Shootable MOVING guards (patrol/chase) are supported via TIMED shot macros
    # (the oracle leads the target). A patrol needs a real path; a chase enemy needs a
    # start cell (validated with the chase-enemy checks above). Nothing extra to reject
    # here now — the timed macro + differential oracle prove completeness.

    # --- objective-specific required entities (per staged leaf) ---------- #
    # A staged quest is validated leaf-by-leaf across every stage. The degenerate
    # single-objective case is resolved_stages() == ((objective,),), so this
    # reduces to exactly the old checks.
    def check_leaf(leaf):
        o = leaf.type
        if o == ObjectiveType.REACH_GOAL:
            if level.goal is None:
                reasons.append("reach_goal objective but no goal tile")
            else:
                check_cell(level.goal, "goal")
        elif o == ObjectiveType.COLLECT_ALL:
            if len(level.pickups) == 0:
                reasons.append("collect_all objective but zero pickups")
            c = leaf.count
            if c is not None and (c < 1 or c > len(level.pickups)):
                reasons.append(f"collect_all count {c} invalid for {len(level.pickups)} pickups")
        elif o == ObjectiveType.PICK_AND_PLACE:
            if level.item is None or level.target is None:
                reasons.append("pick_and_place objective but missing item and/or target")
            else:
                check_cell(level.item, "item")
                check_cell(level.target, "target")
                if level.item == level.target:
                    reasons.append("pick_and_place item and target on same tile (trivial)")
        elif o == ObjectiveType.COLLECT_KEY:
            if not any(k.color == leaf.ref for k in level.keys):
                reasons.append(f"collect_key objective but no key of color {leaf.ref}")
        elif o == ObjectiveType.PRESS_BUTTON:
            if not level.buttons:
                reasons.append("press_button objective but there is no button")
            if not any(d.button_controlled for d in level.doors):
                reasons.append("press_button objective but no button-controlled door")
        elif o == ObjectiveType.OPEN_DOOR:
            # the door IS the goal: need at least one keyed (non-button) door
            if not any(not d.button_controlled for d in level.doors):
                reasons.append("open_door objective but no keyed (non-button) door")
        elif o == ObjectiveType.BOX_ON_TARGET:
            # sokoban-to-plate: need a box and a plate, and they can't start coincident
            if not level.boxes:
                reasons.append("box_on_target objective but no box")
            if level.target is None:
                reasons.append("box_on_target objective but no target plate")
            elif level.target in level.boxes:
                reasons.append("box_on_target already satisfied (box starts on the plate)")
            else:
                check_cell(level.target, "target")
        elif o == ObjectiveType.SHOOT_TARGET:
            if not level.switches and not (level.shoot_enemies and level.enemies):
                reasons.append("shoot_target objective but no shootable switch/guard")

    for stage in level.resolved_stages():
        if sum(1 for leaf in stage if leaf.type == ObjectiveType.REACH_GOAL) > 1:
            reasons.append("a stage has >1 reach_goal leaf (can't stand on the goal twice at once)")
        for leaf in stage:
            check_leaf(leaf)

    # --- doors must be openable ------------------------------------------ #
    key_colors = {k.color for k in level.keys}
    switch_refs = {s.ref for s in level.switches}
    for d in level.doors:
        if d.button_controlled or d.switch_controlled:
            continue                                    # opened by a button / a shot
        if d.color not in key_colors:
            reasons.append(f"door at {d.pos} needs key color {d.color} but no such key exists")
    if any(d.button_controlled for d in level.doors) and not level.buttons:
        reasons.append("button-controlled door exists but there is no button")
    for d in level.doors:
        if d.switch_controlled and d.color not in switch_refs:
            reasons.append(f"switch-controlled door at {d.pos} has no matching switch (ref {d.color})")

    return reasons

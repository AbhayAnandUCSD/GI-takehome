"""Serialize a ``Level`` back into the freeform text `parse_freeform` reads.

This is the inverse of ``generation.freeform.parse_freeform``, and it exists so the
50 certified archive worlds can live in git as **text the existing parser re-reads**
rather than as a pickle. That keeps the corpus diffable, key-free, and re-runnable by
anyone who clones the repo.

Two rules this file lives or dies by:

1. **Write against the PARSER's legend, never ``engine.ascii()``.** They disagree:
   ``ascii()`` emits ``^`` for hazards (parser: ``L``), ``$`` for boxes (parser: ``x``),
   collapses teleporter pairs to ``O`` and key/door colours to ``k``/``D`` — and worst,
   renders a carry-target as ``x``, which the parser reads back as a *box*. Round-tripping
   through ``ascii()`` silently corrupts levels.
2. **The JSON header must stay FLAT.** ``_extract_json`` scans with ``\\{[^{}]*\\}``, which
   cannot match nested braces — a nested object makes the whole header invisible and every
   level silently falls back to a default horizon. Lists/brackets are fine; braces are not.

The turret is deliberately NOT drawn: ``parse_freeform`` auto-places it from the switch's
line of sight (the "assisted turret"), so emitting one would be ignored on re-read.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence

from ..dsl.schema import Level, ObjectiveType

# Inverses of freeform._KEY_COLORS / _DOOR_COLORS.
_COLOR_TO_KEY = {0: "k", 1: "j", 2: "m"}
_COLOR_TO_DOOR = {0: "D", 1: "R", 2: "F"}
# Teleporter pairs, in the order parse_freeform reassembles them.
_TELE_GLYPHS = (("p", "P"), ("q", "Q"))


class SerializeError(ValueError):
    """The level cannot be expressed in the parser's legend without loss."""


def _put(cells: Dict, pos, glyph: str, what: str) -> None:
    """Claim a cell for one glyph. Two entities on one cell would silently drop one of
    them on re-read, so this is a hard error rather than a last-writer-wins."""
    if pos in cells and cells[pos] != glyph:
        raise SerializeError(
            f"glyph clash at {pos}: {what} '{glyph}' collides with '{cells[pos]}'")
    cells[pos] = glyph


def level_to_ascii(level: Level) -> List[str]:
    """The level as ASCII rows in `parse_freeform`'s legend."""
    cells: Dict = {}

    # Terrain first — anything below may legitimately sit on top of floor, and a clash
    # with terrain is a real corruption we want to hear about.
    for p in level.walls:
        _put(cells, p, "#", "wall")
    for p in level.hazards:
        _put(cells, p, "L", "lava")
    for p in level.ice:
        _put(cells, p, "~", "ice")
    for p in level.mud:
        _put(cells, p, "%", "mud")

    for k in level.keys:
        glyph = _COLOR_TO_KEY.get(k.color)
        if glyph is None:
            raise SerializeError(f"key colour {k.color} has no glyph (legend has 0-2)")
        _put(cells, k.pos, glyph, "key")
    for d in level.doors:
        if d.button_controlled:
            _put(cells, d.pos, "B", "button-door")
        elif d.switch_controlled:
            _put(cells, d.pos, "|", "switch-door")
        else:
            glyph = _COLOR_TO_DOOR.get(d.color)
            if glyph is None:
                raise SerializeError(f"door colour {d.color} has no glyph (legend has 0-2)")
            _put(cells, d.pos, glyph, "door")
    for p in level.buttons:
        _put(cells, p, "b", "button")
    for p in level.pickups:
        _put(cells, p, "*", "pickup")
    for p in level.boxes:
        _put(cells, p, "x", "box")
    for s in level.switches:
        _put(cells, s.pos, "S", "switch")

    for i, tp in enumerate(level.teleporters):
        if i >= len(_TELE_GLYPHS):
            raise SerializeError(f"{len(level.teleporters)} teleporter pairs; legend has 2")
        a_glyph, b_glyph = _TELE_GLYPHS[i]
        _put(cells, tp.a, a_glyph, "teleporter")
        _put(cells, tp.b, b_glyph, "teleporter")

    for e in level.enemies:
        if e.is_chase:
            # A chaser is drawn at its start; the parser rebuilds it from that cell.
            _put(cells, e.start, "C", "chaser")
        else:
            # A patrol is drawn at path[0] — `_patrol_from` grows the path FROM the glyph
            # cell, so re-parsing at the same seed regrows the identical loop.
            _put(cells, e.path[0], "E", "patrol")

    if level.item is not None:
        _put(cells, level.item, "i", "item")
    if level.target is not None:
        # '=' and 't' both parse to `target`, so this cannot change the Level — but the
        # legend gives them different meanings, and the ASCII policy reads the legend.
        plate = any(leaf.type == ObjectiveType.BOX_ON_TARGET
                    for stage in level.resolved_stages() for leaf in stage)
        _put(cells, level.target, "=" if plate else "t", "target")
    if level.goal is not None:
        _put(cells, level.goal, "G", "goal")
    # The agent last: it is the one glyph the parser REQUIRES, so it must never lose a clash.
    _put(cells, level.agent_start, "@", "agent")

    return ["".join(cells.get((x, y), ".") for x in range(level.width))
            for y in range(level.height)]


def _stages_json(level: Level) -> Optional[List[List[str]]]:
    """`Level.stages` as the parser's `[["shoot_target"], ["reach_goal"]]` form.

    Emitted explicitly even when parse_freeform would re-derive it (a switch + a goal
    implies the shoot-then-reach quest), so the corpus text states the quest outright
    instead of depending on that inference surviving.
    """
    if not level.stages:
        return None
    return [[leaf.type.value for leaf in stage] for stage in level.stages]


def _emit(level: Level, header: Dict) -> str:
    blob = json.dumps(header)
    if "{" in blob[1:-1] or "}" in blob[1:-1]:
        # _extract_json's regex cannot match nested braces; a nested object would make the
        # entire header invisible and every level would silently take a default horizon.
        raise SerializeError("header JSON is not flat — _extract_json would drop it")
    return "```\n" + "\n".join(level_to_ascii(level)) + "\n```\n" + blob + "\n"


def level_to_freeform_text(level: Level, command: str, witness: Sequence,
                           level_id: str) -> str:
    """A fenced ASCII grid + a FLAT JSON header — exactly what `parse_freeform` reads.

    `witness`/`command`/`id` ride along as extra keys; the parser ignores what it does not
    recognise, and the corpus loader picks them back up.

    Self-healing: two fields cannot be carried by the legend at all — the **turret**
    (`parse_freeform` auto-places it from the switch's line of sight, so a drawn one is
    ignored) and **key order** (the parser canonicalises keys to row-major scan order).
    For a level the parser itself drew, both re-derive identically. For one that
    `structural_repair` mutated *after* parsing, they can drift: repair moves a wall, and
    the turret re-places against the new geometry. So we re-read our own output and pin
    only what actually drifted — most levels need no pin at all.
    """
    header: Dict = {
        "id": level_id,
        "command": command,
        "seed": level.seed,
        "objective": level.objective.type.value,
        "count": level.objective.count,
        "horizon": level.horizon,
        "witness": [str(getattr(a, "value", a)) for a in witness],
    }
    stages = _stages_json(level)
    if stages is not None:
        header["stages"] = stages

    # Re-read our own output; pin whatever the legend could not carry.
    from ..generation.freeform import parse_freeform  # local: avoids an import cycle
    rt = parse_freeform(_emit(level, header), seed=level.seed)
    if rt.turret != level.turret:
        header["turret"] = list(level.turret) if level.turret is not None else None
    if rt.keys != level.keys:
        header["keys"] = [[k.pos[0], k.pos[1], k.color] for k in level.keys]

    return _emit(level, header)


def apply_pins(level: Level, header: Dict) -> Level:
    """Re-apply the header's pins to a freshly parsed level. Inverse of the self-heal
    above; the corpus loader calls this so a loaded level equals the shipped one exactly."""
    import dataclasses

    from ..dsl.schema import Key

    patch: Dict = {}
    if "turret" in header:
        t = header["turret"]
        patch["turret"] = tuple(t) if t is not None else None
    if "keys" in header:
        patch["keys"] = tuple(Key(pos=(x, y), color=c) for x, y, c in header["keys"])
    return dataclasses.replace(level, **patch) if patch else level

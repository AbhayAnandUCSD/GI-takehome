"""Freeform parser + gate round-trip — deterministic, NO API key required.

Certifies that the glyph->Level parser is correct and that a hand-authored solvable ASCII level
clears the same certify gate the DSL path uses. The LLM call is not exercised here (that's the
online bake-off); this locks down the parser and keeps CI green offline.
"""

from __future__ import annotations

import pytest

from certgym.checks.pipeline import certify
from certgym.config import RunConfig
from certgym.dsl.schema import ObjectiveType, Substrate
from certgym.engine.registry import engine_for
from certgym.generation.freeform import (
    FreeformParseError,
    parse_freeform,
    structural_repair,
)
from certgym.oracle.registry import oracle_for

# A solvable reach_goal level with a key + matching door drawn in (door off the only path,
# so it is still solvable — exercises the field mapping without over-constraining).
REACH_DOC = """\
The level:
```
##########
#@.k.D...#
#........#
#.......G#
##########
```
JSON: {"objective": "reach_goal", "horizon": 120}
"""


def _certify(level):
    return certify(level, engine_for(Substrate.GRID), oracle_for(Substrate.GRID), RunConfig())


def test_parse_maps_fields():
    lvl = parse_freeform(REACH_DOC, seed=0)
    assert (lvl.width, lvl.height) == (10, 5)
    assert lvl.agent_start == (1, 1)
    assert lvl.goal == (8, 3)
    assert len(lvl.keys) == 1 and lvl.keys[0].pos == (3, 1) and lvl.keys[0].color == 0
    assert len(lvl.doors) == 1 and lvl.doors[0].pos == (5, 1) and lvl.doors[0].color == 0
    assert lvl.objective.type == ObjectiveType.REACH_GOAL


def test_parsed_level_certifies():
    lvl = parse_freeform(REACH_DOC, seed=0)
    cert = _certify(lvl)
    assert cert.shipped, cert.reject_reason


def test_missing_agent_raises():
    doc = "```\n######\n#....#\n#...G#\n######\n```\nJSON: {\"objective\": \"reach_goal\"}"
    with pytest.raises(FreeformParseError):
        parse_freeform(doc, seed=0)


def test_no_grid_raises():
    with pytest.raises(FreeformParseError):
        parse_freeform("I couldn't draw a level, sorry!", seed=0)


def test_enemy_marked_cell_becomes_patrol():
    doc = """```
##########
#@.......#
#........#
#....E..G#
##########
```
JSON: {"objective": "reach_goal", "horizon": 150}"""
    lvl = parse_freeform(doc, seed=1)
    assert len(lvl.enemies) == 1
    assert len(lvl.enemies[0].path) >= 2
    assert lvl.agent_start not in lvl.enemies[0].path


def test_teleporter_pairing():
    doc = """```
##########
#@..p...P#
#........#
#.q....QG#
##########
```
JSON: {"objective": "reach_goal", "horizon": 150}"""
    lvl = parse_freeform(doc, seed=0)
    assert len(lvl.teleporters) == 2


# A sealed-chamber collect_all: the two inner coins are walled off with no opening, so it is
# UNSOLVABLE raw — structural_repair must carve a tunnel and make it ship.
SEALED_DOC = """```
##########
#@.......#
#.######.#
#.#....#.#
#.#.**.#.#
#.#....#.#
#.######.#
#.......G#
##########
```
{"objective": "collect_all"}"""


def test_structural_repair_unseals_and_certifies():
    lvl = parse_freeform(SEALED_DOC, seed=0)
    assert len(lvl.pickups) == 2
    # raw: the inner coins are unreachable -> gate rejects (not at static; at the oracle)
    raw = _certify(lvl)
    assert not raw.shipped
    # structural repair carves connectivity, then it certifies
    fixed, notes = structural_repair(lvl)
    assert notes, "structural_repair should have changed something"
    assert _certify(fixed).shipped


def test_structural_repair_noop_on_clean_level():
    lvl = parse_freeform(REACH_DOC, seed=0)  # already solvable
    fixed, notes = structural_repair(lvl)
    assert notes == []
    assert fixed is lvl  # unchanged object returned when nothing to fix


# --- gap-closing fixes (surfaced by the 50-env held-out test) --------------- #
# (1) objective<->entity reconciliation: declared pick_and_place but drawn with boxes + a goal
#     and NO item/target -> raw fails at static; structural_repair reclassifies to reach_goal.
CRATES_DOC = """```
##########
#@..xx...#
#........#
#...x..G.#
##########
```
{"objective": "pick_and_place", "horizon": 120}"""


def test_structural_repair_reconciles_objective():
    lvl = parse_freeform(CRATES_DOC, seed=0)
    assert lvl.objective.type == ObjectiveType.PICK_AND_PLACE  # as the LLM declared
    assert not _certify(lvl).shipped                            # raw: missing item/target -> static reject
    fixed, notes = structural_repair(lvl)
    assert fixed.objective.type == ObjectiveType.REACH_GOAL     # reconciled to match what was drawn
    assert any("objective" in n for n in notes)
    assert _certify(fixed).shipped


# (2) prerequisite-aware spine: a button is a prerequisite for its door, so it must be a spine target.
def test_spine_segments_includes_buttons():
    from certgym.generation.freeform import _spine_segments
    doc = """```
##########
#@.....b.#
#........#
#..B...G.#
##########
```
{"objective": "reach_goal"}"""
    lvl = parse_freeform(doc, seed=0)
    assert lvl.buttons, "a button should have parsed"
    segs = _spine_segments(lvl)
    assert any(dst == lvl.buttons[0] for _, dst in segs), "button must be a hazard-free spine target"


# (3) orphan locked door (no key) -> structural_repair adds a key on the agent's side.
ORPHAN_DOOR_DOC = """```
##########
#@...D..G#
#........#
#........#
##########
```
{"objective": "reach_goal", "horizon": 120}"""


def test_structural_repair_gives_orphan_door_a_key():
    lvl = parse_freeform(ORPHAN_DOOR_DOC, seed=0)
    assert len(lvl.doors) == 1 and len(lvl.keys) == 0   # a door with no key
    assert not _certify(lvl).shipped                     # raw: static reject (unopenable door)
    fixed, notes = structural_repair(lvl)
    assert len(fixed.keys) == 1 and fixed.keys[0].color == fixed.doors[0].color
    assert any("door/key" in n for n in notes)
    assert _certify(fixed).shipped


# (4) missing objective anchor: a carry-target drawn with no item and no goal.
NO_ANCHOR_DOC = """```
##########
#@.......#
#....t...#
#........#
##########
```
{"objective": "pick_and_place", "horizon": 120}"""


def test_structural_repair_places_missing_goal():
    lvl = parse_freeform(NO_ANCHOR_DOC, seed=0)
    assert lvl.goal is None and lvl.item is None and lvl.target == (5, 2)
    assert not _certify(lvl).shipped                     # raw: static reject (no item/target for pnp)
    fixed, notes = structural_repair(lvl)
    assert fixed.objective.type == ObjectiveType.REACH_GOAL
    assert fixed.goal is not None                         # an anchor was placed/promoted
    assert _certify(fixed).shipped


def test_objective_inferred_when_json_missing():
    # pickups present, no JSON objective -> collect_all inferred
    doc = """```
##########
#@.*..*.*#
#........#
#..*....G#
##########
```
"""
    lvl = parse_freeform(doc, seed=0)
    assert lvl.objective.type == ObjectiveType.COLLECT_ALL
    assert len(lvl.pickups) == 4


# --------------------------------------------------------------------------- #
# connectivity is PORTAL-AWARE                                                #
# --------------------------------------------------------------------------- #
# Walking is not the only way to move. structural_repair carves the fewest walls so no
# floor cell is stranded — but a region reachable ONLY through a teleporter is not
# stranded. Blind to portals, it tunnelled into the vault and destroyed the very level
# the prompt asked for ("a portal is the sole way into the sealed vault"): the model
# drew it correctly, repair unsealed it, and the coherence gate then rejected the level
# for having a walkable alternative. The generator was breaking the gate's own rule.
_SEALED_VAULT = """```
#########
#....#..#
#....#..#
#.p..#.PG
#....#..#
#@...#..#
#########
```
"""


def _walk_reachable(level, cell):
    """Can `cell` be reached on foot alone (portals ignored)?"""
    from certgym.engine.grid.generators import _components
    comps, comp_id = _components(level.width, level.height, set(level.walls))
    return comp_id.get(level.agent_start) == comp_id.get(cell)


def test_structural_repair_keeps_a_portal_only_vault_sealed():
    lvl = parse_freeform(_SEALED_VAULT, seed=0)
    assert lvl.teleporters, "fixture must draw a portal pair"
    assert not _walk_reachable(lvl, lvl.goal), "fixture must start genuinely sealed"

    fixed, _notes = structural_repair(lvl)

    # the seal survives: repair must not tunnel into a region the portal already reaches
    assert not _walk_reachable(fixed, fixed.goal), (
        "structural_repair carved the vault open — the portal is no longer the only way in"
    )
    assert set(fixed.walls) >= set(lvl.walls), "repair may only ever carve LESS here"


def test_portal_blind_connectivity_would_have_broken_the_seal():
    """Pins WHY the links= argument exists: without it, the vault gets tunnelled open."""
    from certgym.engine.grid.generators import _ensure_connected

    lvl = parse_freeform(_SEALED_VAULT, seed=0)
    walls = set(lvl.walls)
    blind = _ensure_connected(lvl.width, lvl.height, walls)                 # no links
    aware = _ensure_connected(lvl.width, lvl.height, walls,
                              links=[(t.a, t.b) for t in lvl.teleporters])
    assert len(blind) < len(walls), "portal-blind connectivity should carve the seal open"
    assert aware == walls, "portal-aware connectivity must leave a sealed vault alone"


def test_connectivity_still_carves_a_genuinely_stranded_region():
    """The fix must not make repair lazy: no portal -> the island still gets connected."""
    from certgym.engine.grid.generators import _ensure_connected

    W = H = 7
    walls = {(x, y) for x in range(W) for y in range(H)
             if x in (0, W - 1) or y in (0, H - 1)}
    walls |= {(3, y) for y in range(1, H - 1)}          # a solid wall, no portal anywhere
    out = _ensure_connected(W, H, walls, links=[])
    assert len(out) < len(walls), "a truly unreachable region must still be carved open"

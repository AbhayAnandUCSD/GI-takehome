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
from certgym.generation.freeform import FreeformParseError, parse_freeform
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

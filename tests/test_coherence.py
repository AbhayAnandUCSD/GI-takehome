"""Tests for the ablation-based coherence / load-bearing audit.

Grid BFS is complete, so the audit's verdicts are proofs: a mechanic is COSMETIC
iff the level is still solvable once that mechanic can no longer be used (door
kept shut / box made immovable), and load-bearing (SATISFIED) iff that makes it
unsolvable. Levels are hand-built from ASCII so each test pins one behavior.
"""
from __future__ import annotations

from dataclasses import replace

from certgym.checks.coherence import audit_coherence, Verdict
from certgym.checks.pipeline import certify
from certgym.config import RunConfig
from certgym.dsl.schema import (
    Door, Key, Level, ObjectiveSpec, ObjectiveType, Teleporter,
)
from certgym.engine.grid.engine import GridEngine
from certgym.oracle.grid_bfs import GridBFSOracle
from certgym.requirements.extract import RequirementKind as RK

CFG = RunConfig()


def build(rows, objective=ObjectiveType.REACH_GOAL, horizon=200):
    """ASCII -> Level. @=agent G=goal #=wall k=key D=door b=button /=button-door
    $=box ^=hazard *=pickup O=teleporter i=item x=target . / space = floor."""
    walls, keys, doors, buttons, boxes, hazards, pickups, tps = [], [], [], [], [], [], [], []
    agent = goal = item = target = None
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            p = (x, y)
            if ch == "#": walls.append(p)
            elif ch == "@": agent = p
            elif ch == "G": goal = p
            elif ch == "k": keys.append(Key(p, 0))
            elif ch == "D": doors.append(Door(p, 0))
            elif ch == "b": buttons.append(p)
            elif ch == "/": doors.append(Door(p, 0, button_controlled=True))
            elif ch == "$": boxes.append(p)
            elif ch == "^": hazards.append(p)
            elif ch == "*": pickups.append(p)
            elif ch == "O": tps.append(p)
            elif ch == "i": item = p
            elif ch == "x": target = p
    teleporters = [Teleporter(tps[0], tps[1])] if len(tps) == 2 else []
    W = max(len(r) for r in rows)
    return Level(width=W, height=len(rows), agent_start=agent, walls=tuple(walls),
                 hazards=tuple(hazards), goal=goal, keys=tuple(keys), doors=tuple(doors),
                 buttons=tuple(buttons), pickups=tuple(pickups), item=item, target=target,
                 boxes=tuple(boxes), teleporters=tuple(teleporters),
                 objective=ObjectiveSpec(objective), horizon=horizon)


def _audit(cmd, level):
    return audit_coherence(cmd, level, GridEngine, GridBFSOracle(), CFG.budget)


# --- blocking mechanics: doors ---------------------------------------------- #
def test_cosmetic_door_is_detected():
    # door at (1,0) is bypassable via row 1 -> key never needed
    level = build(["@DG",
                   "...",
                   "k.."])
    report = _audit("find the key to unlock the door", level)
    v = report.verdict_for(RK.KEY_GATES_DOOR)
    assert v is not None and v.verdict == Verdict.COSMETIC


def test_loadbearing_door_is_satisfied():
    # walls force the ONLY path through the door at (1,1); removing the key => unsolvable
    level = build(["@#G",
                   ".D.",
                   "k#."])
    report = _audit("find the key to unlock the door", level)
    v = report.verdict_for(RK.KEY_GATES_DOOR)
    assert v is not None and v.verdict == Verdict.SATISFIED


# --- blocking mechanics: boxes ---------------------------------------------- #
def test_cosmetic_box_is_detected():
    level = build(["@.G",
                   "$..",
                   "..."])
    report = _audit("push the box out of the way to reach the exit", level)
    v = report.verdict_for(RK.BOX_PUSH)
    assert v is not None and v.verdict == Verdict.COSMETIC


# --- missing mechanic -------------------------------------------------------- #
def test_missing_key_is_detected():
    level = build(["@.G",
                   "..."])   # no key/door at all
    report = _audit("find the key to unlock the door", level)
    v = report.verdict_for(RK.KEY_GATES_DOOR)
    assert v is not None and v.verdict == Verdict.MISSING


# --- constraint mechanics: hazards ------------------------------------------ #
def test_cosmetic_hazard_is_detected():
    # hazard off the straight path -> optimal route unaffected
    level = build(["@.G",
                   "^..",
                   "..."])
    report = _audit("deadly lava in the room, reach the goal", level)
    v = report.verdict_for(RK.HAZARD_PRESENT)
    assert v is not None and v.verdict == Verdict.COSMETIC


# --- aggregate verdict ------------------------------------------------------- #
def test_report_not_ok_when_required_mechanic_cosmetic():
    level = build(["@DG",
                   "...",
                   "k.."])
    report = _audit("find the key to unlock the door", level)
    assert report.ok is False
    assert "key" in report.reject_reason.lower() or "door" in report.reject_reason.lower()


def test_report_ok_when_required_mechanic_loadbearing():
    level = build(["@#G",
                   ".D.",
                   "k#."])
    report = _audit("find the key to unlock the door", level)
    assert report.ok is True


# --- determinism ------------------------------------------------------------- #
_COSMETIC = ["@DG", "...", "k.."]     # door bypassable -> key cosmetic
_LOADBEARING = ["@#G", ".D.", "k#."]  # only path is through the door


def test_certify_rejects_cosmetic_grid_env():
    res = certify(build(_COSMETIC), GridEngine, GridBFSOracle(), RunConfig(),
                  command="find the key to unlock the door to the exit")
    assert res.shipped is False
    assert res.reject_stage == "coherence"


def test_certify_ships_coherent_grid_env():
    res = certify(build(_LOADBEARING), GridEngine, GridBFSOracle(), RunConfig(),
                  command="find the key to unlock the door to the exit")
    assert res.shipped is True
    assert res.coherence is not None and res.coherence.ok


def test_gate_off_ships_the_cosmetic_env():
    cfg = replace(RunConfig(), gate_coherence=False)
    res = certify(build(_COSMETIC), GridEngine, GridBFSOracle(), cfg,
                  command="find the key to unlock the door to the exit")
    assert res.shipped is True  # gate disabled -> cosmetic ships (as before)


def test_empty_command_never_falsely_rejects_at_coherence():
    res = certify(build(_LOADBEARING), GridEngine, GridBFSOracle(), RunConfig(), command="")
    assert res.reject_stage != "coherence"


def test_heading_audit_is_honest_and_does_not_crash():
    # positive-only substrate: the audit must not touch grid-only Level fields and
    # must report necessity as UNKNOWN (never a false load-bearing proof).
    from certgym.dsl.schema import Substrate
    from certgym.engine.compose import materialize
    from certgym.engine.registry import engine_for
    from certgym.generation.mock import mock_spec
    from certgym.oracle.registry import oracle_for
    cmd = "hit the target"
    level = materialize(mock_spec(cmd, seed=0, substrate=Substrate.HEADING))
    report = audit_coherence(cmd, level, engine_for(Substrate.HEADING),
                             oracle_for(Substrate.HEADING), CFG.budget,
                             substrate=Substrate.HEADING)
    from certgym.requirements.extract import RequirementKind as RK
    v = report.verdict_for(RK.HIT_TARGET)
    assert v is not None, "should extract the heading HIT_TARGET requirement"
    # present (not MISSING) but necessity is honestly UNKNOWN on a positive-only oracle
    assert v.verdict == Verdict.UNKNOWN_NECESSITY
    assert report.ok is True, "positive-only unknown-necessity must not hard-reject"


def test_platformer_audit_does_not_crash_or_falsely_reject():
    # regression: platformer requirement-extraction is grid-shaped, but a
    # PlatformerLevel has different fields (lava/coins, no button_controlled/is_chase).
    # The audit must not AttributeError or falsely mark everything MISSING.
    from certgym.dsl.schema import Substrate
    from certgym.engine.compose import materialize
    from certgym.engine.registry import engine_for
    from certgym.generation.mock import mock_spec
    from certgym.oracle.registry import oracle_for
    cmd = "leap over the lava pit and collect all the coins to reach the flag"
    level = materialize(mock_spec(cmd, seed=0, substrate=Substrate.PLATFORMER))
    report = audit_coherence(cmd, level, engine_for(Substrate.PLATFORMER),
                             oracle_for(Substrate.PLATFORMER), CFG.budget,
                             substrate=Substrate.PLATFORMER)
    assert report.verdicts, "audit should still run"
    assert report.ok is True, "positive-only substrate must not hard-reject"
    assert all(v.verdict != Verdict.MISSING for v in report.verdicts)


def test_audit_is_deterministic():
    level = build(["@DG",
                   "...",
                   "k.."])
    a = _audit("find the key to unlock the door", level)
    b = _audit("find the key to unlock the door", level)
    assert [(v.kind, v.verdict) for v in a.verdicts] == [(v.kind, v.verdict) for v in b.verdicts]

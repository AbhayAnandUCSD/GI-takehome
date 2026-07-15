"""Tests for the ablation-based coherence / load-bearing audit.

Grid BFS is complete, so the audit's verdicts are proofs: a mechanic is COSMETIC
iff the level is still solvable once that mechanic can no longer be used (door
kept shut / box made immovable), and load-bearing (SATISFIED) iff that makes it
unsolvable. Levels are hand-built from ASCII so each test pins one behavior.

Requirement extraction is LLM-only (`requirements.extract`), so these tests inject
a `RequirementDAG` directly into `audit_coherence(dag=...)` — the point here is the
ablation PROOF, not the command→requirements parse. The two certify-integration
tests use a tiny fake client so the full certify→coherence wiring runs with no key.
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
from certgym.requirements.extract import Requirement, RequirementDAG, RequirementKind as RK

CFG = RunConfig()


def _dag(cmd, *kinds):
    """Build a RequirementDAG directly (bypasses the LLM extractor) — every kind
    load-bearing by default, matching what the extractor would emit for these prompts."""
    return RequirementDAG(command=cmd, requirements=tuple(Requirement(k) for k in kinds))


def _dag_necessity(cmd, *kinds):
    """Same, but every kind carries the prompt's NECESSITY claim ("the sole way in") —
    what the extractor emits for 'a portal is the only route to the sealed vault'."""
    return RequirementDAG(command=cmd,
                          requirements=tuple(Requirement(k, necessity=True) for k in kinds))


class _FakeClient:
    """A stand-in LLM client for the certify-integration tests: `available` and a
    `structured` that returns a canned KEY_GATES_DOOR requirement, so certify's
    coherence stage runs the real extractor-parse → ablation path with no network."""
    available = True

    def structured(self, system, user, schema, schema_name):
        return {"requirements": [{"kind": "key_gates_door", "load_bearing": True,
                                  "unsatisfiable": False, "count": None, "note": ""}],
                "stages": []}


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


def _audit(cmd, level, *kinds):
    return audit_coherence(cmd, level, GridEngine, GridBFSOracle(), CFG.budget,
                           dag=_dag(cmd, *kinds))


def _audit_necessity(cmd, level, *kinds):
    return audit_coherence(cmd, level, GridEngine, GridBFSOracle(), CFG.budget,
                           dag=_dag_necessity(cmd, *kinds))


# --- blocking mechanics: doors ---------------------------------------------- #
def test_cosmetic_door_is_detected():
    # door at (1,0) is bypassable via row 1 -> key never needed
    level = build(["@DG",
                   "...",
                   "k.."])
    report = _audit("find the key to unlock the door", level, RK.KEY_GATES_DOOR)
    v = report.verdict_for(RK.KEY_GATES_DOOR)
    assert v is not None and v.verdict == Verdict.COSMETIC


def test_loadbearing_door_is_satisfied():
    # walls force the ONLY path through the door at (1,1); removing the key => unsolvable
    level = build(["@#G",
                   ".D.",
                   "k#."])
    report = _audit("find the key to unlock the door", level, RK.KEY_GATES_DOOR)
    v = report.verdict_for(RK.KEY_GATES_DOOR)
    assert v is not None and v.verdict == Verdict.SATISFIED


# --- blocking mechanics: boxes ---------------------------------------------- #
def test_cosmetic_box_is_detected():
    level = build(["@.G",
                   "$..",
                   "..."])
    report = _audit("push the box out of the way to reach the exit", level, RK.BOX_PUSH)
    v = report.verdict_for(RK.BOX_PUSH)
    assert v is not None and v.verdict == Verdict.COSMETIC


# --- shortcuts: utility vs NECESSITY ----------------------------------------- #
# A portal that merely SHORTENS the route (goal reachable on foot: 8 moves walking,
# 2 via the portal) vs one the goal is genuinely SEALED behind (column of walls).
_SHORTER = ["@O.....",
            ".......",
            ".....OG"]
_SEALED = ["@..#O",
           ".O.#G"]


def test_shortcut_merely_shorter_satisfies_without_a_necessity_claim():
    # UNCHANGED PATH: "warp past the wall" only claims utility, and a real shortcut is
    # exactly what utility means -> SATISFIED, precisely as before this necessity work.
    report = _audit("use the teleporter to skip across the room", build(_SHORTER),
                    RK.TELEPORTER_USED)
    v = report.verdict_for(RK.TELEPORTER_USED)
    assert v is not None and v.verdict == Verdict.SATISFIED
    assert "shortcut" in v.detail
    assert report.ok is True


def test_shortcut_merely_shorter_violates_a_necessity_claim():
    # The BUG this fixes: the prompt promises the ONLY way in, but the goal is walkable
    # (8 moves). A shorter-with-it portal must NOT satisfy "the sole way".
    report = _audit_necessity("a portal is the sole way into the sealed vault",
                              build(_SHORTER), RK.TELEPORTER_USED)
    v = report.verdict_for(RK.TELEPORTER_USED)
    assert v is not None and v.verdict == Verdict.NOT_NECESSARY
    assert report.ok is False
    assert "teleporter_used" in report.reject_reason


def test_shortcut_that_is_the_only_route_satisfies_a_necessity_claim():
    # The vault at x=4 is sealed by the wall column at x=3 — the portal is the only way
    # in, so ablating it is UNSOLVABLE and the prompt's claim is PROVEN.
    report = _audit_necessity("a portal is the sole way into the sealed vault",
                              build(_SEALED), RK.TELEPORTER_USED)
    v = report.verdict_for(RK.TELEPORTER_USED)
    assert v is not None and v.verdict == Verdict.SATISFIED
    assert v.method == "ablation-necessity"
    assert report.ok is True


def test_necessity_claim_is_the_only_behavioural_difference():
    # Byte-identical inputs but for the necessity flag: the audits must agree on the
    # SEALED level (necessity is provable there) and diverge ONLY on the walkable one.
    assert (_audit("x", build(_SEALED), RK.TELEPORTER_USED).verdict_for(RK.TELEPORTER_USED).verdict
            == _audit_necessity("x", build(_SEALED), RK.TELEPORTER_USED)
            .verdict_for(RK.TELEPORTER_USED).verdict == Verdict.SATISFIED)


# --- missing mechanic -------------------------------------------------------- #
def test_missing_key_is_detected():
    level = build(["@.G",
                   "..."])   # no key/door at all
    report = _audit("find the key to unlock the door", level, RK.KEY_GATES_DOOR)
    v = report.verdict_for(RK.KEY_GATES_DOOR)
    assert v is not None and v.verdict == Verdict.MISSING


# --- constraint mechanics: hazards ------------------------------------------ #
def test_cosmetic_hazard_is_detected():
    # hazard off the straight path -> optimal route unaffected
    level = build(["@.G",
                   "^..",
                   "..."])
    report = _audit("deadly lava in the room, reach the goal", level, RK.HAZARD_PRESENT)
    v = report.verdict_for(RK.HAZARD_PRESENT)
    assert v is not None and v.verdict == Verdict.COSMETIC


# --- aggregate verdict ------------------------------------------------------- #
def test_report_not_ok_when_required_mechanic_cosmetic():
    level = build(["@DG",
                   "...",
                   "k.."])
    report = _audit("find the key to unlock the door", level, RK.KEY_GATES_DOOR)
    assert report.ok is False
    assert "key" in report.reject_reason.lower() or "door" in report.reject_reason.lower()


def test_report_ok_when_required_mechanic_loadbearing():
    level = build(["@#G",
                   ".D.",
                   "k#."])
    report = _audit("find the key to unlock the door", level, RK.KEY_GATES_DOOR)
    assert report.ok is True


# --- determinism ------------------------------------------------------------- #
_COSMETIC = ["@DG", "...", "k.."]     # door bypassable -> key cosmetic
_LOADBEARING = ["@#G", ".D.", "k#."]  # only path is through the door


def test_certify_rejects_cosmetic_grid_env():
    # full certify→coherence wiring, driven by the fake extractor client (no network)
    res = certify(build(_COSMETIC), GridEngine, GridBFSOracle(), RunConfig(),
                  command="find the key to unlock the door to the exit", client=_FakeClient())
    assert res.shipped is False
    assert res.reject_stage == "coherence"


def test_certify_ships_coherent_grid_env():
    res = certify(build(_LOADBEARING), GridEngine, GridBFSOracle(), RunConfig(),
                  command="find the key to unlock the door to the exit", client=_FakeClient())
    assert res.shipped is True
    assert res.coherence is not None and res.coherence.ok


def test_certify_skips_coherence_without_client():
    # no extractor client (the offline test path) -> coherence is recorded as skipped,
    # never falsely rejecting; the cosmetic env ships because the gate could not audit it.
    res = certify(build(_COSMETIC), GridEngine, GridBFSOracle(), RunConfig(),
                  command="find the key to unlock the door to the exit")
    assert res.shipped is True
    assert res.reject_stage != "coherence"


def test_gate_off_ships_the_cosmetic_env():
    cfg = replace(RunConfig(), gate_coherence=False)
    res = certify(build(_COSMETIC), GridEngine, GridBFSOracle(), cfg,
                  command="find the key to unlock the door to the exit")
    assert res.shipped is True  # gate disabled -> cosmetic ships (as before)


def test_empty_command_never_falsely_rejects_at_coherence():
    res = certify(build(_LOADBEARING), GridEngine, GridBFSOracle(), RunConfig(), command="")
    assert res.reject_stage != "coherence"


def test_audit_is_deterministic():
    level = build(["@DG",
                   "...",
                   "k.."])
    a = _audit("find the key to unlock the door", level, RK.KEY_GATES_DOOR)
    b = _audit("find the key to unlock the door", level, RK.KEY_GATES_DOOR)
    assert [(v.kind, v.verdict) for v in a.verdicts] == [(v.kind, v.verdict) for v in b.verdicts]

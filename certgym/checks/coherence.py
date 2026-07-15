"""Ablation-based coherence / load-bearing audit.

certify() proves an env is *solvable* and *non-trivial*, but never asks whether a
requested mechanic is *necessary*. A level for "find the key to unlock the door"
can be solvable without ever touching the key — the key is cosmetic.

This module diffs what the prompt asked for (``requirements.extract``) against
what the materialized ``Level`` actually *requires*, by mutating the level and
re-running the oracle:

* **Blocking** affordance (key/door, button, box): keep the barrier, delete the
  affordance (``keys=()`` leaves the door shut; a box becomes an immovable wall).
  Still SOLVABLE ⟹ the barrier was bypassable ⟹ **COSMETIC**; UNSOLVABLE ⟹
  **SATISFIED** (load-bearing).
* **Constraint** (hazard, enemy): remove it and compare the shortest length —
  a shorter solution without it ⟹ it forced a detour ⟹ **SATISFIED**; equal ⟹
  **COSMETIC**.
* **Shortcut** (teleporter): remove it — longer/unsolvable ⟹ real shortcut.

**Utility is not necessity.** Those defaults answer "does this mechanic *matter*?" — a
portal that saves four ticks passes. Some prompts assert something strictly stronger:
"a portal is the *sole* way into the sealed vault" says the goal is UNREACHABLE without
it. When the extractor marks a requirement ``necessity=True``, SATISFIED demands the
ablated level be **UNSOLVABLE**; merely-shorter is ``NOT_NECESSARY`` — the mechanic is
real but the prompt's claim is false (the "sealed" vault has an open corridor). Prompts
that make no such claim (``necessity=False``, the default) are audited exactly as
before, so this is purely additive.

On the grid the BFS oracle is **complete**, so every verdict is a proof. When the
oracle can't settle a verdict within budget, necessity is reported as UNKNOWN and
corroborated by the witness-usage event check.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, List, Optional, Tuple, Type

from ..dsl.schema import Level, ObjectiveType, Substrate
from ..engine.base import Engine
from ..engine.types import Action, Event
from ..oracle.base import Oracle
from ..oracle.result import OracleStatus
from ..requirements.extract import RequirementDAG, RequirementKind as RK, extract


class Verdict(str, Enum):
    SATISFIED = "satisfied"            # present AND load-bearing (proven, on grid)
    COSMETIC = "cosmetic"              # present but the level is solvable ignoring it
    MISSING = "missing"               # required by the prompt, absent from the level
    UNKNOWN_NECESSITY = "unknown"      # oracle couldn't settle necessity within budget
    WARN_SEMANTICS = "warn_semantics"  # present but intent unsatisfiable (e.g. "cross" lethal lava)
    NOT_NECESSARY = "not_necessary"    # useful (it shortens/changes the solution) but the prompt
                                       # claimed it was the ONLY way and the goal is reachable
                                       # without it (proven — the ablated level still solves)


# mechanic classes (how to ablate + interpret)
_BLOCKING, _CONSTRAINT, _SHORTCUT, _OBJECTIVE, _STRUCTURAL, _TERRAIN = (
    "blocking", "constraint", "shortcut", "objective", "structural", "terrain")

# RequirementKind -> the winning-trajectory event that proves it was exercised
_EVENT_OF = {
    RK.KEY_GATES_DOOR: Event.OPEN_DOOR,
    RK.BUTTON_GATES_DOOR: Event.PRESS_BUTTON,
    RK.BOX_PUSH: Event.PUSH_BOX,
    RK.TELEPORTER_USED: Event.TELEPORT,
    RK.COLLECT_N: Event.COLLECT_PICKUP,
    RK.CARRY_ITEM: Event.PLACE_ITEM,
    RK.SHOOT_TARGET: Event.SHOOT,
}


@dataclass(frozen=True)
class MechVerdict:
    kind: RK
    verdict: Verdict
    method: str = ""          # "ablation" | "witness-usage" | "presence"
    detail: str = ""
    load_bearing_required: bool = True


@dataclass
class CoherenceReport:
    command: str
    verdicts: List[MechVerdict] = field(default_factory=list)
    ok: bool = True
    reject_reason: str = ""

    def verdict_for(self, kind: RK) -> Optional[MechVerdict]:
        return next((v for v in self.verdicts if v.kind == kind), None)


# --------------------------------------------------------------------------- #
# presence + ablation, per requirement kind (grid)                             #
# --------------------------------------------------------------------------- #
def _non_button_doors(level: Level):
    return [d for d in level.doors if not d.button_controlled]


def _present(kind: RK, level: Level) -> bool:
    if kind == RK.STAGE_ORDER:
        rs = getattr(level, "resolved_stages", None)
        return bool(rs) and len(rs()) > 1
    # grid kinds — getattr-guarded so a non-grid Level can't AttributeError
    keys = getattr(level, "keys", ())
    doors = getattr(level, "doors", ())
    if kind == RK.KEY_GATES_DOOR:
        return bool(keys) and any(not getattr(d, "button_controlled", False) for d in doors)
    if kind == RK.BUTTON_GATES_DOOR:
        return bool(getattr(level, "buttons", ())) and any(getattr(d, "button_controlled", False) for d in doors)
    if kind == RK.BOX_PUSH:
        return bool(getattr(level, "boxes", ()))
    if kind == RK.HAZARD_PRESENT:
        return bool(getattr(level, "hazards", ()))
    if kind == RK.PATROL_ENEMY:
        return any(not getattr(e, "is_chase", False) for e in getattr(level, "enemies", ()))
    if kind == RK.CHASE_ENEMY:
        return any(getattr(e, "is_chase", False) for e in getattr(level, "enemies", ()))
    if kind == RK.TELEPORTER_USED:
        return bool(getattr(level, "teleporters", ()))
    if kind == RK.ICE_PRESENT:
        return bool(getattr(level, "ice", ()))
    if kind == RK.MUD_PRESENT:
        return bool(getattr(level, "mud", ()))
    if kind == RK.SHOOT_TARGET:
        isr = getattr(level, "is_ranged", None)
        return bool(isr()) if isr else False
    if kind == RK.COLLECT_N:
        return bool(getattr(level, "pickups", ()))
    if kind == RK.CARRY_ITEM:
        return getattr(level, "item", None) is not None and getattr(level, "target", None) is not None
    if kind == RK.REACH_GOAL:
        return getattr(level, "goal", None) is not None
    if kind == RK.MULTI_ROOM:
        return bool(getattr(level, "walls", ()))
    return False


def _mech_class(kind: RK) -> str:
    return {
        RK.KEY_GATES_DOOR: _BLOCKING, RK.BUTTON_GATES_DOOR: _BLOCKING, RK.BOX_PUSH: _BLOCKING,
        RK.HAZARD_PRESENT: _CONSTRAINT, RK.PATROL_ENEMY: _CONSTRAINT, RK.CHASE_ENEMY: _CONSTRAINT,
        RK.TELEPORTER_USED: _SHORTCUT,
        # ice/mud are TERRAIN: their behaviour (slide / slow) is load-bearing iff
        # removing it (tile -> normal floor) CHANGES the ticks-to-win. Ice as a
        # slide-shortcut saves ticks; mud as a slow tile costs ticks. (Testing them
        # as walls only proved 'you stepped on it', not that the behaviour mattered.)
        RK.ICE_PRESENT: _TERRAIN, RK.MUD_PRESENT: _TERRAIN,
        # aim-shoot: remove the ability to shoot (switch + guard) and the gate never
        # opens -> unsolvable proves the shot (mouse-delta channel) is load-bearing.
        RK.SHOOT_TARGET: _BLOCKING,
        RK.COLLECT_N: _OBJECTIVE, RK.CARRY_ITEM: _OBJECTIVE, RK.REACH_GOAL: _OBJECTIVE,
        RK.MULTI_ROOM: _STRUCTURAL,
    }.get(kind, _STRUCTURAL)


def _ablate(kind: RK, level: Level) -> Level:
    """Return a level with the mechanic's *affordance* removed (barrier kept)."""
    if kind == RK.KEY_GATES_DOOR:
        return replace(level, keys=())                       # door stays shut
    if kind == RK.BUTTON_GATES_DOOR:
        return replace(level, buttons=())                    # button-door stays shut
    if kind == RK.BOX_PUSH:
        return replace(level, walls=tuple(sorted(set(level.walls) | set(level.boxes))),
                       boxes=())                             # box -> immovable wall
    if kind == RK.HAZARD_PRESENT:
        return replace(level, hazards=())
    if kind == RK.PATROL_ENEMY:
        return replace(level, enemies=tuple(e for e in level.enemies if e.is_chase))
    if kind == RK.CHASE_ENEMY:
        return replace(level, enemies=tuple(e for e in level.enemies if not e.is_chase))
    if kind == RK.TELEPORTER_USED:
        return replace(level, teleporters=())
    if kind == RK.ICE_PRESENT:      # ice -> normal FLOOR (kill the slide, keep it walkable)
        return replace(level, ice=())
    if kind == RK.MUD_PRESENT:      # mud -> normal FLOOR (kill the slow, keep it walkable)
        return replace(level, mud=())
    if kind == RK.SHOOT_TARGET:     # remove the ability to shoot: the switch/guard gate
        # stays shut. Dropping the turret ALSO makes FIRE impossible (fire is gated on
        # the firing station) — so this proves both the shot AND the turret load-bearing.
        return replace(level, switches=(), shoot_enemies=False, turret=None)
    return level


def _references_objective(kind: RK, level: Level) -> bool:
    """True if ablating this affordance would make the QUEST trivially unsatisfiable
    (the key/button is itself a sub-goal) — then skip ablation, use witness-usage."""
    leaves = [l for stage in level.resolved_stages() for l in stage]
    kinds = {l.type for l in leaves}
    if kind == RK.KEY_GATES_DOOR:
        return ObjectiveType.COLLECT_KEY in kinds
    if kind == RK.BUTTON_GATES_DOOR:
        return ObjectiveType.PRESS_BUTTON in kinds
    return False


# --------------------------------------------------------------------------- #
# oracle helpers                                                               #
# --------------------------------------------------------------------------- #
def _solve(level, engine_cls, oracle, budget):
    eng = engine_cls.instantiate(level)
    eng.reset()
    return oracle.solve(eng, budget)


def _witness_events(level, engine_cls, witness) -> set:
    eng = engine_cls.instantiate(level)
    eng.reset()
    evs = set()
    for act in witness or ():
        sr = eng.step(act)
        evs.add(sr.event)
        if sr.terminated:
            break
    return evs


def _ticks_to_win(level, engine_cls, witness):
    """Real timesteps a witness takes to reach a win (not action count — ice slides
    are 1 action / few ticks, a mud step is 1 action / 2 ticks). Used to test whether
    a terrain's *behaviour* (slide/slow) actually changes the solution. None if the
    witness doesn't win."""
    if not witness:
        return None
    eng = engine_cls.instantiate(level)
    eng.reset()
    for act in witness:
        sr = eng.step(act)
        if sr.terminated:
            return sr.info.get("t") if sr.success else None
    return None


def _substrate_of(engine_cls: Type[Engine]) -> Substrate:
    return Substrate.GRID


def _necessity_verdict(kind, req, st, lb, evidence: str) -> Optional[MechVerdict]:
    """The stronger claim: the prompt said this mechanic is the ONLY way through.

    Utility ("it shortens the path") is NOT necessity ("the goal is unreachable without
    it"). For a requirement the extractor marked ``necessity``, only an UNSOLVABLE
    ablation proves the claim — the ablated level still solving is a disproof, however
    much longer that alternative route is.

    Returns None when the requirement makes no necessity claim (the default — the caller
    then applies the unchanged utility logic) or when the oracle didn't settle the
    ablation, so an UNKNOWN can never masquerade as a necessity disproof.
    """
    if not req.necessity:
        return None
    if st == OracleStatus.UNSOLVABLE:
        return MechVerdict(kind, Verdict.SATISFIED, "ablation-necessity",
                           "the prompt claims this is the only way, and ablating it makes the "
                           "level UNSOLVABLE — necessity proven", lb)
    if st == OracleStatus.SOLVABLE:
        return MechVerdict(kind, Verdict.NOT_NECESSARY, "ablation-necessity",
                           f"the prompt claims this is the ONLY way, but {evidence} — the claim "
                           f"is false (it is merely useful)", lb)
    return None   # UNKNOWN -> caller falls through to UNKNOWN_NECESSITY


# --------------------------------------------------------------------------- #
# the audit                                                                    #
# --------------------------------------------------------------------------- #
def audit_coherence(command: str, level: Level, engine_cls: Type[Engine],
                    oracle: Oracle, budget, witness: Optional[List[Action]] = None,
                    substrate: Optional[Substrate] = None,
                    client: Any = None,
                    dag: Optional[RequirementDAG] = None) -> CoherenceReport:
    substrate = substrate or _substrate_of(engine_cls)
    complete = bool(getattr(oracle, "complete", False))
    # The answer-key. Normally the LLM extractor reads ONLY ``command`` — never this
    # ``level`` — so it stays independent of the (also-LLM) generator. A pre-built ``dag``
    # may be injected instead (the test suite constructs requirements directly, so the
    # ablation proof can be exercised with no LLM/key).
    if dag is None:
        dag = extract(command, substrate, client=client)

    report = CoherenceReport(command=command)

    # baseline shortest solution (reuse a provided witness if given)
    base = _solve(level, engine_cls, oracle, budget)
    base_ok = base.status == OracleStatus.SOLVABLE and base.witness is not None
    base_len = len(base.witness) if base_ok else None
    base_witness = witness if witness is not None else (base.witness if base_ok else None)
    used_events = _witness_events(level, engine_cls, base_witness) if base_witness else set()
    base_ticks = _ticks_to_win(level, engine_cls, base_witness) if base_witness else None

    for req in dag.requirements:
        kind = req.kind
        mv = _audit_one(kind, req, level, engine_cls, oracle, budget,
                        complete, base_ok, base_len, used_events, base_ticks)
        report.verdicts.append(mv)

    # aggregate: a load-bearing-required mechanic that is COSMETIC, MISSING, or (when the
    # prompt claimed it was the only way) NOT_NECESSARY fails.
    bad = [v for v in report.verdicts
           if v.load_bearing_required
           and v.verdict in (Verdict.COSMETIC, Verdict.MISSING, Verdict.NOT_NECESSARY)]
    if bad:
        report.ok = False
        first = bad[0]
        report.reject_reason = (
            f"{first.kind.value} is {first.verdict.value}: {first.detail}")
    return report


def _audit_stage_order(level, engine_cls, oracle, budget, base_len, lb):
    """A staged prompt must produce a real multi-stage quest (presence is checked by
    the caller — a single-stage level is MISSING). Here we report whether the order
    is **geometrically gated** (a genuine dungeon: reversing the stages is unsolvable)
    vs enforced only by the win predicate. Per-stage necessity is covered by each
    stage's own mechanic audit (KEY/BUTTON/COLLECT) + the engine's monotonic order,
    so this never hard-rejects on triviality (that test misfires on physical gates)."""
    stages = level.resolved_stages()
    if len(stages) < 2:
        return MechVerdict(RK.STAGE_ORDER, Verdict.SATISFIED, "presence",
                           "single-stage (degenerate)", lb)
    rev = tuple(reversed(stages))
    rres = _solve(replace(level, stages=rev, objective=rev[-1][0]), engine_cls, oracle, budget)
    gated = rres.status == OracleStatus.UNSOLVABLE
    detail = ("multi-stage quest; the order is geometrically gated (a real dungeon)"
              if gated else "multi-stage quest; order enforced by the win predicate")
    return MechVerdict(RK.STAGE_ORDER, Verdict.SATISFIED, "permute", detail, lb)


def _audit_one(kind, req, level, engine_cls, oracle, budget,
               complete, base_ok, base_len, used_events, base_ticks=None) -> MechVerdict:
    lb = req.load_bearing
    mech_class = _mech_class(kind)

    # presence
    if not _present(kind, level):
        return MechVerdict(kind, Verdict.MISSING, "presence",
                           "requested by the prompt but not materialized", lb)

    # staged quest: verify each stage adds real work (no trivial/fake stage) and
    # report whether the order is geometrically gated.
    if kind == RK.STAGE_ORDER:
        return _audit_stage_order(level, engine_cls, oracle, budget,
                                  base_len if base_ok else None, lb)

    # unsatisfiable-intent (e.g. "cross" a lethal hazard): present, but flag it
    if req.unsatisfiable:
        return MechVerdict(kind, Verdict.WARN_SEMANTICS, "presence",
                           req.note, load_bearing_required=False)

    # objective-enforced / structural: presence is sufficient
    if mech_class in (_OBJECTIVE, _STRUCTURAL):
        return MechVerdict(kind, Verdict.SATISFIED, "presence",
                           "objective-enforced" if mech_class == _OBJECTIVE else "structural",
                           load_bearing_required=(mech_class == _OBJECTIVE))

    # TERRAIN (ice/mud): ablate the tile to normal FLOOR (kill the slide/slow, keep it
    # walkable) and compare ticks-to-win. If the behaviour changes the clock (or makes
    # it unsolvable), it is load-bearing; if the clock is unchanged, the terrain was
    # cosmetic. This tests the BEHAVIOUR, not mere presence.
    if mech_class == _TERRAIN:
        if not base_ok:
            return MechVerdict(kind, Verdict.UNKNOWN_NECESSITY, "ablation",
                               "baseline not solved within budget", lb)
        res = _solve(_ablate(kind, level), engine_cls, oracle, budget)
        if res.status == OracleStatus.SOLVABLE:
            at = _ticks_to_win(_ablate(kind, level), engine_cls, res.witness)
        else:
            at = None
        # "the only way across is the ice" is a necessity claim: solvable-as-plain-floor
        # disproves it no matter how the clock moved. Default (necessity=False) -> None.
        nec = _necessity_verdict(kind, req, res.status, lb,
                                 f"the level is still solvable with the tile as a normal floor "
                                 f"(ticks {base_ticks} -> {at})")
        if nec is not None:
            return nec
        if res.status == OracleStatus.UNSOLVABLE:
            return MechVerdict(kind, Verdict.SATISFIED, "ablation-ticks",
                               "removing the slide/slow (tile -> floor) makes it unsolvable", lb)
        if res.status == OracleStatus.SOLVABLE:
            if base_ticks is not None and at is not None and at != base_ticks:
                return MechVerdict(kind, Verdict.SATISFIED, "ablation-ticks",
                                   f"terrain changes ticks-to-win ({base_ticks}->{at} as floor)", lb)
            return MechVerdict(kind, Verdict.COSMETIC, "ablation-ticks",
                               f"no effect on ticks-to-win ({base_ticks}=={at} as floor)", lb)
        return MechVerdict(kind, Verdict.UNKNOWN_NECESSITY, "ablation",
                           f"ablated status {res.status.value}", lb)

    ev = _EVENT_OF.get(kind)
    used = ev in used_events if ev else False

    # affordance is itself a sub-goal -> ablation is trivial; fall back to usage
    if mech_class == _BLOCKING and _references_objective(kind, level):
        v = Verdict.SATISFIED if used else Verdict.COSMETIC
        return MechVerdict(kind, v, "witness-usage",
                           f"affordance is a sub-goal; event fired={used}", lb)

    if not base_ok:
        return MechVerdict(kind, Verdict.UNKNOWN_NECESSITY, "ablation",
                           "baseline not solved within budget", lb)

    ablated = _ablate(kind, level)
    res = _solve(ablated, engine_cls, oracle, budget)
    st, alen = res.status, (len(res.witness) if res.witness else None)

    if mech_class == _BLOCKING:
        if st == OracleStatus.SOLVABLE:
            return MechVerdict(kind, Verdict.COSMETIC, "ablation",
                               f"solvable in {alen} with affordance removed (bypassable)", lb)
        if st == OracleStatus.UNSOLVABLE:
            return MechVerdict(kind, Verdict.SATISFIED, "ablation",
                               "removing the affordance makes it unsolvable", lb)
        # UNKNOWN = budget exhausted on grid (BFS is complete, so this is not a
        # necessity proof). Witness-usage is a hint, NOT a proof — never upgrade to
        # SATISFIED here, or we'd stamp a bypassable door load-bearing without proof.
        return MechVerdict(kind, Verdict.UNKNOWN_NECESSITY, "ablation",
                           f"ablation hit the search budget (UNKNOWN); "
                           f"winning-trajectory event fired={used}", lb)

    if mech_class == _CONSTRAINT:
        if st == OracleStatus.SOLVABLE and alen is not None and base_len is not None:
            if alen < base_len:
                return MechVerdict(kind, Verdict.SATISFIED, "ablation",
                                   f"forces a detour ({base_len}->{alen} when removed)", lb)
            return MechVerdict(kind, Verdict.COSMETIC, "ablation",
                               f"no effect on the optimal path (len {base_len}=={alen})", lb)
        return MechVerdict(kind, Verdict.UNKNOWN_NECESSITY, "ablation",
                           f"ablated status {st.value}", lb)

    if mech_class == _SHORTCUT:
        # "the portal is the SOLE way into the sealed vault" claims necessity, not utility:
        # a still-solvable ablation disproves it even when the walk is longer. Prompts that
        # merely ask for a shortcut (necessity=False, the default) skip this entirely.
        nec = _necessity_verdict(kind, req, st, lb,
                                 f"the level is still solvable without it "
                                 f"(optimal path {base_len} -> {alen} when removed)")
        if nec is not None:
            return nec
        if st == OracleStatus.UNSOLVABLE:
            return MechVerdict(kind, Verdict.SATISFIED, "ablation",
                               "the shortcut was the only route", lb)
        if st == OracleStatus.SOLVABLE and alen is not None and base_len is not None:
            if alen > base_len:      # removing it LENGTHENS the path -> a real shortcut
                return MechVerdict(kind, Verdict.SATISFIED, "ablation",
                                   f"a real shortcut: optimal path {base_len}->{alen} when removed", lb)
            # alen <= base_len: the portal is unused, or a NET OBSTACLE the solution
            # detours around (removing it shortens the path) — not load-bearing either way.
            why = ("a net obstacle the solution avoids" if alen < base_len
                   else "unused on the optimal path")
            return MechVerdict(kind, Verdict.COSMETIC, "ablation",
                               f"{why} (len {base_len} -> {alen} when removed)", lb)
        return MechVerdict(kind, Verdict.UNKNOWN_NECESSITY, "ablation",
                           f"ablated status {st.value}", lb)

    return MechVerdict(kind, Verdict.UNKNOWN_NECESSITY, "none", "unhandled mechanic class", lb)

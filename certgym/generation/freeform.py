"""Freeform generation: the LLM authors the concrete level DIRECTLY (ASCII), no knobs.

This is the deliberate opposite of the DSL path (``generator.py`` -> ``materialize``): instead
of emitting typed knobs that procedural code turns into a *guaranteed-valid* layout, the model
**draws the tiles itself**. The very same ``certify()`` gate then scores the result, so the
DSL-vs-freeform ship-rate *through the identical gate* is an apples-to-apples measure of the one
question that decides the roadmap: **is uncaged generation good enough?**

Scope: the model draws within the existing ``Level`` vocabulary (walls / goal / keys / doors /
lava / buttons / pickups / boxes / item / target / enemies / teleporters). Two entities aren't a
single-cell fact:

* **Teleporters** are paired glyphs (``p``/``P`` and ``q``/``Q``) — fully LLM-specified.
* **Enemies** are marked by one start cell (``E``) and expanded into a ping-pong patrol *here*,
  reusing the procedural ``_patrol_from``. That injects a sliver of procedural help into the
  freeform arm — **disclosed** in the bake-off report — because a patrol path can't be a glyph.

Malformed output (bad ASCII, missing agent, unopenable doors, unreachable goal) is *expected*
and is counted, never hidden — it is exactly the signal we are after.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Set, Tuple

from ..checks.pipeline import CertResult, certify
from ..config import RunConfig
from ..dsl.schema import (
    Door,
    Enemy,
    Key,
    Level,
    ObjectiveSpec,
    ObjectiveType,
    Pos,
    RewardSpec,
    Substrate,
    Teleporter,
)
from ..engine.grid.generators import _bfs_dist, _bfs_path, _ensure_connected, _patrol_from
from ..engine.registry import engine_for
from ..oracle.registry import oracle_for
from .feedback import describe_failure
from .llm_client import LLMClient, LLMError


# --------------------------------------------------------------------------- #
# Legend + prompt                                                             #
# --------------------------------------------------------------------------- #
_LEGEND = """\
# wall (impassable)          . floor (walkable)          @ agent start (EXACTLY one)
G goal tile (reach_goal)     L lava / deadly hazard
k / j / m  keys of color 0 / 1 / 2
D / R / F  locked doors of color 0 / 1 / 2  (opened by the matching key: k->D, j->R, m->F)
b button   B button-door  (stepping on ANY button opens ALL button-doors)
* pickup (collect_all)      i item   t target  (pick_and_place: carry i onto t)
x sokoban box (pushable)    E enemy start (patrols automatically; touching it = death)
p / P  first teleporter pair   q / Q  second teleporter pair  (step on one -> emerge at its twin)"""

FREEFORM_SYSTEM = f"""You DESIGN 2D grid environments for a navigation agent by DRAWING them directly as ASCII art. A solver then CERTIFIES your level is reliably solvable before it is used, so a broken or unsolvable level is wasted — draw carefully.

Legend (use ONLY these glyphs):
{_LEGEND}

Output format — EXACTLY this, nothing else:
1. One rectangular grid inside a triple-backtick fence. Every row the SAME length. Border it with walls.
2. On the next line: a JSON object, e.g.  {{"objective": "reach_goal", "horizon": 140}}
   objective is one of: reach_goal, collect_all, pick_and_place.

Design rules (critical — the level is REJECTED if it fails any):
- SOLVABLE: there must be a walkable path from @ to the objective. If you put a locked door on the ONLY path, place its matching key on the agent's side of that door. Every locked door needs its matching key somewhere reachable; every button-door needs a button. Do NOT wall off the goal or bury it behind hazards with no way around.
- FAITHFUL: match the objective to the command (gather/collect -> collect_all with 3+ pickups; carry/deliver/bring -> pick_and_place with one i and one t; otherwise reach_goal walking to G).
- NON-TRIVIAL: at least ~10 wide and ~7 tall, and the objective several moves from @ (not adjacent).
- Prefer 1-3 mechanics that FIT the theme rather than piling on everything.
"""


def build_freeform_prompt(command: str, feedback: Optional[str] = None) -> str:
    user = (f"Command: {command!r}\n"
            "Draw the best level for this command. Output the grid fence, then the JSON line, and nothing else.")
    if feedback:
        user += f"\n\n{feedback}"
    return user


# --------------------------------------------------------------------------- #
# Parser                                                                      #
# --------------------------------------------------------------------------- #
class FreeformParseError(ValueError):
    """The model's output could not be turned into a Level (counted, not hidden)."""


_KEY_COLORS = {"k": 0, "j": 1, "m": 2}
_DOOR_COLORS = {"D": 0, "R": 1, "F": 2}
_GLYPHS = set("#.@GLkjmDRFbB*itxEpPqQ ")


def _looks_like_grid_row(line: str) -> bool:
    core = line.strip()
    if len(core) < 3:
        return False
    good = sum(1 for c in core if c in _GLYPHS)
    return good / len(core) >= 0.8 and any(c in "#." for c in core)


def _extract_grid(text: str) -> List[str]:
    """Pull the ASCII grid out of the model's reply (fence first, else a run of grid-like lines)."""
    best: List[str] = []
    for body in re.findall(r"```[a-zA-Z0-9]*\n(.*?)```", text, re.DOTALL):
        rows = [ln for ln in body.splitlines() if _looks_like_grid_row(ln)]
        if len(rows) > len(best):
            best = rows
    if best:
        return best
    block: List[str] = []
    for ln in text.splitlines():
        if _looks_like_grid_row(ln):
            block.append(ln)
        else:
            if len(block) > len(best):
                best = block
            block = []
    if len(block) > len(best):
        best = block
    return best


def _extract_json(text: str) -> Dict:
    fallback: Dict = {}
    for m in re.finditer(r"\{[^{}]*\}", text):
        try:
            d = json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(d, dict) and ("objective" in d or "horizon" in d):
            return d
        if not fallback and isinstance(d, dict):
            fallback = d
    return fallback


def _infer_objective(goal, pickups, item, target) -> ObjectiveType:
    if item is not None and target is not None:
        return ObjectiveType.PICK_AND_PLACE
    if pickups:
        return ObjectiveType.COLLECT_ALL
    return ObjectiveType.REACH_GOAL


def parse_freeform(text: str, seed: int = 0) -> Level:
    """Turn a freeform reply (ASCII grid + JSON header) into a concrete ``Level``.

    Raises ``FreeformParseError`` on output that can't form a level at all (no grid, no agent,
    too small). Everything else — unopenable doors, unreachable goals, trivial layouts — is left
    for the certify gate to reject, so the *reason* a freeform level fails is real signal.
    """
    grid = _extract_grid(text)
    grid = [ln for ln in grid if ln.strip() != ""]
    if not grid:
        raise FreeformParseError("no ASCII grid found in the output")
    W = max(len(ln) for ln in grid)
    H = len(grid)
    if W < 3 or H < 3:
        raise FreeformParseError(f"grid too small ({W}x{H})")
    grid = [ln.ljust(W, "#") for ln in grid]  # pad ragged rows with wall

    walls: Set[Pos] = set()
    hazards: List[Pos] = []
    pickups: List[Pos] = []
    boxes: List[Pos] = []
    buttons: List[Pos] = []
    keys: List[Key] = []
    doors: List[Door] = []
    enemy_cells: List[Pos] = []
    tele: Dict[str, Pos] = {}
    agent: Optional[Pos] = None
    goal: Optional[Pos] = None
    item: Optional[Pos] = None
    target: Optional[Pos] = None

    for y, row in enumerate(grid):
        for x in range(W):
            c = row[x]
            if c == " ":
                c = "."
            p = (x, y)
            if c == "#":
                walls.add(p)
            elif c == ".":
                continue
            elif c == "@":
                agent = agent or p
            elif c == "G":
                goal = goal or p
            elif c == "L":
                hazards.append(p)
            elif c in _KEY_COLORS:
                keys.append(Key(pos=p, color=_KEY_COLORS[c]))
            elif c in _DOOR_COLORS:
                doors.append(Door(pos=p, color=_DOOR_COLORS[c]))
            elif c == "b":
                buttons.append(p)
            elif c == "B":
                doors.append(Door(pos=p, color=0, button_controlled=True))
            elif c == "*":
                pickups.append(p)
            elif c == "i":
                item = item or p
            elif c == "t":
                target = target or p
            elif c == "x":
                boxes.append(p)
            elif c == "E":
                enemy_cells.append(p)
            elif c in "pPqQ":
                tele.setdefault(c, p)
            # anything else: silently treated as floor

    if agent is None:
        raise FreeformParseError("no agent start '@' in the grid")

    teleporters: List[Teleporter] = []
    if "p" in tele and "P" in tele:
        teleporters.append(Teleporter(a=tele["p"], b=tele["P"]))
    if "q" in tele and "Q" in tele:
        teleporters.append(Teleporter(a=tele["q"], b=tele["Q"]))

    # enemies: expand each marked cell into a ping-pong patrol (disclosed scaffolding)
    rng = random.Random(seed * 131 + 7)
    occupied: Set[Pos] = set(walls)
    for coll in (keys, doors):
        for e in coll:
            occupied.add(e.pos)
    for grp in (buttons, pickups, boxes, hazards, enemy_cells):
        occupied.update(grp)
    for pt in (agent, goal, item, target):
        if pt is not None:
            occupied.add(pt)
    for tp in teleporters:
        occupied.add(tp.a)
        occupied.add(tp.b)
    enemies: List[Enemy] = []
    for cell in enemy_cells:
        path = _patrol_from(cell, W, H, walls, occupied - {cell}, rng)
        if len(path) >= 2 and agent not in path:
            enemies.append(Enemy(path=tuple(path), offset=0))
            occupied.update(path)

    meta = _extract_json(text)
    obj_raw = str(meta.get("objective", "")).strip().lower()
    try:
        objective_type = ObjectiveType(obj_raw)
    except Exception:  # noqa: BLE001
        objective_type = _infer_objective(goal, pickups, item, target)
    count = meta.get("count")
    try:
        horizon = int(meta.get("horizon"))
    except Exception:  # noqa: BLE001
        horizon = 0
    if horizon <= 0:
        horizon = W * H + 60

    return Level(
        width=W, height=H, agent_start=agent,
        walls=tuple(sorted(walls)), hazards=tuple(hazards), goal=goal,
        keys=tuple(keys), doors=tuple(doors), buttons=tuple(buttons),
        pickups=tuple(pickups), item=item, target=target,
        boxes=tuple(boxes), enemies=tuple(enemies), teleporters=tuple(teleporters),
        objective=ObjectiveSpec(type=objective_type, count=count),
        reward=RewardSpec(), horizon=horizon, seed=seed,
    )


# --------------------------------------------------------------------------- #
# structural repair — the HYBRID: apply the procedural guarantees to an        #
# LLM-drawn level. Fixes exactly the failure modes freeform exhibits (all at   #
# the oracle stage): sealed/disconnected regions and hazards walling the path. #
# --------------------------------------------------------------------------- #
def _spine_segments(level: Level) -> List[Tuple[Pos, Pos]]:
    """The (src, dst) routes that must be hazard-free for the objective to be solvable.

    Includes mechanic *prerequisites*, not just the objective: a button-door's goal is
    unreachable until the agent reaches the button, and a locked door until the agent fetches
    its key — so those cells are on the true solution path and must be hazard-free too.
    """
    a = level.agent_start
    obj = level.objective.type
    segs: List[Tuple[Pos, Pos]] = []
    if obj == ObjectiveType.PICK_AND_PLACE and level.item is not None and level.target is not None:
        segs += [(a, level.item), (level.item, level.target)]
    elif obj == ObjectiveType.COLLECT_ALL:
        segs += [(a, p) for p in level.pickups]
    elif level.goal is not None:
        segs.append((a, level.goal))
    segs += [(a, k.pos) for k in level.keys]      # keys must be fetchable hazard-free
    segs += [(a, b) for b in level.buttons]       # buttons are prerequisites for their doors
    return segs


def _has_required_entities(level: Level, ot: ObjectiveType) -> bool:
    if ot == ObjectiveType.REACH_GOAL:
        return level.goal is not None
    if ot == ObjectiveType.COLLECT_ALL:
        return len(level.pickups) > 0
    if ot == ObjectiveType.PICK_AND_PLACE:
        return level.item is not None and level.target is not None
    return True


def _occupied_cells(level: Level) -> Set[Pos]:
    occ: Set[Pos] = set(level.walls)
    occ.add(level.agent_start)
    for c in (level.goal, level.item, level.target):
        if c is not None:
            occ.add(c)
    occ.update(level.hazards)
    occ.update(level.pickups)
    occ.update(level.boxes)
    occ.update(level.buttons)
    for k in level.keys:
        occ.add(k.pos)
    for d in level.doors:
        occ.add(d.pos)
    for e in level.enemies:
        occ.update(e.path)
    for t in level.teleporters:
        occ.add(t.a)
        occ.add(t.b)
    return occ


def _farthest_free(dist_map: Dict[Pos, int], occ: Set[Pos]) -> Optional[Pos]:
    cands = [(d, c) for c, d in dist_map.items() if c not in occ]
    if not cands:
        return None
    cands.sort(key=lambda x: (-x[0], x[1]))  # farthest, tie-broken deterministically
    return cands[0][1]


def _fix_doors_keys(level: Level, walls: Set[Pos], notes: List[str]) -> Level:
    """Every locked door must be openable — the generator's invariant, applied as repair:
    a key-door with no matching key gets a key placed on the agent's side; a button-door with no
    button gets a button; if there's no room, the unopenable door is removed."""
    W, H = level.width, level.height
    keys = list(level.keys)
    doors = list(level.doors)
    buttons = list(level.buttons)
    key_colors = {k.color for k in keys}
    occ = _occupied_cells(level)
    kept: List[Door] = []
    door_cells = {d.pos for d in doors}
    changed = False
    for d in doors:
        if d.button_controlled:
            if buttons:
                kept.append(d)
                continue
            dist = _bfs_dist(level.agent_start, W, H, walls | door_cells)
            cell = _farthest_free(dist, occ)
            if cell is not None:
                buttons.append(cell)
                occ.add(cell)
                kept.append(d)
                notes.append("door/key: added a button for an orphan button-door")
            else:
                notes.append("door/key: removed an unopenable button-door")
            changed = True
        elif d.color in key_colors:
            kept.append(d)
        else:
            agent_side = _bfs_dist(level.agent_start, W, H, set(walls) | {d.pos})
            cell = _farthest_free(agent_side, occ)
            if cell is not None:
                keys.append(Key(pos=cell, color=d.color))
                key_colors.add(d.color)
                occ.add(cell)
                kept.append(d)
                notes.append(f"door/key: added a key (color {d.color}) for an orphan door")
            else:
                notes.append(f"door/key: removed an orphan locked door (color {d.color})")
            changed = True
    if not changed:
        return level
    return replace(level, keys=tuple(keys), doors=tuple(kept), buttons=tuple(buttons))


def _ensure_anchor(level: Level, walls: Set[Pos], notes: List[str]) -> Level:
    """The (reconciled) objective must have its anchor entity. If a reach_goal level has no goal,
    promote an orphan carry-target to the goal, else place a goal at the farthest reachable cell —
    mirroring the generator, which always places the objective far from the start."""
    if level.objective.type != ObjectiveType.REACH_GOAL or level.goal is not None:
        return level
    if level.target is not None:
        notes.append("objective: no goal drawn; promoted the orphan target to the goal")
        return replace(level, goal=level.target, target=None)
    occ = _occupied_cells(level)
    goal = _farthest_free(_bfs_dist(level.agent_start, level.width, level.height, walls), occ)
    if goal is None:
        return level
    notes.append("objective: no goal drawn; placed one at the farthest reachable cell")
    return replace(level, goal=goal)


def structural_repair(level: Level) -> Tuple[Level, List[str]]:
    """Apply the procedural generator's structural guarantees to an already-drawn Level.

    Deterministic, general fixes — each mirrors an invariant the procedural generator guarantees by
    construction, applied here as a *repair* to freeform output:
    0. Objective↔entity reconciliation — a declared objective that lacks its entities is reclassified
       to match what was drawn.
    1. Connectivity — carve the fewest walls so every floor cell is one reachable region.
    2. Door/key completeness — every locked door gets a key (on the agent's side) or a button, else
       it is removed.
    3. Objective anchor — a reach_goal level with no goal gets one (promote an orphan target, else the
       farthest reachable cell).
    4. Hazard-free spine — clear the hazards on a shortest route to each objective/key/button cell.

    The LLM still owns the layout and every non-structural choice. Returns the (possibly unchanged)
    level + notes describing what was fixed.
    """
    W, H = level.width, level.height
    notes: List[str] = []

    # 0. reconcile the declared objective with the entities actually drawn
    ot = level.objective.type
    if not _has_required_entities(level, ot):
        new_ot = _infer_objective(level.goal, level.pickups, level.item, level.target)
        if new_ot != ot:
            notes.append(f"objective: '{ot.value}' lacked its entities -> reclassified '{new_ot.value}'")
            level = replace(level, objective=ObjectiveSpec(type=new_ot, count=level.objective.count))

    # 1. connectivity
    walls = set(level.walls)
    connected = _ensure_connected(W, H, walls)
    carved = len(walls) - len(connected)
    if carved:
        notes.append(f"connectivity: carved {carved} wall(s) to unseal/connect the map")
        walls = connected
        level = replace(level, walls=tuple(sorted(walls)))

    # 2. door/key completeness, then 3. objective anchor
    level = _fix_doors_keys(level, walls, notes)
    level = _ensure_anchor(level, walls, notes)

    # 4. hazard-free spine (objective + key + button prerequisites)
    hazards = set(level.hazards)
    spine: Set[Pos] = set()
    for src, dst in _spine_segments(level):
        path = _bfs_path(src, dst, W, H, walls)
        if path:
            spine.update(path)
    cleared = hazards & spine
    if cleared:
        notes.append(f"hazards: cleared {len(cleared)} blocking the solution spine")
        level = replace(level, hazards=tuple(sorted(hazards - cleared)))

    return level, notes


# --------------------------------------------------------------------------- #
# generate -> parse -> certify (with repair), mirroring repair.py             #
# --------------------------------------------------------------------------- #
@dataclass
class FreeformResult:
    command: str
    level: Optional[Level]
    cert: Optional[CertResult]
    reject_stage: Optional[str]
    reject_reason: str
    attempts: int
    shipped: bool
    raw_text: str
    repair_notes: List[str] = field(default_factory=list)

    @property
    def shipped_first_try(self) -> bool:
        return self.shipped and self.attempts == 0


def _parse_feedback(reason: str) -> str:
    return (
        f"Your previous output could not be parsed into a level: {reason}\n"
        "Fix: output ONE rectangular ASCII grid inside a ``` fence (every row the same length, "
        "walls on the border, exactly one '@'), then a JSON line with the objective. Use only the "
        "legend glyphs."
    )


def generate_and_certify_freeform(command: str, cfg: RunConfig, seed: int,
                                  client: Optional[LLMClient] = None,
                                  hybrid: bool = False) -> FreeformResult:
    """Freeform analogue of ``repair.py::generate_and_certify``.

    Cycle: ``complete -> parse_freeform -> [structural_repair] -> certify(level)`` directly (no
    ``materialize`` — the model already produced a concrete Level). On any failure (generation,
    parse, or a certify stage), the specific reason is fed back and we retry up to
    ``cfg.max_repairs`` times.

    ``hybrid=True`` runs the structural-repair pass on each parsed level before certifying — the
    "LLM drafts, procedural code guarantees structure" pipeline.
    """
    client = client or LLMClient(cfg)
    engine_cls = engine_for(Substrate.GRID)
    oracle = oracle_for(Substrate.GRID)

    feedback: Optional[str] = None
    raw = ""
    level: Optional[Level] = None
    cert: Optional[CertResult] = None
    reject_stage: Optional[str] = None
    reject_reason = ""
    notes: List[str] = []

    for attempt in range(cfg.max_repairs + 1):
        try:
            raw = client.complete(system=FREEFORM_SYSTEM,
                                  user=build_freeform_prompt(command, feedback))
        except LLMError as e:
            reject_stage, reject_reason, cert = "generate", str(e), None
            feedback = "The previous attempt produced no usable output. Draw the grid fence and JSON line."
            continue

        try:
            level = parse_freeform(raw, seed=seed)
        except FreeformParseError as e:
            reject_stage, reject_reason, cert = "parse", str(e), None
            feedback = _parse_feedback(str(e))
            continue

        if hybrid:
            level, notes = structural_repair(level)

        cert = certify(level, engine_cls, oracle, cfg)
        if cert.shipped:
            return FreeformResult(command, level, cert, None, "", attempt, True, raw, notes)
        reject_stage, reject_reason = cert.reject_stage, cert.reject_reason
        feedback = describe_failure(cert)

    return FreeformResult(command, level, cert, reject_stage, reject_reason,
                          cfg.max_repairs, False, raw, notes)

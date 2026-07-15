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
from ..dsl.entities import EnemyKind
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
    Switch,
    Teleporter,
)
from ..engine.grid.generators import (
    _bfs_dist, _bfs_path, _ensure_connected, _find_firing, _manh, _patrol_from,
    _raycast, _reach, _reduced)
from ..engine.registry import engine_for
from ..oracle.registry import oracle_for
from .feedback import describe_failure
from .llm_client import LLMClient, LLMError


# --------------------------------------------------------------------------- #
# Legend + prompt                                                             #
# --------------------------------------------------------------------------- #
_LEGEND = """\
#  wall (impassable)     .  floor (walkable)     @  agent start (EXACTLY one)     G  goal tile
L  lava (deadly — you die stepping on it; but a SHOT flies OVER it)
~  ice (you SLIDE in your travel direction until a wall/obstacle stops you)
%  mud (slow — costs extra time to cross)
k j m   keys of color 0 1 2      D R F   locked doors of color 0 1 2   (k opens D, j opens R, m opens F)
b  button      B  button-door   (stepping on ANY button opens ALL button-doors)
*  pickup (collect_all)      i  item  +  t  target   (pick_and_place: carry i onto t)
x  box (push one cell)       =  plate   (box_on_target: push a box onto the plate)
E  patrol enemy (paces a corridor automatically; touch = death)
C  chaser (HUNTS you when you are within ~5 tiles; give it OPEN space so it can be evaded)
S  switch (SHOOT it to open its door)      |  switch-door (NO key — only a shot opens it)
p P   first teleporter pair      q Q   second teleporter pair   (step on one -> emerge at its twin)
(A firing TURRET is placed for you automatically wherever it can see the switch — you do NOT draw it.)"""

FREEFORM_SYSTEM = (
"""You DESIGN 2D grid puzzle levels by DRAWING them as ASCII art. A COMPLETE solver then CERTIFIES two things before your level is ever used, and REJECTS it if either fails:
  (1) SOLVABLE  — a valid sequence of moves wins.
  (2) LOAD-BEARING — every mechanic you place actually MATTERS. If the level can be won while IGNORING a mechanic (a guard you just walk around, lava you never had to avoid, a key you never needed), that mechanic is COSMETIC and the level is REJECTED. Place each mechanic ON the critical path.
A broken OR cosmetic level is wasted, so draw deliberately.

Legend — use ONLY these glyphs:
""" + _LEGEND + """

Objective — a JSON object on the line AFTER the grid:
  {"objective": "<type>", "horizon": <int>}
  types: reach_goal | collect_all | pick_and_place | open_door | box_on_target | press_button
    - open_door    : WIN when the keyed door(s) are open — the DOOR is the goal, do NOT draw a G.
    - box_on_target: WIN when a box sits on the plate = — do NOT draw a G.
    - press_button : WIN when the button-door(s) are open.
  Ordered quest (do a sub-goal, THEN reach the exit):
    {"stages": [["shoot_target"], ["reach_goal"]], "horizon": 200}
    each inner list is a stage done in order. Typical: shoot the switch THEN reach G; collect all THEN reach G.

The LOAD-BEARING rule — this is what gets levels REJECTED, so read it:
  KEY / DOOR : the door sits on the ONLY route to the win; the key is on the agent's side of it.
  LAVA       : it walls off every SHORT route so the agent is forced to detour around it.
  GUARD (E/C): it stands on / patrols the ONLY corridor, or forces a real detour or wait.
  BOX        : it blocks the only path (shove it aside), or it is the thing pushed onto the plate.
  SWITCH     : the switch-door | gates the goal, AND the switch S is UNREACHABLE on foot (seal it behind
               lava L / walls) so the agent MUST shoot it. (The turret is auto-placed with a clear line.)
  ICE / MUD  : it lies on the path the agent must travel.
  Self-check before you finish: "if I ERASED this mechanic, could I still win the SAME way?" If yes, it is
  cosmetic — move it onto the critical path or remove it.

Make it REAL, not trivial — spread things out so the solution is a journey, not one step:
  - NEVER put a key right next to its door (or a button next to its door): the key must be a genuine
    DETOUR the agent fetches, then doubles back to the door with it. Same for a box and its plate.
  - Don't cluster all the mechanics next to '@'. Put the objective several moves away.
  - A switch S must be SEALED so a shot is the only way to trigger it — never leave it walkable-to.
  - LAVA: scattered lava the agent simply steps around is FINE when the command only sets a scene
    ("a volcano floor", "a room split by a river of lava") — it is atmosphere, and nothing demands it
    matter. But when the command asks the agent to DODGE / AVOID / CROSS / get PAST the lava, that
    lava is a promise and it must CUT every short route: if a free row or column still runs straight
    from '@' to the objective beside your lava, the agent never had to avoid it, and the level is
    REJECTED as cosmetic. Trace the straight walk FIRST, then plug it. Leave EXACTLY ONE safe way
    around — lava that seals the objective off completely makes the level unwinnable, rejected just
    as hard. The target is a forced DETOUR, not a wall.

Worked examples (study the placement — each mechanic is on the only route):

  open_door — the key gates the one door, which IS the win (no G):
      #########
      #@..#..k#
      #.#.#.#.#
      #...D...#      the D is the single gap between @ and the far side; k is reachable first
      #.#.#.#.#
      #.......#
      #########
  {"objective": "open_door", "horizon": 120}

  reach_goal — lava PLUGS the straight walk; the only way past is one row down:
      ###########
      #@...L...G#
      #....L....#
      #.........#
      ###########      @ and G share row 1, so the lava must sit IN row 1 (at x=5) and
                       seal row 2 under it; the forced detour costs 12 instead of 8
  {"objective": "reach_goal", "horizon": 120}

  staged shoot — S sealed behind lava, | gates G (a turret is auto-placed to see S):
      #############
      #S#.........#
      #L#.........#      S can't be walked to (lava below, walls beside)
      #.#.........#
      #@.....|...G#      | is the switch-door on the way to G; only a shot opens it
      #############
  {"stages": [["shoot_target"], ["reach_goal"]], "horizon": 200}

  chaser in the open — it hunts within ~5, you skirt around it:
      ############
      #@.........#
      #..........#
      #....C.....#
      #.........G#
      ############
  {"objective": "reach_goal", "horizon": 160}

Layout: vary the STRUCTURE to fit the theme — a big maze, an open arena, corridors, or MULTIPLE ROOMS
joined by 1-tile doorways are all good. A "three rooms" / "dungeon" command should draw several
wall-separated rooms connected by narrow gaps (put a locked door or a guard on a doorway to make it
load-bearing). Do not just draw one empty box.

Output — EXACTLY this, nothing else:
  1. ONE rectangular grid inside a triple-backtick fence. Every row the SAME length. Full wall border.
  2. The next line: the JSON object.
Size ~11-16 wide, ~9-13 tall. Prefer 1-3 mechanics that FIT the command and are each LOAD-BEARING, over piling on everything. Match the objective to the command's intent.
""")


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
_GLYPHS = set("#.@GLkjmDRFbB*itxEpPqQ~%CS|= ")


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


def _infer_objective(goal, pickups, item, target, doors=(), boxes=(), switches=()) -> ObjectiveType:
    if item is not None and target is not None:
        return ObjectiveType.PICK_AND_PLACE
    if boxes and target is not None:
        return ObjectiveType.BOX_ON_TARGET          # a box + a plate => push it on
    if pickups:
        return ObjectiveType.COLLECT_ALL
    keyed = [d for d in doors
             if not getattr(d, "button_controlled", False) and not getattr(d, "switch_controlled", False)]
    if keyed and goal is None:
        return ObjectiveType.OPEN_DOOR              # keyed door, no goal tile => the door IS the win
    return ObjectiveType.REACH_GOAL


def _parse_stages(raw) -> Tuple[Tuple[ObjectiveSpec, ...], ...]:
    """Map a freeform JSON 'stages' list (e.g. [["shoot_target"],["reach_goal"]]) to Level.stages."""
    if not isinstance(raw, list) or not raw:
        return ()
    out: List[Tuple[ObjectiveSpec, ...]] = []
    for stage in raw:
        leaves = stage if isinstance(stage, list) else [stage]
        specs: List[ObjectiveSpec] = []
        for leaf in leaves:
            name = str(leaf).strip().lower()
            try:
                ot = ObjectiveType(name)
            except Exception:  # noqa: BLE001
                continue
            specs.append(ObjectiveSpec(type=ot, ref=(0 if ot == ObjectiveType.COLLECT_KEY else None)))
        if specs:
            out.append(tuple(specs))
    return tuple(out)


def _place_turret(agent, S, walls, lava, W, H, block):
    """The ASSISTED turret: find a firing station for switch ``S`` — a reachable cell (!= agent)
    with a clear line to ``S`` (blocked only by walls; a shot flies over lava). Prefer the
    deterministic OBLIQUE placement (exercises the mouse deltaX/deltaY channel); else fall back to
    ANY clear line so a well-drawn switch reliably gets a turret. Returns the cell or None (no line —
    e.g. the switch wasn't sealed / can't be seen; certify then rejects and the loop re-draws)."""
    F, _aim = _find_firing(agent, S, walls, lava, W, H, 5, strict=True, block=block)
    if F is not None:
        return F
    reach = _reach(agent, W, H, walls | set(lava) | set(block))
    for c in sorted(reach, key=lambda c: (-_manh(c, agent), c)):   # farthest first: you navigate to it
        if c == agent or c == S:
            continue
        aim = _reduced(S[0] - c[0], S[1] - c[1])
        if _raycast(c, aim, walls, {S}, W, H) == S:
            return c
    return None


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
    chase_cells: List[Pos] = []
    ice: List[Pos] = []
    mud: List[Pos] = []
    switches: List[Switch] = []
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
            elif c == "C":
                chase_cells.append(p)
            elif c == "~":
                ice.append(p)
            elif c == "%":
                mud.append(p)
            elif c == "S":
                switches.append(Switch(pos=p, ref=0))
            elif c == "|":
                doors.append(Door(pos=p, color=0, switch_controlled=True))
            elif c == "=":
                target = target or p          # plate = a box's drop target (box_on_target)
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

    # enemies: expand each PATROL-marked cell into a ping-pong patrol (disclosed scaffolding)
    rng = random.Random(seed * 131 + 7)
    occupied: Set[Pos] = set(walls)
    for coll in (keys, doors, switches):
        for e in coll:
            occupied.add(e.pos)
    for grp in (buttons, pickups, boxes, hazards, enemy_cells, chase_cells):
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
    # chasers: a homing enemy from its start cell (aggro 5, per the prompt)
    for cell in chase_cells:
        if cell != agent:
            enemies.append(Enemy(kind=EnemyKind.CHASE, start=cell, aggro=5))

    # ASSISTED TURRET: the model draws the switch S (sealed) + the switch-door |; we place the
    # firing turret — the geometric line-of-sight it can't reliably draw — reusing the SAME helper
    # the deterministic ranged generator uses (oblique LOS, switch unreachable-on-foot, turret
    # reachable while the door is still shut). No valid turret (e.g. the switch wasn't sealed) =>
    # turret stays None and certify rejects, and the repair loop feeds that back to the model.
    turret: Optional[Pos] = None
    if switches:
        blocked_gates = frozenset(d.pos for d in doors if d.switch_controlled)
        turret = _place_turret(agent, switches[0].pos, walls, set(hazards), W, H, blocked_gates)

    meta = _extract_json(text)
    count = meta.get("count")
    try:
        horizon = int(meta.get("horizon"))
    except Exception:  # noqa: BLE001
        horizon = 0
    if horizon <= 0:
        horizon = W * H + 60

    # objective + staged quest ------------------------------------------------- #
    stages = _parse_stages(meta.get("stages"))
    if stages:
        objective_type = stages[-1][0].type          # headline = the last stage's leaf
    else:
        obj_raw = str(meta.get("objective", "")).strip().lower()
        try:
            objective_type = ObjectiveType(obj_raw)
        except Exception:  # noqa: BLE001
            objective_type = _infer_objective(goal, pickups, item, target, doors, boxes, switches)
        # a switch with no explicit stages => the implied "shoot the switch THEN reach the exit" quest
        if switches and goal is not None:
            stages = ((ObjectiveSpec(ObjectiveType.SHOOT_TARGET, ref=None),),
                      (ObjectiveSpec(ObjectiveType.REACH_GOAL),))
            objective_type = ObjectiveType.REACH_GOAL

    return Level(
        width=W, height=H, agent_start=agent,
        walls=tuple(sorted(walls)), hazards=tuple(hazards), goal=goal,
        keys=tuple(keys), doors=tuple(doors), buttons=tuple(buttons),
        pickups=tuple(pickups), item=item, target=target,
        boxes=tuple(boxes), enemies=tuple(enemies), teleporters=tuple(teleporters),
        ice=tuple(sorted(ice)), mud=tuple(sorted(mud)),
        switches=tuple(switches), turret=turret, aim_max=5,
        objective=ObjectiveSpec(type=objective_type, count=count),
        stages=stages,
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
    if getattr(level, "turret", None) is not None:
        segs.append((a, level.turret))            # the turret is a prerequisite for a switch-shot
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
        if getattr(d, "switch_controlled", False):
            kept.append(d)                 # a switch-door is opened by a SHOT, never needs a key
            continue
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

    # 1. connectivity — portals count as connections. A region reachable ONLY through a
    # teleporter is not stranded, and carving into it destroys the very level the prompt
    # asked for ("a portal is the sole way into the sealed vault"): the drawing is right,
    # and unsealing it here makes the coherence gate reject the model's own good work.
    walls = set(level.walls)
    connected = _ensure_connected(W, H, walls, links=[(t.a, t.b) for t in level.teleporters])
    carved = len(walls) - len(connected)
    if carved:
        notes.append(f"connectivity: carved {carved} wall(s) to unseal/connect the map")
        walls = connected
        level = replace(level, walls=tuple(sorted(walls)))

    # 2. door/key completeness, then 3. objective anchor
    level = _fix_doors_keys(level, walls, notes)
    level = _ensure_anchor(level, walls, notes)

    # 4. hazard-free spine (objective + key + button prerequisites)
    #
    # The spine must route AROUND hazards (walls | hazards), never through them. Blocking on
    # `walls` alone found a path straight THROUGH the lava and then deleted every hazard on
    # it — which provably forces base_len == ablated_len, so the coherence gate rejected the
    # hazard as cosmetic 100% of the time and no hazard level could ever ship.
    # If no hazard-free route exists the hazards SEAL the level: fall back to clearing the
    # walls-only path so the world stays solvable (certify's oracle is the backstop either way).
    hazards = set(level.hazards)
    spine: Set[Pos] = set()
    for src, dst in _spine_segments(level):
        path = _bfs_path(src, dst, W, H, walls | hazards)
        if not path:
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


# How to make each mechanic LOAD-BEARING — fed back by name when it comes out cosmetic/missing.
_KIND_FIX = {
    "key_gates_door": "put the locked door on the ONLY route to the goal, with its key on the agent's side",
    "button_gates_door": "put the button-door on the only route, the button reachable before it",
    "box_push": "make the box block the only path (shove it aside), or push it onto the plate =",
    "hazard_present": "make the lava wall off EVERY short route so the agent is forced to detour around it",
    "patrol_enemy": "put the guard on the ONLY corridor so the agent must wait for or detour around it",
    "chase_enemy": "give the chaser OPEN space on the route so it forces a real detour",
    "teleporter_used": "make the teleporter the ONLY way through — wall the goal off otherwise",
    "ice_present": "put the ice on the path the agent must travel",
    "mud_present": "put the mud on the path the agent must cross",
    "shoot_target": "seal the switch S behind lava so it can't be walked to, and put its switch-door | on the only route to the goal",
    "collect_n": "spread the pickups so collecting them all is a real tour of the map",
    "carry_item": "put the drop target far from the item so carrying it is real work",
}


def _verify_ranged(level: Level) -> Optional[str]:
    """The deterministic AIM/line-of-sight tool, exposed as ground-truth feedback for the loop.

    A shooting puzzle is only real if (a) the switch opens a gate and (b) a shot can actually REACH
    the switch from somewhere the agent can stand (clear of walls — a shot flies over lava but not
    through walls). ``parse_freeform`` already ran the exact firing-geometry solver (``_place_turret``)
    and stored its result in ``level.turret``; here we translate a failure into a SPECIFIC fix the
    model can act on, instead of the generic "UNSOLVABLE". Returns None if the aim geometry is sound.
    """
    if not level.switches:
        return None
    sdoors = [d for d in level.doors if getattr(d, "switch_controlled", False)]
    if not sdoors:
        return ("You drew a switch S but NO switch-door '|' for it to open — so shooting it does nothing. "
                "Add a '|' on the ONLY route to the goal (it opens only when S is shot), and keep S sealed.")
    if level.turret is None:
        S = level.switches[0].pos
        return (f"AIM CHECK FAILED: the switch S at row {S[1]+1}, col {S[0]+1} CANNOT BE SHOT from anywhere "
                "the agent can stand — a WALL blocks every straight line to it (a shot flies over lava, but "
                "NOT through walls). Fix: open ONE clear straight sight-lane — a full row OR column between S "
                "and a floor cell the agent can reach, with NO walls on it (lava on that lane is fine). Keep S "
                "itself unwalkable (lava/wall on the tiles right next to it) so it can only be hit by a shot.")
    return None


def _critique(cert, command: str, level: Optional[Level] = None) -> str:
    """A SPECIFIC, actionable critique for the verify loop: name the cosmetic/missing mechanic and
    say HOW to make it load-bearing, so the model revises its own draft instead of guessing."""
    stage = cert.reject_stage
    # ranged levels: prefer the deterministic aim-tool's diagnosis — it pinpoints WHY the shot fails
    # (no gate / wall-blocked sight line), which the generic oracle/coherence message can't.
    if level is not None and stage in ("oracle", "coherence"):
        aim = _verify_ranged(level)
        if aim is not None:
            return "It is SOLVABLE only if the shot works, and it does not. " + aim if stage == "oracle" else aim
    if stage == "coherence" and cert.coherence is not None:
        bad = [v for v in cert.coherence.verdicts
               if v.load_bearing_required
               and v.verdict.value in ("cosmetic", "missing", "not_necessary")]
        if bad:
            lines = [f"  - '{v.kind.value}' is {v.verdict.value.upper()} — {v.detail}. "
                     f"Fix: {_KIND_FIX.get(v.kind.value, 'place it on the critical path so removing it breaks the solution')}."
                     for v in bad]
            # NOT_NECESSARY is a different failure than cosmetic: the mechanic DOES help, but the
            # prompt promised it was the only way and a walkable alternative exists. Say so, or the
            # model 'fixes' a level that is already on the critical path.
            only_way = any(v.verdict.value == "not_necessary" for v in bad)
            head = ("Good — it is SOLVABLE, and the mechanic below does help. But the prompt says it is "
                    "the ONLY way, and the solver reached the goal WITHOUT it — so the level breaks its "
                    "own promise. Revise YOUR level so the goal is genuinely UNREACHABLE without it "
                    "(wall off / seal every alternative route); keep everything that already works:"
                    if only_way else
                    "Good — it is SOLVABLE. But a requested mechanic is DECORATIVE (the solver wins while "
                    "IGNORING it), so it is rejected. Revise YOUR level so each of these becomes "
                    "LOAD-BEARING; keep everything that already works:")
            return head + "\n" + "\n".join(lines)
    if stage == "oracle":
        return ("Your level is UNSOLVABLE — the solver found no way to win. You likely sealed the goal / a "
                "key / the switch behind walls or lava with no route, or a locked door has no reachable "
                "matching key. Revise so a walkable path to the objective exists and every gate can open.")
    if stage and stage.startswith("degeneracy"):
        return ("Too TRIVIAL — a do-nothing / naive policy already wins, or the objective sits right next to "
                "the agent. Move the objective several moves away and make the mechanic necessary to reach it.")
    if stage == "static":
        return f"Malformed level: {cert.reject_reason}. Fix that and redraw."
    return f"Rejected at {stage}: {cert.reject_reason}. Revise to fix it."


def generate_and_certify_freeform(command: str, cfg: RunConfig, seed: int,
                                  client: Optional[LLMClient] = None,
                                  hybrid: bool = True) -> FreeformResult:
    """Freeform generation with a CONVERSATIONAL verify loop.

    The model DRAWS a level; the certify gate checks it (SOLVABLE + LOAD-BEARING coherence — the
    command is passed so the coherence audit runs). On failure a SPECIFIC critique (``_critique``:
    which mechanic is cosmetic + how to make it necessary) is fed back AS THE NEXT CONVERSATION
    TURN, so the model revises its OWN previous draft (kept in the message history) rather than
    redrawing blind. Up to ``cfg.max_repairs`` rounds. ``hybrid`` runs ``structural_repair`` on each
    draft first (fixes connectivity, so the model only has to fix LOAD-BEARING).
    """
    client = client or LLMClient(cfg)
    engine_cls = engine_for(Substrate.GRID)
    oracle = oracle_for(Substrate.GRID)

    messages: List[dict] = [
        {"role": "system", "content": FREEFORM_SYSTEM},
        {"role": "user", "content": build_freeform_prompt(command)},
    ]
    raw = ""
    level: Optional[Level] = None
    cert: Optional[CertResult] = None
    reject_stage: Optional[str] = None
    reject_reason = ""
    notes: List[str] = []

    for attempt in range(cfg.max_repairs + 1):
        try:
            raw = client.chat(messages=messages)
        except LLMError as e:
            reject_stage, reject_reason, cert = "generate", str(e), None
            messages.append({"role": "user", "content": "No usable output. Draw the grid fence + the JSON line."})
            continue
        messages.append({"role": "assistant", "content": raw})

        try:
            level = parse_freeform(raw, seed=seed)
        except FreeformParseError as e:
            reject_stage, reject_reason, cert = "parse", str(e), None
            messages.append({"role": "user", "content": _parse_feedback(str(e))})
            continue

        if hybrid:
            level, notes = structural_repair(level)

        cert = certify(level, engine_cls, oracle, cfg, command=command, client=client)   # coherence ON
        if cert.shipped:
            return FreeformResult(command, level, cert, None, "", attempt, True, raw, notes)
        reject_stage, reject_reason = cert.reject_stage, cert.reject_reason
        messages.append({"role": "user", "content": _critique(cert, command, level)})

    return FreeformResult(command, level, cert, reject_stage, reject_reason,
                          cfg.max_repairs, False, raw, notes)

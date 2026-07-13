"""Agent policies that play a certified env off the STRUCTURED observation dict.

Two policies live here:

* ``GreedyPolicy`` — a deterministic, reactive BFS planner used OFFLINE (no API).
  It reads the observation, picks the current subgoal cell, and shortest-paths to
  it over passable tiles. It is intentionally independent of the oracle: it never
  imports the oracle and never sees the certified witness — it re-plans from the
  observation each step.

* ``LLMPolicy`` — asks an ``LLMClient`` to pick one legal move from the ASCII map,
  and falls back to ``GreedyPolicy`` on any failure.

Both play off ``engine.state()`` (the JSON-able dict), never pixels.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Set, Tuple

from ..engine.types import Action

Cell = Tuple[int, int]

# Deterministic neighbour expansion order (matches Action ordering).
_MOVES: List[Tuple[Action, Tuple[int, int]]] = [
    (Action.UP, (0, -1)),
    (Action.DOWN, (0, 1)),
    (Action.LEFT, (-1, 0)),
    (Action.RIGHT, (1, 0)),
]
_DELTA_TO_ACTION: Dict[Tuple[int, int], Action] = {d: a for a, d in _MOVES}


class GreedyPolicy:
    """Deterministic reactive planner. ``act`` never raises."""

    def act(self, state: dict) -> Action:
        try:
            return self._act(state)
        except Exception:
            return Action.WAIT

    # ------------------------------------------------------------------ #
    def _act(self, state: dict) -> Action:
        gs = state.get("grid_size") or [0, 0]
        W, H = int(gs[0]), int(gs[1])
        agent = self._as_cell(state.get("agent"))
        if agent is None or W <= 0 or H <= 0:
            return Action.WAIT

        key_colors = set()
        inv = state.get("inventory") or {}
        for c in inv.get("key_colors", []) or []:
            key_colors.add(int(c))
        holding_item = bool(inv.get("holding_item", False))

        blocked = self._blocked_cells(state, key_colors)

        # Full BFS over passable cells from the agent.
        prev, dist = self._bfs(agent, blocked, W, H)

        subgoals = self._subgoals(state, holding_item)
        target = self._nearest(subgoals, dist)
        if target is not None:
            return self._first_step(prev, agent, target)

        # Direct subgoal unreachable (e.g. a locked door blocks the way). Try to
        # route to the nearest USEFUL uncollected key — one whose colour opens a
        # currently-closed, non-button door.
        key_cells = self._useful_key_cells(state, key_colors)
        key_target = self._nearest(key_cells, dist)
        if key_target is not None:
            return self._first_step(prev, agent, key_target)

        return Action.WAIT

    # ------------------------------------------------------------------ #
    # subgoal selection
    # ------------------------------------------------------------------ #
    def _subgoals(self, state: dict, holding_item: bool) -> List[Cell]:
        # Prefer the CURRENT stage's unmet leaves (a staged quest); the engine
        # resolves each leaf to a target cell. For collect_all we expand to every
        # uncollected pickup so the planner can route to whichever is reachable.
        stage_goals = state.get("stage_goals")
        if stage_goals:
            cells: List[Cell] = []
            for leaf in stage_goals:
                if not isinstance(leaf, dict) or leaf.get("done"):
                    continue
                if leaf.get("type") == "collect_all":
                    for pk in state.get("pickups", []) or []:
                        if isinstance(pk, dict) and not pk.get("collected", False):
                            c = self._as_cell(pk.get("pos"))
                            if c is not None:
                                cells.append(c)
                else:
                    c = self._as_cell(leaf.get("target"))
                    if c is not None:
                        cells.append(c)
            if cells:
                return cells

        # Legacy / degenerate fallback (single objective, no stage_goals).
        objective = state.get("objective")
        if objective == "pick_and_place" and not holding_item:
            item = state.get("item") or {}
            p = self._as_cell(item.get("pos")) if isinstance(item, dict) else None
            return [p] if p is not None else []
        if objective == "collect_all":
            cells = []
            for pk in state.get("pickups", []) or []:
                if isinstance(pk, dict) and not pk.get("collected", False):
                    c = self._as_cell(pk.get("pos"))
                    if c is not None:
                        cells.append(c)
            return cells
        if objective == "pick_and_place" and holding_item:
            t = self._as_cell(state.get("target"))
            return [t] if t is not None else []
        g = self._as_cell(state.get("goal"))
        return [g] if g is not None else []

    def _useful_key_cells(self, state: dict, key_colors: Set[int]) -> List[Cell]:
        # Colours of doors that are currently closed and openable by a key.
        needed: Set[int] = set()
        for d in state.get("doors", []) or []:
            if not isinstance(d, dict):
                continue
            if d.get("open", False):
                continue
            if d.get("button", False):
                continue  # button-doors are not opened by keys
            needed.add(int(d.get("color", -1)))
        if not needed:
            return []
        cells: List[Cell] = []
        for k in state.get("keys", []) or []:
            if not isinstance(k, dict):
                continue
            if k.get("collected", False):
                continue
            color = int(k.get("color", -1))
            if color in key_colors:
                continue  # already have this colour
            if color not in needed:
                continue
            c = self._as_cell(k.get("pos"))
            if c is not None:
                cells.append(c)
        return cells

    # ------------------------------------------------------------------ #
    # passability
    # ------------------------------------------------------------------ #
    def _blocked_cells(self, state: dict, key_colors: Set[int]) -> Set[Cell]:
        blocked: Set[Cell] = set()
        for w in state.get("walls", []) or []:
            c = self._as_cell(w)
            if c is not None:
                blocked.add(c)
        for h in state.get("hazards", []) or []:
            c = self._as_cell(h)
            if c is not None:
                blocked.add(c)
        for b in state.get("boxes", []) or []:
            c = self._as_cell(b)
            if c is not None:
                blocked.add(c)  # greedy can't plan pushes -> treat as obstacle
        for e in state.get("enemies", []) or []:
            c = self._as_cell(e)
            if c is not None:
                blocked.add(c)
        for d in state.get("doors", []) or []:
            if not isinstance(d, dict):
                continue
            c = self._as_cell(d.get("pos"))
            if c is None:
                continue
            if d.get("open", False):
                continue  # open door is passable
            if d.get("button", False):
                blocked.add(c)  # closed button-door: impassable unless open
            elif int(d.get("color", -1)) in key_colors:
                continue  # have the matching key -> passable
            else:
                blocked.add(c)
        return blocked

    # ------------------------------------------------------------------ #
    # BFS
    # ------------------------------------------------------------------ #
    def _bfs(self, start: Cell, blocked: Set[Cell], W: int, H: int):
        prev: Dict[Cell, Optional[Cell]] = {start: None}
        dist: Dict[Cell, int] = {start: 0}
        q: deque = deque([start])
        while q:
            c = q.popleft()
            cx, cy = c
            for _action, (dx, dy) in _MOVES:
                n = (cx + dx, cy + dy)
                if not (0 <= n[0] < W and 0 <= n[1] < H):
                    continue
                if n in prev:
                    continue
                if n in blocked:
                    continue
                prev[n] = c
                dist[n] = dist[c] + 1
                q.append(n)
        return prev, dist

    def _nearest(self, cells: List[Cell], dist: Dict[Cell, int]) -> Optional[Cell]:
        best: Optional[Cell] = None
        best_d = None
        for c in cells:
            d = dist.get(c)
            if d is None:
                continue
            if best_d is None or d < best_d or (d == best_d and c < best):  # type: ignore[operator]
                best_d = d
                best = c
        return best

    def _first_step(self, prev: Dict[Cell, Optional[Cell]], start: Cell,
                    goal: Cell) -> Action:
        if goal == start:
            return Action.WAIT
        # Walk the parent chain back to the start; the last hop before start is
        # the first move to make.
        cur = goal
        parent = prev.get(cur)
        while parent is not None and parent != start:
            cur = parent
            parent = prev.get(cur)
        if parent != start:
            return Action.WAIT
        dx = cur[0] - start[0]
        dy = cur[1] - start[1]
        return _DELTA_TO_ACTION.get((dx, dy), Action.WAIT)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _as_cell(v) -> Optional[Cell]:
        if v is None:
            return None
        try:
            return (int(v[0]), int(v[1]))
        except Exception:
            return None


# --------------------------------------------------------------------------- #
# LLM policy
# --------------------------------------------------------------------------- #
_LEGEND = (
    "@=you  #=wall  ^=hazard(deadly)  G=goal  k=key  D=closed door  /=open door  "
    "b=button  *=pickup  $=box  i=item  x=target/drop  O=teleporter  E=enemy(deadly)"
)

_SYSTEM = (
    "You control an agent on a 2D grid, playing ONE move at a time.\n"
    "ASCII legend: " + _LEGEND + "\n"
    "Coordinates are (x=column, y=row); y grows DOWNWARD.\n"
    "Moves: 'up' = y-1, 'down' = y+1, 'left' = x-1, 'right' = x+1, 'wait' = stay.\n"
    "Stepping onto ^ or E kills you. Closed doors (D) block you unless you hold a "
    "matching key (walk over k to collect) or the door is button-controlled (step "
    "on b). Walking onto *, i, x, k, O auto-resolves that interaction.\n"
    "Objectives: reach_goal = reach G; collect_all = step on every *; "
    "pick_and_place = walk onto i to pick it up, then onto x to drop it.\n"
    "Choose exactly ONE next move that makes progress toward the objective while "
    "avoiding death. Answer with one of the offered actions."
)


class LLMPolicy:
    """Asks the LLM for one move; falls back to greedy on any failure."""

    def __init__(self, client):
        self.client = client
        self._greedy = GreedyPolicy()

    def act(self, state: dict) -> Action:
        legal = state.get("legal_actions") or [a.value for a in _DELTA_TO_ACTION.values()]
        try:
            user = self._user_prompt(state, legal)
            choice = self.client.choose(system=_SYSTEM, user=user, options=list(legal))
            return Action(str(choice))
        except Exception:
            return self._greedy.act(state)

    # ------------------------------------------------------------------ #
    def _user_prompt(self, state: dict, legal: List[str]) -> str:
        inv = state.get("inventory") or {}
        objective = state.get("objective", "?")
        count = state.get("objective_count")
        lines = []
        lines.append("Current map:")
        lines.append(str(state.get("ascii", "")))
        lines.append("")
        obj_line = f"Objective: {objective}"
        if count is not None:
            obj_line += f" (need {count})"
        lines.append(obj_line)
        lines.append(
            "Inventory: keys={} holding_item={}".format(
                sorted(inv.get("key_colors", []) or []),
                bool(inv.get("holding_item", False)),
            )
        )
        agent = state.get("agent")
        if agent is not None:
            lines.append(f"You (@) are at {list(agent)}.")
        lines.append("Legal actions: " + ", ".join(legal))
        lines.append("Reply with exactly one legal action.")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Vision policy — plays from the RENDERED FRAME (pixels), never the symbolic map.
# This is the faithful analog of a vision-based control policy: observation =
# pixels, output = a discrete action, and the CODE environment scores it. The gap
# between "oracle proves solvable" and "vision agent actually solves" is the
# code-truth <-> pixel training signal.
# --------------------------------------------------------------------------- #
_VISION_SYSTEM = (
    "You control an agent in a 2D grid game, one move at a time, from the RENDERED IMAGE only.\n"
    "In the image: the agent is the BLUE circle. Dark blocks are walls. RED tiles are deadly "
    "hazards (lava). GREEN is the goal. Small coloured squares are keys; matching coloured bars "
    "are closed doors. Small yellow dots are pickups. A carriable item and its drop target are "
    "marked. Dark shapes that are not walls are enemies (deadly).\n"
    "Moves shift the agent ONE cell: 'up' toward the top of the image, 'down' toward the bottom, "
    "'left', 'right'; 'wait' stays put.\n"
    "Look at where the blue agent is and choose exactly ONE move that makes progress toward the "
    "objective while avoiding red hazards and enemies. Answer with one offered action."
)


class VisionPolicy:
    """Plays off the rendered frame (pixels), not ``engine.state()``. Falls back to greedy on
    any failure (or when no frame is supplied).

    Stateful across a single episode: it tracks whether each move actually changed the agent's
    position (proprioception a real policy has) and tells the model when a move was blocked by a
    wall — otherwise a stateless single-frame policy bangs into thin walls forever.
    """

    def __init__(self, client):
        self.client = client
        self._greedy = GreedyPolicy()
        self._prev_pos = None
        self._log: List = []  # (action_str, moved: Optional[bool])

    def act(self, state: dict, frame=None) -> Action:
        legal = state.get("legal_actions") or [a.value for a in _DELTA_TO_ACTION.values()]
        cur = self._as_cell(state.get("agent"))
        # resolve whether the PREVIOUS move actually moved us
        if self._log and self._log[-1][1] is None and cur is not None and self._prev_pos is not None:
            self._log[-1] = (self._log[-1][0], cur != self._prev_pos)

        if frame is None:
            self._prev_pos = cur
            return self._greedy.act(state)
        try:
            choice = self.client.choose_vision(
                system=_VISION_SYSTEM, user=self._user_prompt(state, legal),
                frame=frame, options=list(legal),
            )
            self._log.append((str(choice), None))
            self._prev_pos = cur
            return Action(str(choice))
        except Exception:
            self._prev_pos = cur
            return self._greedy.act(state)

    @staticmethod
    def _as_cell(v):
        try:
            return (int(v[0]), int(v[1]))
        except Exception:
            return None

    def _user_prompt(self, state: dict, legal: List[str]) -> str:
        inv = state.get("inventory") or {}
        objective = state.get("objective", "?")
        count = state.get("objective_count")
        lines = [f"Objective: {objective}" + (f" (collect {count})" if count is not None else "")]
        lines.append("You currently hold: keys={} carrying_item={}".format(
            sorted(inv.get("key_colors", []) or []), bool(inv.get("holding_item", False))))
        recent = self._log[-4:]
        if recent:
            parts = []
            for a, moved in recent:
                tag = "" if moved is None else ("→moved" if moved else "→BLOCKED(wall)")
                parts.append(f"{a}{tag}")
            lines.append("Your recent moves: " + ", ".join(parts)
                         + ". A BLOCKED move means a wall is that way — pick a different direction.")
        lines.append("Legal actions: " + ", ".join(legal))
        lines.append("Study the image and reply with exactly one legal action.")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Platformer policy — plays a CONTINUOUS platformer level off its structured
# observation (x/y, velocity, grounded, platforms, lava, springs, enemies, keys,
# doors, goal, coins). A deterministic reactive controller: head toward the active
# sub-goal, and jump when a gap / hazard / enemy / wall is ahead or the sub-goal is
# above. It is intentionally imperfect — the point is an HONEST agent-vs-oracle gap
# (the oracle proves a level solvable; a reactive agent may still fail it). Grid
# GreedyPolicy returns WAIT on this observation, so the platformer had no real
# player before this.
# --------------------------------------------------------------------------- #
class PlatformerPolicy:
    """Deterministic reactive platformer controller. ``act`` never raises."""

    def act(self, state: dict) -> Action:
        try:
            return self._act(state)
        except Exception:
            return Action.WAIT

    # ------------------------------------------------------------------ #
    def _act(self, state: dict) -> Action:
        agent = state.get("agent")
        if not agent:
            return Action.WAIT
        ax, ay = float(agent[0]), float(agent[1])
        grounded = bool(state.get("grounded", False))
        tx, ty = self._subgoal(state, ax, ay)
        dx = tx - ax
        d = 1.0 if dx >= 0 else -1.0

        # jump when the sub-goal is notably above, or something ahead needs clearing
        want_up = grounded and ((ty < ay - 24.0) or self._ahead_needs_jump(state, ax, ay, d))
        if want_up:
            return Action.UP
        if dx > 6.0:
            return Action.RIGHT
        if dx < -6.0:
            return Action.LEFT
        return Action.WAIT

    # ------------------------------------------------------------------ #
    def _subgoal(self, state: dict, ax: float, ay: float):
        # keys first (a locked gate likely blocks the goal), then coins, then goal
        keys = state.get("keys") or []
        if keys:
            k = min(keys, key=lambda k: abs(float(k[0]) - ax))
            return float(k[0]), float(k[1])
        coins = state.get("coins") or []
        if coins:
            c = min(coins, key=lambda c: (float(c[0]) - ax) ** 2 + (float(c[1]) - ay) ** 2)
            return float(c[0]), float(c[1])
        g = state.get("goal")
        if g:
            return float(g[0]) + float(g[2]) / 2.0, float(g[1]) + float(g[3]) / 2.0
        return ax, ay

    def _ahead_needs_jump(self, state: dict, ax: float, ay: float, d: float) -> bool:
        probe_x = ax + d * 26.0
        foot_y = ay + 18.0
        # lava directly ahead
        for lx, ly, lw, lh in (state.get("lava") or []):
            if lx - 6.0 <= probe_x <= lx + lw + 6.0 and ly <= foot_y + 24.0:
                return True
        # an enemy ahead near body level (jump to clear or stomp it)
        for ex, ey, ew, eh in (state.get("enemies") or []):
            if abs((ex + ew / 2.0) - probe_x) < 28.0 and abs((ey + eh / 2.0) - ay) < 30.0:
                return True
        # a gap ahead: no platform under the probe point
        below_y = ay + 30.0
        on_ground = any(px <= probe_x <= px + pw and py - 6.0 <= below_y <= py + ph + 10.0
                        for px, py, pw, ph in (state.get("platforms") or []))
        return not on_ground


# --------------------------------------------------------------------------- #
# Heading (aim-launch) reactive controller. Plays off the observation, never the
# witness. DELIBERATELY imperfect — it aims along the straight line to the target
# with a fixed upward loft bias but NO gravity/wind model, so it hits easy shots
# and misses arcs the oracle nails. That gap (oracle proves 100% solvable; this
# agent solves fewer) is the honest training signal.
# --------------------------------------------------------------------------- #
class HeadingPolicy:
    """Deterministic reactive aim-launch controller. ``act`` never raises."""

    def act(self, state: dict) -> Action:
        try:
            return self._act(state)
        except Exception:
            return Action.WAIT

    # fixed 50-degree lofted launch; hardcoded trig avoids a math import
    _TAN, _COS, _SIN = 1.19175, 0.64279, 0.76604

    def _act(self, state: dict) -> Action:
        if state.get("fired"):
            return Action.WAIT               # single-shot: nothing to do post-launch
        aim = state.get("aim") or [6, -6]
        ax_u, ay_u = int(aim[0]), int(aim[1])
        des_ax, des_ay = self._desired_aim(state)
        if ax_u < des_ax:
            return Action.AIM_RIGHT
        if ax_u > des_ax:
            return Action.AIM_LEFT
        if ay_u < des_ay:
            return Action.AIM_DOWN
        if ay_u > des_ay:
            return Action.AIM_UP
        return Action.FIRE                    # aligned to the computed aim

    def _desired_aim(self, state: dict):
        """A 50-degree ballistic solve to the target's ACTUAL position — but it
        IGNORES wind and obstacles (and can only aim at integer resolution). So it
        lands clean shots yet misses the windy / blocked / lobbed-over-cover cases
        the oracle proves hittable: the honest oracle(100%)->agent gap."""
        aim_max = int(state.get("aim_max_u", 12))
        aim_unit = float(state.get("aim_unit", 60.0)) or 60.0
        g = float(state.get("gravity", 900.0)) or 900.0
        lx, ly = state["launcher"]
        tx = float(state["target"][0]) + float(state["target"][2]) / 2.0
        ty = float(state["target"][1]) + float(state["target"][3]) / 2.0
        dx = max(1.0, tx - lx)
        dy = ty - ly                          # negative when the target is above
        # v^2 = 0.5 g dx^2 / (cos^2θ (dy + dx tanθ)); needs the denom > 0
        denom = self._COS * self._COS * (dy + dx * self._TAN)
        if denom > 1e-6:
            v = (0.5 * g * dx * dx / denom) ** 0.5
            des_ax = int(round(v * self._COS / aim_unit))
            des_ay = int(round(-v * self._SIN / aim_unit))
        else:                                  # degenerate geometry -> flat 45deg fallback
            per = int(round((dx * g) ** 0.5 / (2.0 ** 0.5) / aim_unit))
            des_ax, des_ay = per, -per
        des_ax = min(max(des_ax, 1), aim_max)
        des_ay = min(max(des_ay, -aim_max), 2)
        return des_ax, des_ay


class ArenaPolicy:
    """Twin-stick reactive controller (Family 3). DELIBERATELY greedy: it turns to
    face the target and thrusts straight at it, firing when close — but it does NOT
    navigate around cover (so it fires into walls and misses) and does NOT evade the
    chaser (so it gets caught). The oracle proves the level beatable; this agent
    usually doesn't. ``act`` never raises."""

    def act(self, state: dict) -> Action:
        try:
            return self._act(state)
        except Exception:
            return Action.WAIT

    def _act(self, state: dict) -> Action:
        import math
        if state.get("target_destroyed"):
            return Action.WAIT
        ax, ay = state["agent"]
        tr = state["target"]
        tx, ty = float(tr[0]) + float(tr[2]) / 2.0, float(tr[1]) + float(tr[3]) / 2.0
        desired = math.degrees(math.atan2(-(ty - ay), tx - ax))
        err = (desired - float(state.get("heading_deg", 0.0)) + 180.0) % 360.0 - 180.0
        if abs(err) > 10.0:
            # heading_deg increases when heading turns 'up' => TURN_LEFT raises it
            return Action.TURN_LEFT if err > 0 else Action.TURN_RIGHT
        dist = math.hypot(tx - ax, ty - ay)
        if dist < 260.0 and state.get("bullet") is None:
            return Action.FIRE          # fires even if a wall blocks LOS (the blind spot)
        return Action.THRUST

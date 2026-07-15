"""Policies that play a certified world — the "bring your own policy" contract.

The contract is one method::

    act(observation) -> Action              # symbolic: engine.state()
    act(observation, frame) -> Action       # pixels:   engine.render() -> (H,W,3) uint8

Two policies implement it, and the ONLY difference between them is what they look at:

* ``LLMPolicy``   — reads the ASCII map out of ``state()``.
* ``VisionPolicy`` — reads the RENDERED FRAME, never ``state()``'s map.

That is deliberate. GI's policy observes rendered frames and emits controller actions, so
the interesting question is not "can a model solve a grid" but "can it solve one it has to
LOOK at". Running the same model over both channels makes the gap between them a measure of
**perception**, not of implementation — which a hand-written planner as the baseline could
never isolate.

Two measurement-integrity rules this file exists to enforce:

**Fallbacks do not solve.** On any failure a policy returns WAIT (a legal no-op) and
increments ``fallbacks``. The archived version fell back to a hand-coded BFS planner, which
means a rescued episode partly measured *that planner* rather than the model. A policy's
score has to be the policy's.

**Vision is not fed the aim vector.** Both policies get proprioception a real agent has
(what it holds, what its current sub-goals are, whether its last move was blocked). But the
aim vector is *drawn* — a barrel plus a traced ray — so telling the vision policy its aim
numerically would hand it the exact thing the mouse-delta channel is meant to measure. The
symbolic policy does get it: that is the control.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple, Union

from ..engine.types import Action

Cell = Tuple[int, int]

# `engine.ascii()`'s vocabulary — NOT `parse_freeform`'s (they disagree: ^ vs L, $ vs x,
# and ascii() renders a carry-target as 'x'). Kept next to the prompt that describes it so
# a new glyph in ascii() is an obvious edit here too: the archived legend silently omitted
# ~ % S s T = for a day after ice/mud and aim-shoot landed, and the agent kept "playing"
# while being told nothing about half the board.
_ASCII_LEGEND = """\
@ you        # wall        . floor        G goal (the exit)
^ lava — deadly, never step on it
~ ice — you SLIDE in your travel direction until something stops you
% mud — costs 2 ticks to enter instead of 1
k key        D closed door        / open door        b button
* pickup     $ box (push it)      i item (carry it)  x drop-target   = plate
O teleporter (step on it to emerge at its twin)
E enemy — deadly to touch
S switch — SHOOT it to open its door    s switch already shot
T turret — the firing station; a shot only connects while you STAND ON it"""

# Honest about what the map cannot tell you. All key colours collapse to 'k', all closed
# doors to 'D', both ends of a portal to 'O', and patrol and chase enemies alike to 'E'.
_ASCII_AMBIGUITY = """\
The map is lossy: every key looks like k whatever its colour, every closed door like D, both
ends of a portal like O, and every enemy like E. If several keys or doors are in play you
cannot tell from the map which key opens which door."""

_AIM_RULES = """\
Aiming and firing (only offered on levels that have a switch):
  aim_left / aim_right / aim_up / aim_down — nudge your aim vector one step. Aiming is FREE:
    it costs no time and nothing moves while you do it, so dial as much as you like.
  fire — shoot a ray along your aim. WALLS stop the ray; LAVA DOES NOT, so you can hit a
    switch across a lava lane you could never walk across.
  A shot only connects while you are STANDING ON the turret T. Firing anywhere else is
    wasted. So: walk to T first, then dial your aim onto the switch S, then fire."""

_SYSTEM = (
    "You are playing a 2D grid puzzle one move at a time, reading the ASCII map.\n\n"
    "Legend:\n" + _ASCII_LEGEND + "\n\n" + _ASCII_AMBIGUITY + "\n\n"
    "Moves shift you ONE cell: 'up' is toward the top of the map, 'down' toward the bottom, "
    "'left', 'right'. 'wait' stays put — and note a move INTO a wall also just burns a tick, "
    "which is how you let a patrolling enemy pass.\n\n"
    + _AIM_RULES + "\n\n"
    "Choose exactly ONE legal action that makes progress on your current goal while avoiding "
    "lava and enemies. Answer with one of the offered actions."
)

# The rendered frame, described. Every claim here is checked against render.py — the archived
# version told the model "dark shapes that are not walls are enemies", which collided with
# mud (122,96,66) once floors landed: mud is close to box (176,118,60) and door (150,96,52),
# so the agent was being told to read crates as monsters.
_VISION_SYSTEM = (
    "You are playing a 2D grid puzzle one move at a time, from the RENDERED IMAGE only.\n\n"
    "What you are looking at:\n"
    "  - YOU are the blue round character.\n"
    "  - Dark slate blocks are walls.\n"
    "  - Bright RED/ORANGE molten tiles are lava — deadly, never step on them.\n"
    "  - Pale ICY BLUE tiles are ice: you slide across them until something stops you.\n"
    "  - Flat BROWN tiles are mud: slow to cross. (Mud is a plain flat tile — do not confuse "
    "it with the wooden crate, which is a raised box shape.)\n"
    "  - The GREEN FLAG is the exit.\n"
    "  - Small coloured keys open the matching coloured doors (thick coloured bars).\n"
    "  - Small gold coins are pickups. A parcel is a carriable item; its drop target is marked.\n"
    "  - Monster shapes are enemies — deadly to touch.\n"
    "  - Glowing ring pairs are teleporters.\n"
    "  - A RED CIRCLE with a dot is a live switch; once shot it dims and is crossed out.\n"
    "  - The dark barrel on you, and the thin orange line running from it, show WHERE YOU ARE "
    "AIMING. The line stops where your shot would land.\n\n"
    "Moves shift you ONE cell: 'up' is toward the top of the image, 'down' toward the bottom, "
    "'left', 'right'. 'wait' stays put — and a move INTO a wall also just burns a tick, which "
    "is how you let a patrolling enemy pass.\n\n"
    + _AIM_RULES + "\n\n"
    "Look carefully at WHICH CELL you are standing in, then choose exactly ONE legal action "
    "that makes progress on your current goal while avoiding lava and enemies. Answer with one "
    "of the offered actions."
)


# --------------------------------------------------------------------------- #
# mouse -> aim. Ports of `aimFromDelta` / `aimVerbsTo` (web/certgym.js:131-155), the same
# pair the browser uses to turn a human's click into aim verbs. Pure: no engine, no state,
# no ground truth — which is exactly why they are safe to hand a policy. (Contrast
# `GridEngine._best_hitting_aim`, which raycasts against the real walls and returns a
# guaranteed hit: that is the ORACLE's geometry, and a policy calling it would be an aimbot.)
# `tests/test_agent.py` pins these against the engine's own `_dial_seq` so the copies cannot
# drift.
# --------------------------------------------------------------------------- #
def aim_from_delta(agent: Cell, cell: Cell, aim_max: int) -> Optional[Cell]:
    """The cell you want to point at -> the integer aim the engine can hold.

    Measured from the agent's CENTRE, then scaled so max(|ax|,|ay|) == aim_max. That puts
    every aim on the square ring of radius aim_max — the finest angular resolution the ±1
    dial can express — and makes (0,0) unreachable (`_raycast` rejects it). Magnitude is
    free: the engine gcd-reduces the aim, so (5,3) and (5,3)-scaled fire the same ray.
    None in the dead-zone (pointing at yourself), so the caller keeps its current aim.
    """
    k = max(1, int(aim_max))
    vx = cell[0] - (agent[0] + 0.5)
    vy = cell[1] - (agent[1] + 0.5)
    m = max(abs(vx), abs(vy))
    if not m > 1e-9:
        return None

    def cl(v: float) -> int:
        # round-half-away-from-zero, matching JS Math.round(x) for the negatives too:
        # JS rounds -0.5 to -0 (toward +inf), Python's round() goes to even. Neither
        # matters on the ring (|v| >= 1 for the dominant axis), but be explicit.
        r = math.floor(v + 0.5)
        return max(-k, min(k, int(r)))

    ax, ay = cl(vx * k / m), cl(vy * k / m)
    return None if (ax == 0 and ay == 0) else (ax, ay)


def dial_verbs(cur: Cell, target: Cell, aim_max: int) -> List[Action]:
    """Current aim -> target aim, as FREE aim verbs. Computed arithmetically from
    target-cur — never by stepping until the engine agrees, which would spin forever on a
    target outside the clamp. Bounded by construction at <= 4*aim_max."""
    k = max(1, int(aim_max))
    dx = max(-k, min(k, int(target[0]))) - cur[0]
    dy = max(-k, min(k, int(target[1]))) - cur[1]
    return ([Action.AIM_RIGHT if dx > 0 else Action.AIM_LEFT] * abs(dx)
            + [Action.AIM_DOWN if dy > 0 else Action.AIM_UP] * abs(dy))


def _legal(state: dict) -> List[str]:
    """The engine advertises its own action space; never guess it. It is state-dependent —
    a ranged level offers the aim/fire verbs and a plain one does not."""
    return list(state.get("legal_actions") or [a.value for a in
                                               (Action.UP, Action.DOWN, Action.LEFT,
                                                Action.RIGHT, Action.WAIT)])


def _goal_lines(state: dict) -> List[str]:
    """Proprioception a real agent has: what it is carrying and what it is trying to do.

    `stage_goals` is surfaced to the VISION policy too, because stages are NOT drawn — there
    is no stage counter in the frame. Withholding it would handicap the vision policy on
    something that is not perception, which would corrupt exactly the comparison we are here
    to make.
    """
    lines: List[str] = []
    inv = state.get("inventory") or {}
    objective = state.get("objective", "?")
    count = state.get("objective_count")
    lines.append(f"Objective: {objective}" + (f" (need {count})" if count is not None else ""))

    n_stages = state.get("n_stages") or 1
    if n_stages > 1:
        lines.append(f"This is an ORDERED quest: stage {int(state.get('stage', 0)) + 1} "
                     f"of {n_stages}. Earlier stages are already done.")
    todo = [g.get("type") for g in (state.get("stage_goals") or []) if not g.get("done")]
    if todo:
        lines.append("Right now you must: " + ", ".join(str(t) for t in todo))

    lines.append("You are holding: keys={} item={}".format(
        sorted(inv.get("key_colors", []) or []), bool(inv.get("holding_item", False))))
    return lines


class _Policy:
    """Shared plumbing: a WAIT fallback that is counted, never a hidden solver."""

    def __init__(self, client):
        self.client = client
        self.fallbacks = 0
        self.calls = 0

    def _fallback(self) -> Action:
        # WAIT, not a planner. A fallback that solves would make this policy's score
        # partly someone else's. Counted so the report can say how often it happened.
        self.fallbacks += 1
        return Action.WAIT


class LLMPolicy(_Policy):
    """Plays off the ASCII map in ``state()`` — the SYMBOLIC control for the vision policy."""

    def act(self, state: dict) -> Action:
        legal = _legal(state)
        try:
            self.calls += 1
            choice = self.client.choose(system=_SYSTEM, user=self._user_prompt(state, legal),
                                        options=legal)
            return Action(str(choice))
        except Exception:  # noqa: BLE001 — a provider hiccup must not end the episode
            return self._fallback()

    def _user_prompt(self, state: dict, legal: List[str]) -> str:
        lines = ["Current map:", str(state.get("ascii", "")), ""]
        lines += _goal_lines(state)
        agent = state.get("agent")
        if agent is not None:
            lines.append(f"You (@) are at column {agent[0]}, row {agent[1]}.")
        # The symbolic channel gets the aim vector as a number. The vision channel does not
        # — reading it off the drawn ray is precisely what is under test.
        if state.get("aim_max"):
            aim = state.get("aim") or (0, 0)
            lines.append(f"Your aim vector is (dx={aim[0]}, dy={aim[1]}); each nudge changes it "
                         f"by 1, and it is capped at +/-{state['aim_max']}.")
        lines.append("Legal actions: " + ", ".join(legal))
        lines.append("Reply with exactly one legal action.")
        return "\n".join(lines)


class VisionPolicy(_Policy):
    """Plays off the RENDERED FRAME (pixels), never ``state()``'s map.

    Stateful within an episode: it remembers whether each move actually moved it and tells the
    model when a move was BLOCKED by a wall. That is proprioception any real agent has, and
    without it a stateless single-frame policy bangs into thin walls forever — the archived
    experiment found this was the difference between a fair baseline and a 0/8 strawman.
    """

    def __init__(self, client):
        super().__init__(client)
        self._prev_pos: Optional[Cell] = None
        self._log: List[Tuple[str, Optional[bool]]] = []

    def act(self, state: dict, frame=None) -> Union[Action, List[Action]]:
        legal = _legal(state)
        cur = self._as_cell(state.get("agent"))
        # Resolve whether the PREVIOUS move actually moved us.
        if self._log and self._log[-1][1] is None and cur is not None and self._prev_pos is not None:
            self._log[-1] = (self._log[-1][0], cur != self._prev_pos)
        self._prev_pos = cur

        if frame is None:
            return self._fallback()

        # Standing on the turret with a shot available? Then the question is not "which way
        # do I nudge" — it is "what am I pointing at". Ask for a cell and dial to it, the way
        # the page turns a human's click into verbs.
        if self._can_shoot(state):
            shot = self._shoot(state, frame)
            if shot is not None:
                return shot

        try:
            self.calls += 1
            choice = self.client.choose_vision(
                system=_VISION_SYSTEM, user=self._user_prompt(state, legal),
                frame=frame, options=legal)
            self._log.append((str(choice), None))
            return Action(str(choice))
        except Exception:  # noqa: BLE001
            return self._fallback()

    @staticmethod
    def _can_shoot(state: dict) -> bool:
        """A shot only connects while standing ON the turret (`engine._fire`), which is the
        same gate the oracle's shot macros use. Off it, firing is an inert no-op, so there is
        nothing to ask about."""
        turret = state.get("turret")
        return bool(state.get("aim_max")) and turret is not None and \
            tuple(state.get("agent") or ()) == tuple(turret)

    def _shoot(self, state: dict, frame) -> Optional[List[Action]]:
        """Ask where to shoot, then hand back [aim…, FIRE] — the exact verbs the engine has
        always accepted. Returns None to fall through to a normal move (the model may
        reasonably not want to shoot yet)."""
        w, h = state.get("grid_size") or (0, 0)
        agent, aim, k = tuple(state["agent"]), tuple(state.get("aim") or (1, 0)), state["aim_max"]
        try:
            self.calls += 1
            cell = self.client.choose_vision_cell(
                system=_VISION_SYSTEM,
                user=("You are STANDING ON the turret, so a shot will connect now.\n"
                      "Name the cell you want to shoot: the live switch — the RED CIRCLE with "
                      "a dot in it, the one that has not been crossed out.\n"
                      "Walls stop the ray; lava does NOT, so a switch across lava is a fine "
                      "target. Columns are counted from 0 at the LEFT, rows from 0 at the TOP."),
                frame=frame, width=int(w), height=int(h))
        except Exception:  # noqa: BLE001
            self.fallbacks += 1
            return None
        target = aim_from_delta(agent, cell, int(k))
        if target is None:                      # pointed at itself — no aim to be had
            return None
        self._log.append((f"shoot at {cell}", None))
        return dial_verbs(aim, target, int(k)) + [Action.FIRE]

    @staticmethod
    def _as_cell(v) -> Optional[Cell]:
        try:
            return (int(v[0]), int(v[1]))
        except Exception:  # noqa: BLE001
            return None

    def _user_prompt(self, state: dict, legal: List[str]) -> str:
        lines = _goal_lines(state)
        recent = self._log[-4:]
        if recent:
            parts = []
            for a, moved in recent:
                tag = "" if moved is None else ("->moved" if moved else "->BLOCKED(wall)")
                parts.append(f"{a}{tag}")
            lines.append("Your recent moves: " + ", ".join(parts)
                         + ". BLOCKED means a wall is that way — try a different direction.")
        lines.append("Legal actions: " + ", ".join(legal))
        lines.append("Study the image and reply with exactly one legal action.")
        return "\n".join(lines)

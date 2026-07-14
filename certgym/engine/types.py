"""Shared engine types: the action space, per-step results, and event tags.

The action space is deliberately tiny — 4 moves + wait — because every
interaction (collect, open, push, carry, place, die) auto-resolves on entering a
tile. A small, fixed action set keeps the oracle's branching factor low and gives
the LLM agent an unambiguous controller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Tuple


class Action(str, Enum):
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"
    WAIT = "wait"
    # --- heading substrate (aim/steer/throw) -----------------------------
    # Additive verbs for the `heading` substrate's controller. Grid/platformer
    # never return these from action_space(), so they are inert there; `.delta`
    # returns (0, 0) for all of them so a stray lookup can't KeyError.
    AIM_LEFT = "aim_left"      # nudge aim vector -x (mouse deltaX-)
    AIM_RIGHT = "aim_right"    # nudge aim vector +x (mouse deltaX+)
    AIM_UP = "aim_up"          # nudge aim vector up  (mouse deltaY-)
    AIM_DOWN = "aim_down"      # nudge aim vector down (mouse deltaY+)
    FIRE = "fire"              # release the projectile along the current aim
    # twin-stick (top-down arena): a MOBILE heading agent steers + moves + fires
    TURN_LEFT = "turn_left"    # rotate heading CCW (mouse deltaX-)
    TURN_RIGHT = "turn_right"  # rotate heading CW  (mouse deltaX+)
    THRUST = "thrust"          # move forward along the current heading

    @property
    def delta(self) -> Tuple[int, int]:
        # y grows downward (row index), matching raster rendering. Non-movement
        # verbs (heading aim/turn/thrust/fire) resolve to (0, 0) — they never move a
        # grid cell.
        return {
            Action.UP: (0, -1),
            Action.DOWN: (0, 1),
            Action.LEFT: (-1, 0),
            Action.RIGHT: (1, 0),
            Action.WAIT: (0, 0),
        }.get(self, (0, 0))


GRID_ACTIONS = (Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT, Action.WAIT)
# The heading substrate's aim-launch controller (Family 1/2): 2D aim + fire + idle.
HEADING_ACTIONS = (Action.AIM_LEFT, Action.AIM_RIGHT, Action.AIM_UP,
                   Action.AIM_DOWN, Action.FIRE, Action.WAIT)
# The twin-stick controller (Family 3): turn + thrust + fire + idle.
ARENA_ACTIONS = (Action.TURN_LEFT, Action.TURN_RIGHT, Action.THRUST,
                 Action.FIRE, Action.WAIT)


class Event(str, Enum):
    """What happened on a step — the machine-readable event log that becomes part
    of the (frame, state, event, reward, action) RM-bridge tuple."""
    MOVE = "move"
    BLOCKED = "blocked"
    COLLECT_KEY = "collect_key"
    OPEN_DOOR = "open_door"
    PRESS_BUTTON = "press_button"
    COLLECT_PICKUP = "collect_pickup"
    PUSH_BOX = "push_box"
    TELEPORT = "teleport"
    PICK_ITEM = "pick_item"
    PLACE_ITEM = "place_item"
    SLIDE = "slide"                 # ice: the agent slid across ice terrain
    SHOOT = "shoot"                 # aim-shoot: a fired ray neutralised a switch/guard
    DIE_HAZARD = "die_hazard"
    DIE_ENEMY = "die_enemy"
    WIN = "win"
    TIMEOUT = "timeout"
    WAIT = "wait"


# A StateKey is any hashable, fully-restorable snapshot of engine state.
StateKey = Tuple[Any, ...]
Observation = Dict[str, Any]


@dataclass
class StepResult:
    obs: Observation
    reward: float               # canonical SPARSE reward (the training truth)
    terminated: bool            # reached a terminal state (win or death)
    truncated: bool             # hit the horizon
    event: Event
    info: Dict[str, Any] = field(default_factory=dict)  # includes 'success', 'dense'

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated

    @property
    def success(self) -> bool:
        return bool(self.info.get("success", False))

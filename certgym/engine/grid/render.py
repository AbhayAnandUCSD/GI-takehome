"""Deterministic raster rendering of a grid engine's current state.

Pure PIL/numpy, no display/SDL — so it runs headless and identically everywhere.
Frames are always available because they are the reward-model-bridge artifact
(every logged step carries the pixels the reward was computed from).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

CELL = 28
COLORS = {
    "floor": (238, 238, 234),
    "grid": (214, 214, 208),
    "wall": (54, 60, 70),
    "hazard": (214, 69, 65),
    "goal": (74, 187, 106),
    "key": (240, 191, 74),
    "door": (150, 96, 52),
    "door_open": (206, 178, 150),
    "button": (150, 96, 190),
    "pickup": (66, 175, 205),
    "box": (206, 140, 70),
    "target": (120, 200, 130),
    "item": (206, 92, 180),
    "enemy": (150, 32, 40),
    "teleport": (86, 118, 220),
    "agent": (52, 96, 210),
}


def render_frame(engine) -> np.ndarray:
    lv = engine.level
    W, H = lv.width * CELL, lv.height * CELL
    img = Image.new("RGB", (W, H), COLORS["floor"])
    d = ImageDraw.Draw(img)

    def cell_box(p, pad=0):
        x, y = p
        return [x * CELL + pad, y * CELL + pad, (x + 1) * CELL - 1 - pad, (y + 1) * CELL - 1 - pad]

    # grid lines
    for x in range(lv.width + 1):
        d.line([x * CELL, 0, x * CELL, H], fill=COLORS["grid"])
    for y in range(lv.height + 1):
        d.line([0, y * CELL, W, y * CELL], fill=COLORS["grid"])

    for w in lv.walls:
        d.rectangle(cell_box(w), fill=COLORS["wall"])
    for h in lv.hazards:
        d.rectangle(cell_box(h, 2), fill=COLORS["hazard"])
        # spikes hint
        b = cell_box(h, 4)
        d.line([b[0], b[3], (b[0] + b[2]) / 2, b[1]], fill=(255, 255, 255))
        d.line([(b[0] + b[2]) / 2, b[1], b[2], b[3]], fill=(255, 255, 255))
    for tp in lv.teleporters:
        for p in (tp.a, tp.b):
            d.ellipse(cell_box(p, 4), outline=COLORS["teleport"], width=3)

    if lv.goal is not None:
        d.rectangle(cell_box(lv.goal, 3), fill=COLORS["goal"])
    if lv.target is not None:
        d.rectangle(cell_box(lv.target, 3), outline=COLORS["target"], width=3)

    for i, k in enumerate(lv.keys):
        if i not in engine.keys_collected:
            d.ellipse(cell_box(k.pos, 7), fill=_shade(COLORS["key"], k.color))
    for i, dr in enumerate(lv.doors):
        col = COLORS["door_open"] if i in engine.doors_open else COLORS["door"]
        d.rectangle(cell_box(dr.pos, 1), fill=col)
    for b in lv.buttons:
        d.ellipse(cell_box(b, 8), fill=COLORS["button"])
    for i, p in enumerate(lv.pickups):
        if i not in engine.pickups_collected:
            d.ellipse(cell_box(p, 8), fill=COLORS["pickup"])
    for bx in engine.boxes:
        d.rectangle(cell_box(bx, 4), fill=COLORS["box"])
    if engine.item_pos is not None and not engine.item_placed:
        d.rectangle(cell_box(engine.item_pos, 8), fill=COLORS["item"])
    for e in engine.enemy_positions():
        d.ellipse(cell_box(e, 4), fill=COLORS["enemy"])

    # agent as a filled circle
    d.ellipse(cell_box(engine.agent, 5), fill=COLORS["agent"])
    if engine.holding_item:
        d.rectangle(cell_box(engine.agent, 10), fill=COLORS["item"])

    return np.asarray(img, dtype=np.uint8)


def _shade(base, k: int):
    """Slightly vary a color by key/door color index so pairs are distinguishable."""
    r, g, b = base
    shift = (k * 47) % 120 - 60
    return (max(0, min(255, r + shift)), max(0, min(255, g - shift)), b)

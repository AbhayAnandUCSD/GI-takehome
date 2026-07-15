"""Deterministic raster rendering of a grid engine's current state.

Pure PIL/numpy, no display/SDL — so it runs headless and identically everywhere.
Frames are always available because they are the reward-model-bridge artifact
(every logged step carries the pixels the reward was computed from).

Entities render as **recognizable icons** (molten lava, a key, a goal flag, a coin, a
monster, a crate, a portal) rather than flat colours: a vision policy can then lean on a
pretrained model's visual priors — lava *looks* like lava — instead of learning arbitrary
colour→meaning mappings. This is the "object context" the reward-model bridge cares about.
All icon geometry is a fixed function of the cell (no RNG), so rendering stays deterministic.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

CELL = 32
COLORS = {
    "floor": (238, 238, 234),
    "grid": (214, 214, 208),
    "wall": (54, 60, 70),
    "goal": (74, 187, 106),
    "key": (240, 191, 74),
    "door": (150, 96, 52),
    "door_open": (206, 178, 150),
    "button": (150, 96, 190),
    "box": (176, 118, 60),
    "target": (70, 170, 96),
    "item": (206, 92, 180),
    "enemy": (150, 32, 40),
    "teleport": (86, 118, 220),
    "agent": (52, 96, 210),
    "ice": (178, 224, 246),
    "mud": (122, 96, 66),
}


def render_frame(engine) -> np.ndarray:
    lv = engine.level
    S = CELL
    W, H = lv.width * S, lv.height * S
    img = Image.new("RGB", (W, H), COLORS["floor"])
    d = ImageDraw.Draw(img)

    def org(p):
        return p[0] * S, p[1] * S

    for x in range(lv.width + 1):
        d.line([x * S, 0, x * S, H], fill=COLORS["grid"])
    for y in range(lv.height + 1):
        d.line([0, y * S, W, y * S], fill=COLORS["grid"])

    # floor-family terrain (drawn first, under everything)
    for c in lv.ice:
        ox, oy = org(c)
        d.rectangle([ox, oy, ox + S - 1, oy + S - 1], fill=COLORS["ice"])
        d.line([ox + 2, oy + S - 3, ox + S - 3, oy + 2], fill=(230, 245, 252), width=1)
    for c in lv.mud:
        ox, oy = org(c)
        d.rectangle([ox, oy, ox + S - 1, oy + S - 1], fill=COLORS["mud"])
    for w in lv.walls:
        _wall(d, *org(w), S)
    for h in lv.hazards:
        _lava(d, *org(h), S)
    for tp in lv.teleporters:
        _portal(d, *org(tp.a), S)
        _portal(d, *org(tp.b), S)
    if lv.goal is not None:
        _flag(d, *org(lv.goal), S)
    if getattr(lv, "turret", None) is not None:
        _turret(d, *org(lv.turret), S)
    if lv.target is not None:
        if getattr(engine, "_target_is_plate", False):
            _plate(d, *org(lv.target), S)
        else:
            _target(d, *org(lv.target), S)
    for i, k in enumerate(lv.keys):
        if i not in engine.keys_collected:
            _key(d, *org(k.pos), S, _shade(COLORS["key"], k.color))
    for i, dr in enumerate(lv.doors):
        _door(d, *org(dr.pos), S, i in engine.doors_open, _shade(COLORS["door"], dr.color))
    for b in lv.buttons:
        _button(d, *org(b), S)
    for i, p in enumerate(lv.pickups):
        if i not in engine.pickups_collected:
            _coin(d, *org(p), S)
    for bx in engine.boxes:
        _crate(d, *org(bx), S)
    if engine.item_pos is not None and not engine.item_placed:
        _parcel(d, *org(engine.item_pos), S)
    for i, s in enumerate(getattr(lv, "switches", ())):        # aim-shoot: remote switch
        _switch(d, *org(s.pos), S, ("s", i) in getattr(engine, "neutralized", frozenset()))
    for i, e in enumerate(engine.enemy_positions()):           # shot guards vanish
        if ("e", i) not in getattr(engine, "neutralized", frozenset()):
            _monster(d, *org(e), S)
    _aim_overlay(d, engine, S)                                 # the mouse-delta aim ray
    _shot_overlay(d, engine, S)                                # the beam, on the firing tick
    _agent(d, *org(engine.agent), S, engine.holding_item)

    return np.asarray(img, dtype=np.uint8)


def _shot_overlay(d, engine, S):
    """The beam, drawn ONLY on the tick a shot connects (``engine.last_shot``).

    Without this a shot is nearly invisible: `_aim_overlay` traces to the first LIVE
    target, so the moment a switch is hit it leaves ``_target_cells()`` and the thin aim
    ray overshoots straight through it — the only cue that anything happened is a small X
    appearing on the switch. Aim-and-shoot is the channel closest to a real controller's
    mouse, and it deserves to be legible.

    Guarded on ``last_shot``, which is None on every non-firing tick and on every
    non-ranged level, so an unfired frame is byte-identical to before.
    """
    hit = getattr(engine, "last_shot", None)
    if hit is None:
        return

    def ctr(c):
        return (c[0] * S + S // 2, c[1] * S + S // 2)

    ax, ay = ctr(engine.agent)
    hx, hy = ctr(hit)
    # A hot core inside a wider glow reads as a beam at a glance; a single line reads as
    # the aim ray it sits on top of. (No muzzle flash: `_agent` draws after this and would
    # cover it anyway.)
    d.line([ax, ay, hx, hy], fill=(255, 176, 92), width=7)
    d.line([ax, ay, hx, hy], fill=(255, 248, 224), width=3)
    r = S // 2 - 2                                   # impact burst on the struck cell
    d.ellipse([hx - r, hy - r, hx + r, hy + r], outline=(255, 232, 170), width=3)


def _switch(d, ox, oy, S, down):
    """A remote switch — a small dish/beacon; dimmed with an X once shot."""
    cx, cy = ox + S // 2, oy + S // 2
    r = S // 2 - 3
    col = (150, 128, 74) if down else (214, 69, 65)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=2)
    d.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=col)
    if down:
        d.line([cx - r, cy - r, cx + r, cy + r], fill=(120, 120, 120), width=2)
        d.line([cx - r, cy + r, cx + r, cy - r], fill=(120, 120, 120), width=2)


def _aim_overlay(d, engine, S):
    """Draw the agent's aim ray (only on ranged levels) so the mouse-delta channel is
    visible: a barrel in the aim direction + a dotted ray to the first wall/target,
    traced with the SAME Bresenham the engine fires."""
    if not getattr(engine, "_has_ranged", False):
        return
    from math import gcd
    from .engine import _bresenham
    ax, ay = engine.aim
    if ax == 0 and ay == 0:
        return
    lv = engine.level
    g = gcd(abs(ax), abs(ay)) or 1
    rx, ry = ax // g, ay // g
    n = lv.width + lv.height + 2
    far = (engine.agent[0] + rx * n, engine.agent[1] + ry * n)
    targets = engine._target_cells()

    def ctr(c):
        return (c[0] * S + S // 2, c[1] * S + S // 2)

    path, first = [], True
    for c in _bresenham(engine.agent[0], engine.agent[1], far[0], far[1]):
        if first:
            first = False
            continue
        if not (0 <= c[0] < lv.width and 0 <= c[1] < lv.height) or c in engine._walls:
            break
        path.append(c)
        if c in targets:
            break
    # On a firing tick the beam says where the shot went, and says it better. Drawing the
    # ray too forks the picture: the ray is a POLYLINE through Bresenham cell centres (it
    # zigzags), the beam is straight to the struck cell, so the two visibly diverge.
    if path and getattr(engine, "last_shot", None) is None:
        d.line([ctr(engine.agent)] + [ctr(c) for c in path], fill=(240, 140, 90), width=2)
    cx, cy = ctr(engine.agent)
    d.line([cx, cy, cx + rx * S * 0.45, cy + ry * S * 0.45], fill=(28, 32, 42), width=5)


# --------------------------------------------------------------------------- #
# icon primitives (ox, oy = cell top-left; S = cell size)                     #
# --------------------------------------------------------------------------- #
def _lw(S):
    return max(2, S // 12)


def _wall(d, ox, oy, S):
    d.rectangle([ox, oy, ox + S - 1, oy + S - 1], fill=COLORS["wall"])
    seam = (74, 82, 94)
    d.line([ox, oy + S // 2, ox + S, oy + S // 2], fill=seam)
    d.line([ox + S // 2, oy, ox + S // 2, oy + S // 2], fill=seam)
    d.line([ox + S // 3, oy + S // 2, ox + S // 3, oy + S], fill=seam)


def _lava(d, ox, oy, S):
    d.rectangle([ox + 1, oy + 1, ox + S - 2, oy + S - 2], fill=(190, 45, 25))
    for fx, fy, fr in ((0.32, 0.34, 0.15), (0.66, 0.52, 0.20), (0.44, 0.74, 0.12)):
        cx, cy, r = ox + S * fx, oy + S * fy, S * fr
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 140, 35))
        d.ellipse([cx - r * 0.5, cy - r * 0.5, cx + r * 0.3, cy + r * 0.3], fill=(255, 226, 120))
    d.line([ox + 1, oy + 3, ox + S - 2, oy + 3], fill=(120, 22, 10), width=2)


def _flag(d, ox, oy, S):
    px = ox + S * 0.32
    d.line([px, oy + S * 0.18, px, oy + S * 0.86], fill=(92, 72, 52), width=_lw(S))
    d.polygon([(px, oy + S * 0.2), (px, oy + S * 0.52), (ox + S * 0.8, oy + S * 0.36)],
              fill=COLORS["goal"])


def _key(d, ox, oy, S, col):
    r = S * 0.17
    cx, cy = ox + S * 0.33, oy + S * 0.5
    w = _lw(S)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=w)
    d.line([cx + r * 0.6, cy, ox + S * 0.82, cy], fill=col, width=w)
    d.line([ox + S * 0.68, cy, ox + S * 0.68, cy + S * 0.16], fill=col, width=w)
    d.line([ox + S * 0.82, cy, ox + S * 0.82, cy + S * 0.16], fill=col, width=w)


def _door(d, ox, oy, S, is_open, col):
    if is_open:
        d.rectangle([ox + 3, oy + 2, ox + S - 4, oy + S - 3], outline=COLORS["door_open"], width=2)
        d.line([ox + S - 8, oy + 3, ox + S - 8, oy + S - 4], fill=COLORS["door_open"], width=2)
        return
    d.rectangle([ox + 3, oy + 2, ox + S - 4, oy + S - 2], fill=col)
    d.rectangle([ox + 6, oy + 5, ox + S - 7, oy + S - 5], outline=(28, 18, 8))
    ky = oy + S * 0.5
    d.ellipse([ox + S - 11, ky - 2, ox + S - 7, ky + 2], fill=(244, 222, 120))


def _button(d, ox, oy, S):
    d.rectangle([ox + 4, oy + 4, ox + S - 5, oy + S - 5], fill=(92, 92, 112))
    r = S * 0.22
    cx, cy = ox + S * 0.5, oy + S * 0.5
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=COLORS["button"])


def _coin(d, ox, oy, S):
    r = S * 0.28
    cx, cy = ox + S * 0.5, oy + S * 0.5
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(242, 198, 66), outline=(182, 142, 40), width=2)
    d.ellipse([cx - r * 0.55, cy - r * 0.55, cx + r * 0.55, cy + r * 0.55], outline=(182, 142, 40))


def _crate(d, ox, oy, S):
    d.rectangle([ox + 3, oy + 3, ox + S - 4, oy + S - 4], fill=COLORS["box"], outline=(120, 78, 36), width=2)
    d.line([ox + 3, oy + 3, ox + S - 4, oy + S - 4], fill=(120, 78, 36), width=2)
    d.line([ox + S - 4, oy + 3, ox + 3, oy + S - 4], fill=(120, 78, 36), width=2)


def _parcel(d, ox, oy, S):
    d.rectangle([ox + 5, oy + 5, ox + S - 6, oy + S - 6], fill=COLORS["item"], outline=(150, 50, 130), width=2)
    d.line([ox + S * 0.5, oy + 5, ox + S * 0.5, oy + S - 6], fill=(255, 222, 242), width=2)
    d.line([ox + 5, oy + S * 0.5, ox + S - 6, oy + S * 0.5], fill=(255, 222, 242), width=2)


def _target(d, ox, oy, S):
    cx, cy = ox + S * 0.5, oy + S * 0.5
    r = S * 0.3
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=COLORS["target"], width=2)
    d.line([cx - r, cy, cx + r, cy], fill=COLORS["target"])
    d.line([cx, cy - r, cx, cy + r], fill=COLORS["target"])


def _plate(d, ox, oy, S):
    """A pressure plate — a flat inset tile (the box's destination). Deliberately
    distinct from the carry drop-target crosshair so BOX_ON_TARGET reads clearly."""
    d.rectangle([ox + 4, oy + 4, ox + S - 5, oy + S - 5], fill=(206, 214, 176),
                outline=(120, 132, 84), width=2)
    d.rectangle([ox + 8, oy + 8, ox + S - 9, oy + S - 9], outline=(120, 132, 84))


def _turret(d, ox, oy, S):
    """A fixed firing station — a mounted base + barrel. The agent must stand on it
    to fire (the mouse-delta aim channel is only live from here)."""
    cx, cy = ox + S * 0.5, oy + S * 0.5
    r = S * 0.28
    d.rectangle([cx - r, cy - r * 0.5, cx + r, cy + r], fill=(96, 104, 120),
                outline=(40, 46, 58), width=2)
    d.ellipse([cx - r * 0.6, cy - r * 0.6, cx + r * 0.6, cy + r * 0.2], fill=(150, 158, 172))
    d.line([cx, cy, cx + r * 1.3, cy - r * 0.9], fill=(40, 46, 58), width=max(3, S // 9))


def _monster(d, ox, oy, S):
    d.ellipse([ox + 3, oy + 5, ox + S - 4, oy + S - 3], fill=COLORS["enemy"])
    for fx in (0.32, 0.5, 0.68):
        d.polygon([(ox + S * (fx - 0.09), oy + 8), (ox + S * fx, oy + 1),
                   (ox + S * (fx + 0.09), oy + 8)], fill=COLORS["enemy"])
    for ex in (0.38, 0.62):
        d.ellipse([ox + S * ex - 3, oy + S * 0.46 - 3, ox + S * ex + 3, oy + S * 0.46 + 3], fill=(255, 255, 255))
        d.ellipse([ox + S * ex - 1, oy + S * 0.46 - 1, ox + S * ex + 1, oy + S * 0.46 + 1], fill=(0, 0, 0))


def _portal(d, ox, oy, S):
    cx, cy = ox + S * 0.5, oy + S * 0.5
    for i, fr in enumerate((0.34, 0.23, 0.12)):
        rr = S * fr
        col = COLORS["teleport"] if i % 2 == 0 else (156, 126, 232)
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=col, width=2)


def _agent(d, ox, oy, S, holding):
    r = S * 0.32
    cx, cy = ox + S * 0.5, oy + S * 0.5
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=COLORS["agent"], outline=(20, 40, 110), width=2)
    for ex in (0.4, 0.6):
        d.ellipse([ox + S * ex - 3, oy + S * 0.44 - 3, ox + S * ex + 3, oy + S * 0.44 + 3], fill=(255, 255, 255))
        d.ellipse([ox + S * ex - 1, oy + S * 0.44 - 1, ox + S * ex + 1, oy + S * 0.44 + 1], fill=(20, 30, 60))
    if holding:
        d.rectangle([cx - 4, cy + 3, cx + 4, cy + 10], fill=COLORS["item"])


def _shade(base, k: int):
    """Slightly vary a colour by key/door index so colour-paired keys and doors stay matchable."""
    r, g, b = base
    shift = (k * 47) % 120 - 60
    return (max(0, min(255, r + shift)), max(0, min(255, g - shift)), b)

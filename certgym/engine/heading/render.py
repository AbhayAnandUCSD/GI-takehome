"""Side-view raster rendering of a `heading` (aim-launch) engine.

Draws a REAL aim indicator from the stored aim vector (not sign(vx) like the
platformer) — the whole point of the substrate is that the mouse-delta AIM channel
is *visible*. Also draws a dotted predicted arc (aim preview), the in-flight
projectile with a reconstructed trail, a bullseye target (semantic prior), and a
power meter. Render-only + pure geometry: it never mutates engine state.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from .level import launch_velocity, step_projectile

SKY = (222, 236, 247)
GROUND = (70, 78, 92)
GROUND_TOP = (110, 170, 110)
OBSTACLE = (96, 88, 104)
LAUNCH = (52, 96, 210)
BARREL = (34, 58, 130)
PROJ = (40, 44, 54)
TRAIL = (150, 120, 60)
PREVIEW = (120, 128, 150)
TARGET_RINGS = [(214, 69, 65), (245, 245, 245), (214, 69, 65), (245, 245, 245)]
POWER_BG = (40, 44, 54)
POWER_FG = (240, 191, 74)
WIN_FLASH = (74, 187, 106)


def _flight_path(engine):
    """Reconstruct the fired projectile's arc from the launcher (pure; no mutation)."""
    lv = engine.level
    if not engine.fired:
        return []
    px, py = lv.launcher
    vx, vy = launch_velocity(lv, engine.aim[0], engine.aim[1])
    pts = [(px, py)]
    for f in range(max(0, engine._flight)):
        px, py, vx, vy, outcome = step_projectile(px, py, vx, vy, lv, engine._fire_t + f)
        pts.append((px, py))
        if outcome != "fly":
            break
    return pts


def _preview_path(engine, n=26):
    """A short predicted arc along the CURRENT aim (before firing) — the aim preview."""
    lv = engine.level
    px, py = lv.launcher
    vx, vy = launch_velocity(lv, engine.aim[0], engine.aim[1])
    pts = [(px, py)]
    for f in range(n):
        px, py, vx, vy, outcome = step_projectile(px, py, vx, vy, lv, engine._fire_t + f)
        pts.append((px, py))
        if outcome != "fly":
            break
    return pts


def render_frame(engine) -> np.ndarray:
    lv = engine.level
    W, H = int(lv.world_w), int(lv.world_h)
    img = Image.new("RGB", (W, H), WIN_FLASH if engine.won else SKY)
    d = ImageDraw.Draw(img)

    # ground
    fy = lv.floor_y()
    d.rectangle([0, fy, W, H], fill=GROUND)
    d.rectangle([0, fy, W, fy + 4], fill=GROUND_TOP)

    for o in lv.obstacles:
        d.rectangle([o.x, o.y, o.x + o.w, o.y + o.h], fill=OBSTACLE)

    # target bullseye
    tr = lv.target.rect_at(engine.t)
    cx, cy = tr.cx, tr.cy
    r = max(tr.w, tr.h) / 2
    for i, col in enumerate(TARGET_RINGS):
        rr = r * (1.0 - i / len(TARGET_RINGS))
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=col)

    # aim preview (dotted) before firing
    if not engine.fired:
        pv = _preview_path(engine)
        for i in range(0, len(pv) - 1, 2):
            x0, y0 = pv[i]
            d.ellipse([x0 - 1.5, y0 - 1.5, x0 + 1.5, y0 + 1.5], fill=PREVIEW)

    # projectile trail + ball
    if engine.fired:
        path = _flight_path(engine)
        if len(path) >= 2:
            d.line([(p[0], p[1]) for p in path], fill=TRAIL, width=2)
        if engine.proj is not None:
            px, py = engine.proj[0], engine.proj[1]
            pr = lv.proj_radius
            d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=PROJ)

    # launcher + barrel (real aim direction)
    lx, ly = lv.launcher
    vx, vy = launch_velocity(lv, engine.aim[0], engine.aim[1])
    mag = math.hypot(vx, vy) or 1.0
    bl = 26.0
    bx, by = lx + vx / mag * bl, ly + vy / mag * bl
    d.line([lx, ly, bx, by], fill=BARREL, width=5)
    d.ellipse([lx - 9, ly - 9, lx + 9, ly + 9], fill=LAUNCH, outline=(20, 40, 110))

    # power meter (top-left)
    power = mag
    power_max = lv.aim_max_u * lv.aim_unit
    frac = max(0.0, min(1.0, power / (power_max or 1.0)))
    d.rectangle([8, 8, 108, 18], fill=POWER_BG)
    d.rectangle([8, 8, 8 + int(100 * frac), 18], fill=POWER_FG)

    return np.asarray(img, dtype=np.uint8)

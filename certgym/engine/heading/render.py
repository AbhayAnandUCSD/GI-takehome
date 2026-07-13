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

from .level import heading_dir, launch_velocity, step_projectile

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


def _sim_path(engine, n):
    """Simulate a projectile from the launcher along the current aim; return the list
    of (ground-x, ground-y, z) samples (pure; no mutation)."""
    lv = engine.level
    px, py = lv.launcher
    vx, vy, vz = launch_velocity(lv, engine.aim[0], engine.aim[1])
    pz = 0.0
    pts = [(px, py, pz)]
    for f in range(max(0, n)):
        px, py, vx, vy, pz, vz, outcome = step_projectile(px, py, vx, vy, pz, vz, lv, engine._fire_t + f)
        pts.append((px, py, pz))
        if outcome != "fly":
            break
    return pts


def _flight_path(engine):
    return _sim_path(engine, engine._flight) if engine.fired else []


def _preview_path(engine, n=26):
    return _sim_path(engine, n)


FIELD = (150, 190, 120)
SHADOW = (70, 90, 60)
ZONE_EDGE = (214, 69, 65)


def _bullseye(d, cx, cy, r):
    for i, col in enumerate(TARGET_RINGS):
        rr = r * (1.0 - i / len(TARGET_RINGS))
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=col)


def _power_bar(d, engine):
    vx, vy, vz = launch_velocity(engine.level, engine.aim[0], engine.aim[1])
    power_max = engine.level.aim_max_u * engine.level.aim_unit
    frac = max(0.0, min(1.0, math.hypot(vx, vy) / (power_max or 1.0)))
    d.rectangle([8, 8, 108, 18], fill=POWER_BG)
    d.rectangle([8, 8, 8 + int(100 * frac), 18], fill=POWER_FG)


ARENA_BG = (196, 204, 214)
WALL = (66, 72, 86)
CHASER = (198, 60, 56)
BULLET = (34, 38, 48)


def render_frame(engine) -> np.ndarray:
    plane = engine.level.world_plane
    if plane == "topdown_loft":
        return _render_topdown(engine)
    if plane == "topdown_arena":
        return _render_arena(engine)
    return _render_side(engine)


def _render_arena(engine) -> np.ndarray:
    lv = engine.level
    W, H = int(lv.world_w), int(lv.world_h)
    img = Image.new("RGB", (W, H), WIN_FLASH if engine.hit else ARENA_BG)
    d = ImageDraw.Draw(img)

    for o in lv.obstacles:                          # cover walls (block movement + LOS)
        d.rectangle([o.x, o.y, o.x + o.w, o.y + o.h], fill=WALL)

    tr = lv.target.rect_at(engine.t)                # target
    _bullseye(d, tr.cx, tr.cy, min(tr.w, tr.h) / 2)

    if engine.bullet is not None:                   # straight-line bullet
        bx, by, bvx, bvy = engine.bullet
        mag = math.hypot(bvx, bvy) or 1.0
        d.line([bx - bvx / mag * 10, by - bvy / mag * 10, bx, by], fill=BULLET, width=3)

    if engine.chaser_pos is not None:               # reactive chaser (menacing)
        cx, cy = engine.chaser_pos
        d.ellipse([cx - 11, cy - 11, cx + 11, cy + 11], fill=CHASER, outline=(90, 20, 20))
        for ex in (cx - 4, cx + 4):
            d.ellipse([ex - 2, cy - 3, ex + 2, cy + 1], fill=(255, 255, 255))

    ax, ay = engine.pos                             # agent as an aircraft (triangle) facing its heading
    r = lv.agent_radius + 3.0
    dx, dy = heading_dir(lv, engine.heading_u)
    px, py = -dy, dx                                # perpendicular
    nose = (ax + dx * r * 1.5, ay + dy * r * 1.5)
    left = (ax - dx * r * 0.7 + px * r, ay - dy * r * 0.7 + py * r)
    right = (ax - dx * r * 0.7 - px * r, ay - dy * r * 0.7 - py * r)
    d.polygon([nose, left, right], fill=LAUNCH, outline=(20, 40, 110))
    d.line([ax, ay, ax + dx * (r + 16), ay + dy * (r + 16)], fill=BARREL, width=3)  # aim line
    return np.asarray(img, dtype=np.uint8)


def _render_side(engine) -> np.ndarray:
    lv = engine.level
    W, H = int(lv.world_w), int(lv.world_h)
    img = Image.new("RGB", (W, H), WIN_FLASH if engine.won else SKY)
    d = ImageDraw.Draw(img)

    fy = lv.floor_y()
    d.rectangle([0, fy, W, H], fill=GROUND)
    d.rectangle([0, fy, W, fy + 4], fill=GROUND_TOP)
    for o in lv.obstacles:
        d.rectangle([o.x, o.y, o.x + o.w, o.y + o.h], fill=OBSTACLE)

    tr = lv.target.rect_at(engine.t)
    _bullseye(d, tr.cx, tr.cy, max(tr.w, tr.h) / 2)

    if not engine.fired:                            # dotted aim preview
        for i in range(0, len(_preview_path(engine)) - 1, 2):
            x0, y0, _ = _preview_path(engine)[i]
            d.ellipse([x0 - 1.5, y0 - 1.5, x0 + 1.5, y0 + 1.5], fill=PREVIEW)
    else:                                           # projectile trail + ball
        path = _flight_path(engine)
        if len(path) >= 2:
            d.line([(p[0], p[1]) for p in path], fill=TRAIL, width=2)
        if engine.proj is not None:
            px, py = engine.proj[0], engine.proj[1]
            pr = lv.proj_radius
            d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=PROJ)

    lx, ly = lv.launcher                            # launcher + real-aim barrel
    vx, vy, vz = launch_velocity(lv, engine.aim[0], engine.aim[1])
    mag = math.hypot(vx, vy) or 1.0
    bx, by = lx + vx / mag * 26.0, ly + vy / mag * 26.0
    d.line([lx, ly, bx, by], fill=BARREL, width=5)
    d.ellipse([lx - 9, ly - 9, lx + 9, ly + 9], fill=LAUNCH, outline=(20, 40, 110))
    _power_bar(d, engine)
    return np.asarray(img, dtype=np.uint8)


def _render_topdown(engine) -> np.ndarray:
    """Top-down lofted throw (cornhole/beanbag): the field seen from above; the
    beanbag is drawn at its ground position with a SHADOW, lifted up-screen by its
    fake-z height so the arc reads as a throw, and lands in the target zone."""
    lv = engine.level
    W, H = int(lv.world_w), int(lv.world_h)
    img = Image.new("RGB", (W, H), WIN_FLASH if engine.won else FIELD)
    d = ImageDraw.Draw(img)

    for o in lv.obstacles:                          # low decor (thrown over)
        d.rectangle([o.x, o.y, o.x + o.w, o.y + o.h], fill=OBSTACLE)

    tr = lv.target.rect_at(engine.t)                # landing ZONE (ground rect + bullseye)
    d.rectangle([tr.x, tr.y, tr.x + tr.w, tr.y + tr.h], outline=ZONE_EDGE, width=3)
    _bullseye(d, tr.cx, tr.cy, min(tr.w, tr.h) / 2)

    if not engine.fired:                            # dotted predicted ground track
        for i in range(0, len(_preview_path(engine)) - 1, 2):
            x0, y0, _ = _preview_path(engine)[i]
            d.ellipse([x0 - 1.5, y0 - 1.5, x0 + 1.5, y0 + 1.5], fill=PREVIEW)
    else:
        path = _flight_path(engine)
        if len(path) >= 2:
            d.line([(p[0], p[1]) for p in path], fill=SHADOW, width=1)  # ground shadow track
        if engine.proj is not None:
            px, py, _, _, pz, _ = engine.proj
            pr = lv.proj_radius
            d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=SHADOW)     # shadow
            by = py - pz                                                     # lift by height
            d.ellipse([px - pr, by - pr, px + pr, by + pr], fill=PROJ)       # bag

    lx, ly = lv.launcher                            # thrower + aim arrow (ground dir)
    vx, vy, vz = launch_velocity(lv, engine.aim[0], engine.aim[1])
    mag = math.hypot(vx, vy) or 1.0
    d.line([lx, ly, lx + vx / mag * 26.0, ly + vy / mag * 26.0], fill=BARREL, width=4)
    d.ellipse([lx - 9, ly - 9, lx + 9, ly + 9], fill=LAUNCH, outline=(20, 40, 110))
    _power_bar(d, engine)
    return np.asarray(img, dtype=np.uint8)

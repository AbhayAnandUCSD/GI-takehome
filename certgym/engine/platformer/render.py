"""Side-view raster rendering of a platformer engine's current state."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

SKY = (222, 236, 247)
GROUND = (70, 78, 92)
GROUND_TOP = (110, 170, 110)
LAVA = (214, 69, 65)
GOAL = (74, 187, 106)
COIN = (240, 191, 74)
AGENT = (52, 96, 210)
SPRING_COIL = (120, 128, 140)
SPRING_TOP = (232, 128, 42)
ENEMY = (150, 82, 45)
ENEMY_FOOT = (86, 46, 24)
KEY = (226, 192, 74)
DOOR = (150, 96, 200)


def render_frame(engine) -> np.ndarray:
    lv = engine.level
    W, H = int(lv.world_w), int(lv.world_h)
    img = Image.new("RGB", (W, H), SKY)
    d = ImageDraw.Draw(img)

    for lava in lv.lava:
        d.rectangle([lava.x, lava.y, lava.x + lava.w, lava.y + lava.h], fill=LAVA)
    for p in lv.platforms:
        d.rectangle([p.x, p.y, p.x + p.w, p.y + p.h], fill=GROUND)
        d.rectangle([p.x, p.y, p.x + p.w, p.y + 4], fill=GROUND_TOP)  # grassy top

    for s in lv.springs:
        d.rectangle([s.x, s.y + s.h * 0.35, s.x + s.w, s.y + s.h], fill=SPRING_COIL)
        cy = s.y + s.h * 0.45
        while cy < s.y + s.h:                              # coil striping
            d.line([s.x + 1, cy, s.x + s.w - 1, cy], fill=(88, 94, 106), width=1)
            cy += 4
        d.rectangle([s.x - 2, s.y + s.h * 0.15, s.x + s.w + 2, s.y + s.h * 0.42], fill=SPRING_TOP)

    for i, dr in enumerate(lv.doors):
        if i not in engine.doors_open:
            r = dr.rect
            d.rectangle([r.x, r.y, r.x + r.w, r.y + r.h], fill=DOOR)
            d.rectangle([r.x, r.cy - 4, r.x + r.w, r.cy + 4], fill=(64, 38, 96))  # lock band
    for k in lv.keys:
        if k.key_id not in engine.keys_held:
            kx, ky = k.pos
            d.ellipse([kx - 5, ky - 5, kx + 5, ky + 3], outline=KEY, width=2)     # bow
            d.line([kx, ky + 2, kx, ky + 10], fill=KEY, width=2)                   # stem
            d.line([kx, ky + 10, kx + 4, ky + 10], fill=KEY, width=2)             # bit

    g = lv.goal
    d.rectangle([g.x, g.y, g.x + g.w, g.y + g.h], fill=GOAL)
    d.line([g.x + 2, g.y, g.x + 2, g.y + g.h], fill=(40, 120, 60), width=2)

    for i, c in enumerate(lv.coins):
        if i not in engine.collected:
            d.ellipse([c[0] - 6, c[1] - 6, c[0] + 6, c[1] + 6], fill=COIN, outline=(180, 140, 40))

    for er in engine._enemy_rects():
        d.rectangle([er.x, er.y + er.h * 0.55, er.x + er.w, er.y + er.h], fill=ENEMY_FOOT)  # feet
        d.ellipse([er.x, er.y, er.x + er.w, er.y + er.h * 0.85], fill=ENEMY)                 # body/head
        ey = er.y + er.h * 0.36
        for ex in (er.x + er.w * 0.32, er.x + er.w * 0.68):                                  # eyes
            d.ellipse([ex - 2.5, ey - 3, ex + 2.5, ey + 3], fill=(255, 255, 255))
            d.ellipse([ex - 1, ey - 1, ex + 1.4, ey + 2], fill=(20, 20, 20))

    ar = engine._agent_rect()
    d.rectangle([ar.x, ar.y, ar.x + ar.w, ar.y + ar.h], fill=AGENT, outline=(20, 40, 110))
    # eyes-ish facing marker
    ex = ar.x + ar.w * (0.7 if engine.body.velocity[0] >= 0 else 0.3)
    d.ellipse([ex - 2, ar.y + 6, ex + 2, ar.y + 10], fill=(255, 255, 255))

    return np.asarray(img, dtype=np.uint8)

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

    g = lv.goal
    d.rectangle([g.x, g.y, g.x + g.w, g.y + g.h], fill=GOAL)
    d.line([g.x + 2, g.y, g.x + 2, g.y + g.h], fill=(40, 120, 60), width=2)

    for i, c in enumerate(lv.coins):
        if i not in engine.collected:
            d.ellipse([c[0] - 6, c[1] - 6, c[0] + 6, c[1] + 6], fill=COIN, outline=(180, 140, 40))

    ar = engine._agent_rect()
    d.rectangle([ar.x, ar.y, ar.x + ar.w, ar.y + ar.h], fill=AGENT, outline=(20, 40, 110))
    # eyes-ish facing marker
    ex = ar.x + ar.w * (0.7 if engine.body.velocity[0] >= 0 else 0.3)
    d.ellipse([ex - 2, ar.y + 6, ex + 2, ar.y + 10], fill=(255, 255, 255))

    return np.asarray(img, dtype=np.uint8)

"""Procedural composer for platformer levels: EnvSpec -> PlatformerLevel.

Builds a left-to-right run of solid ground pillars separated by gaps (some lava,
some holes) plus a few elevated ledges with coins, and a goal at the right end.
Gap widths and ledge heights are capped by the physics' jump reach, so levels
lean solvable — while genuinely-too-hard configs still get rejected by the
forward-sim oracle (an honest lower bound, never a false ship).
"""

from __future__ import annotations

import random
from typing import List

from ...dsl.schema import EnvSpec, ObjectiveSpec, ObjectiveType
from .level import PlatformerLevel, Rect

TILE = 32


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def materialize(spec: EnvSpec) -> PlatformerLevel:
    g = spec.generator
    rng = random.Random(spec.seed * 7919 + 13)

    wt = _clamp(g.width, 9, 18)
    ht = _clamp(g.height, 8, 12)
    world_w = wt * TILE
    world_h = ht * TILE
    ground_y = world_h - TILE  # top surface of ground

    # physics reach (defaults on the level); build a probe to read the numbers
    probe = PlatformerLevel(world_w, world_h, (0, 0), Rect(0, 0, 1, 1))
    max_gap = min(3 * TILE, 0.72 * probe.max_jump_run())
    max_rise = min(2 * TILE, 0.85 * probe.max_jump_height())

    objective = spec.objective.type
    if objective == ObjectiveType.PICK_AND_PLACE:
        objective = ObjectiveType.REACH_GOAL  # not supported on this substrate

    difficulty = 0.5 + g.wall_density  # more gaps when denser
    n_lava = g.n_hazards

    # --- ground pillars separated by gaps -------------------------------- #
    platforms: List[Rect] = []
    lava: List[Rect] = []
    x = 0.0
    gap_slots = []  # (x0, w) of gaps, to optionally fill with lava
    first_seg_end = 0.0
    while x < world_w - TILE:
        seg_w = rng.randint(2, 4) * TILE
        seg_w = min(seg_w, world_w - x)
        platforms.append(Rect(x, ground_y, seg_w, world_h - ground_y))
        if first_seg_end == 0.0:
            first_seg_end = x + seg_w
        x += seg_w
        if x >= world_w - 2 * TILE:
            break
        # a gap (unless we're near the end)
        if rng.random() < difficulty:
            gap_w = rng.randint(1, max(1, int(max_gap // TILE))) * TILE
            gap_w = min(gap_w, world_w - x - TILE)
            if gap_w >= TILE:
                gap_slots.append((x, gap_w))
                x += gap_w
    # ensure a final landing segment with the goal
    if not platforms or platforms[-1].x + platforms[-1].w < world_w:
        last_x = platforms[-1].x + platforms[-1].w if platforms else 0
        platforms.append(Rect(last_x, ground_y, world_w - last_x, world_h - ground_y))

    # lava in some gaps
    rng.shuffle(gap_slots)
    for gx, gw in gap_slots[:n_lava]:
        lava.append(Rect(gx, ground_y + TILE * 0.4, gw, world_h - (ground_y + TILE * 0.4)))

    # --- elevated ledges + coins ----------------------------------------- #
    coins: List = []
    n_ledges = _clamp(g.n_pickups if objective == ObjectiveType.COLLECT_ALL else 2, 0, 6)
    for _ in range(n_ledges):
        base = rng.choice(platforms)
        rise = rng.choice([TILE, min(2 * TILE, int(max_rise))]) if max_rise >= TILE else TILE
        ly = ground_y - rise
        lw = 2 * TILE
        lx = _clamp(base.x + rng.randint(0, max(0, int(base.w // TILE) - 2)) * TILE, 0, world_w - lw)
        platforms.append(Rect(lx, ly, lw, TILE * 0.5))
        coins.append((lx + lw / 2, ly - 12))

    if objective == ObjectiveType.COLLECT_ALL and len(coins) < 2:
        # guarantee enough coins for a meaningful collect objective
        for i in range(2 - len(coins)):
            base = platforms[i % len(platforms)]
            coins.append((base.cx, ground_y - 14))

    # --- agent + goal ---------------------------------------------------- #
    agent_start = (TILE * 0.9, ground_y - probe.agent_h / 2 - 1)
    goal = Rect(world_w - TILE * 1.4, ground_y - TILE * 1.2, TILE * 1.0, TILE * 1.2)

    horizon = int(6 * world_w / (probe.move_speed * probe.dt))
    horizon = _clamp(horizon, 200, 1200)

    return PlatformerLevel(
        world_w=world_w, world_h=world_h, agent_start=agent_start, goal=goal,
        platforms=tuple(platforms), lava=tuple(lava), coins=tuple(coins),
        objective=ObjectiveSpec(objective, spec.objective.count),
        reward=spec.reward, horizon=horizon, seed=spec.seed,
    )

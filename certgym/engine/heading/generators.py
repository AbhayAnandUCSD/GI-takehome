"""``materialize(EnvSpec) -> HeadingLevel`` for the heading substrate (Family 1).

Deterministic (``random.Random(spec.seed)``), and **hittable-by-construction**: it
places the target on a point that a real discrete aim actually reaches (verified
with the SAME ``simulate_shot`` primitive the oracle uses, so generator and oracle
cannot diverge), while requiring that the brain-dead naive aims MISS (so the env is
non-trivial and ``degeneracy_naive`` has teeth). The positive-only oracle remains
the real gate — an env that can't be certified is rejected, never shipped.
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

from ...dsl.schema import (EnvSpec, HeadingSpec, ObjectiveSpec, ObjectiveType,
                           RewardSpec)
from .level import HeadingLevel, Rect, Target, simulate_shot

_TARGET_WH = {"small": (20.0, 20.0), "medium": (30.0, 30.0), "large": (46.0, 46.0)}
_AIM_MAX_U = 12


def _naive_aims(level: HeadingLevel) -> List[Tuple[int, int]]:
    """The aims the engine's naive_policies fire (default aim + 4-nudge sweeps),
    clamped to the aim box — a shipped level must NOT be won by any of these."""
    ax0, ay0 = level.aim0
    axm, axM, aym, ayM = level.aim_bounds()

    def clamp(ax, ay):
        return (min(max(ax, axm), axM), min(max(ay, aym), ayM))

    return [clamp(ax0, ay0),
            clamp(ax0, ay0 - 4), clamp(ax0, ay0 + 4),
            clamp(ax0 + 4, ay0), clamp(ax0 - 4, ay0)]


def _base_level(hs: HeadingSpec, world_w: float, world_h: float,
                launcher, ground_y: float, target: Target) -> HeadingLevel:
    aim_unit = max(1e-6, hs.power_max / _AIM_MAX_U)
    return HeadingLevel(
        world_w=world_w, world_h=world_h, launcher=launcher, target=target,
        obstacles=(), ground_y=ground_y, world_plane="sideview",
        gravity=hs.gravity, wind=hs.wind,
        objective=ObjectiveSpec(ObjectiveType.HIT_TARGET),
        reward=RewardSpec(), horizon=300, seed=0,
        aim_max_u=_AIM_MAX_U, aim_unit=aim_unit, aim0=(6, -6),
        proj_radius=6.0, flight_cap=260, dt=1.0 / 50.0, substeps=2,
    )


def materialize(spec: EnvSpec) -> HeadingLevel:
    rng = random.Random(spec.seed * 7919 + 17)
    hs = spec.generator.heading or HeadingSpec()

    world_w, world_h = 680.0, 420.0
    ground_y = world_h - 24.0
    launcher = (60.0, ground_y - 8.0)
    tw, th = _TARGET_WH.get(hs.target_size, _TARGET_WH["medium"])

    placeholder = Target(rect=Rect(world_w - 80.0, ground_y - 120.0, tw, th))
    base = _base_level(hs, world_w, world_h, launcher, ground_y, placeholder)

    # Collect candidate (landing) points from every aim's real flight path, keeping
    # points that are a genuine shot (right of the launcher, off the floor, past a
    # minimum range) so a target there is provably hittable by that aim.
    axm, axM, aym, ayM = base.aim_bounds()
    min_range = 0.35 * world_w
    candidates: List[Tuple[int, int, float, float]] = []  # (aim_ax, aim_ay, x, y)
    for ay in range(aym, ayM + 1):
        for ax in range(axm, axM + 1):
            _, path = simulate_shot(base, ax, ay)
            for (px, py) in path[3:]:               # skip the muzzle stub
                if (px - launcher[0] >= min_range and tw / 2 < px < world_w - tw / 2
                        and th < py < ground_y - th):
                    candidates.append((ax, ay, px, py))

    rng.shuffle(candidates)
    for (ax, ay, cx, cy) in candidates:
        target = Target(rect=Rect(cx - tw / 2, cy - th / 2, tw, th))
        level = _base_level(hs, world_w, world_h, launcher, ground_y, target)
        # verify: (1) a discrete aim hits (positive certifiability),
        #         (2) NO naive aim hits (non-triviality / degeneracy teeth).
        hit_by_solution, _ = simulate_shot(level, ax, ay)
        if not hit_by_solution:
            continue
        if any(simulate_shot(level, nax, nay)[0] for (nax, nay) in _naive_aims(level)):
            continue
        return _finalize(level, spec)

    # Fallback: guaranteed-hittable mid-arc placement (should be rare). Uses a
    # mid-flight point of a fixed non-default aim.
    _, path = simulate_shot(base, axM, aym // 2 or -4)
    mid = path[len(path) // 2] if len(path) > 4 else (world_w * 0.6, ground_y - 100.0)
    cx = min(max(mid[0], tw), world_w - tw)
    cy = min(max(mid[1], th), ground_y - th)
    target = Target(rect=Rect(cx - tw / 2, cy - th / 2, tw, th))
    level = _base_level(hs, world_w, world_h, launcher, ground_y, target)
    return _finalize(level, spec)


def _finalize(level: HeadingLevel, spec: EnvSpec) -> HeadingLevel:
    import dataclasses
    return dataclasses.replace(level, horizon=spec.horizon or 300, seed=spec.seed)

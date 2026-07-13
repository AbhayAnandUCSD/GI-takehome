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
from .level import (HeadingLevel, Rect, Target, circle_blocked, find_hitting_shot,
                    landing_point, seg_blocked, simulate_shot)

_TARGET_WH = {"small": (20.0, 20.0), "medium": (30.0, 30.0), "large": (46.0, 46.0)}
_ZONE_WH = {"small": (42.0, 42.0), "medium": (58.0, 58.0), "large": (78.0, 78.0)}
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


def _naive_wins_moving(level) -> bool:
    """Pre-check that no brain-dead baseline wins a MOVING-target level at its
    actual fire time (fire-now fires ~t=1; each 4-nudge sweep fires ~t=5). The
    certify gate's degeneracy_naive is the real guarantee; this just keeps ship-rate
    up by not proposing obviously-trivial moving levels."""
    aims = _naive_aims(level)
    fire_ts = [1, 5, 5, 5, 5]
    return any(simulate_shot(level, ax, ay, ft)[0]
               for (ax, ay), ft in zip(aims, fire_ts))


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


def _loft_base(hs: HeadingSpec, world_w, world_h, thrower, zone: Target) -> HeadingLevel:
    aim_unit = max(1e-6, hs.power_max / _AIM_MAX_U)
    return HeadingLevel(
        world_w=world_w, world_h=world_h, launcher=thrower, target=zone,
        obstacles=(), ground_y=world_h, world_plane="topdown_loft",
        projectile_mode="lofted", gravity=max(500.0, hs.gravity), wind=hs.wind,
        objective=ObjectiveSpec(ObjectiveType.LAND_IN_ZONE),
        reward=RewardSpec(), horizon=300, seed=0,
        aim_max_u=_AIM_MAX_U, aim_unit=aim_unit, aim0=(6, -3),
        proj_radius=7.0, flight_cap=260, dt=1.0 / 50.0, substeps=2, loft_k=0.62,
    )


def _materialize_loft(spec: EnvSpec, hs: HeadingSpec, rng: random.Random) -> HeadingLevel:
    """Family 3: top-down lofted throw (cornhole/beanbag). deltaX = forward reach,
    deltaY = lateral aim; the throw arcs (fake-z) OVER the field and must LAND in a
    2D zone. Place the zone at a real landing point so a discrete aim reaches it."""
    world_w, world_h = 680.0, 460.0
    thrower = (60.0, world_h / 2.0)
    zw, zh = _ZONE_WH.get(hs.target_size, _ZONE_WH["medium"])
    base = _loft_base(hs, world_w, world_h, thrower,
                      Target(rect=Rect(world_w - 120, world_h / 2 - zh / 2, zw, zh)))

    axm, axM, aym, ayM = base.aim_bounds()
    lps = []
    for ay in range(aym, ayM + 1):
        for ax in range(axm, axM + 1):
            lp = landing_point(base, ax, ay)
            if lp and zw < lp[0] < world_w - zw and zh < lp[1] < world_h - zh \
                    and lp[0] - thrower[0] > 0.3 * world_w:
                lps.append(lp)
    rng.shuffle(lps)
    for (cx, cy) in lps:
        zone = Target(rect=Rect(cx - zw / 2, cy - zh / 2, zw, zh))
        level = _loft_base(hs, world_w, world_h, thrower, zone)
        if find_hitting_shot(level) is None:
            continue
        if any(simulate_shot(level, nax, nay)[0] for (nax, nay) in _naive_aims(level)):
            continue
        return _finalize(level, spec)

    # fallback: a central mid-reach landing
    lp = landing_point(base, axM // 2 or 6, 0) or (world_w * 0.6, world_h / 2)
    zone = Target(rect=Rect(lp[0] - zw / 2, lp[1] - zh / 2, zw, zh))
    return _finalize(_loft_base(hs, world_w, world_h, thrower, zone), spec)


def _arena_base(hs, W, H, agent_start, target, obstacles, chaser) -> HeadingLevel:
    return HeadingLevel(
        world_w=W, world_h=H, launcher=agent_start, target=target, obstacles=obstacles,
        ground_y=H, world_plane="topdown_arena", projectile_mode="straight",
        gravity=0.0, wind=0.0, objective=ObjectiveSpec(ObjectiveType.HIT_TARGET),
        reward=RewardSpec(), horizon=800, seed=0,
        agent_start=agent_start, agent_heading0_u=0, head_units=24, turn_step_u=1,
        move_speed=200.0, bullet_speed=900.0, agent_radius=11.0, chaser=chaser,
        dt=1.0 / 50.0, substeps=2,
    )


def _materialize_arena(spec: EnvSpec, hs: HeadingSpec, rng: random.Random) -> HeadingLevel:
    """Family 3: twin-stick. The agent must NAVIGATE around cover to get line-of-
    sight, TURN to aim, and FIRE. The cover wall BLOCKS the start->target LOS (with a
    navigable gap), so a fixed spin-and-fire from spawn can't win — it's non-trivial
    by construction. Optional capped chaser on a small arena."""
    W, H = 620.0, 460.0
    a = (60.0, H / 2.0)
    tw = th = {"small": 30.0, "medium": 40.0, "large": 54.0}.get(hs.target_size, 40.0)
    want_chase = hs.target_motion == "chase"
    if want_chase:                              # small arena keeps agent x chaser tractable
        W, H = 460.0, 360.0
        a = (55.0, H / 2.0)

    for _ in range(60):
        ty = rng.uniform(90, H - 90)
        target = Target(rect=Rect(W - 100, ty - th / 2, tw, th))
        gap_bottom = rng.random() < 0.5
        wx = rng.uniform(W * 0.42, W * 0.60)
        wall_h = H * 0.60
        wy = (H - wall_h) if gap_bottom else 0.0
        obstacles = (Rect(wx, wy, 26.0, wall_h),)
        if circle_blocked(a[0], a[1], 12.0, obstacles) or \
                circle_blocked(target.rect.cx, target.rect.cy, 6.0, obstacles):
            continue
        # non-trivial: the direct start->target line MUST be blocked (forces nav)
        if not seg_blocked(a[0], a[1], target.rect.cx, target.rect.cy, obstacles):
            continue
        chaser = None
        if want_chase:
            chaser = (W - 90.0, ty, 260.0, 120.0)   # (x0,y0,aggro,speed), <=1, slower than agent
        return _finalize(_arena_base(hs, W, H, a, target, obstacles, chaser), spec)

    # fallback: open arena, target angularly offset so fire-at-start still misses
    target = Target(rect=Rect(W - 100, H * 0.28, tw, th))
    return _finalize(_arena_base(hs, W, H, a, target, (), None), spec)


def materialize(spec: EnvSpec) -> HeadingLevel:
    rng = random.Random(spec.seed * 7919 + 17)
    hs = spec.generator.heading or HeadingSpec()
    if hs.world_plane == "topdown_loft":
        return _materialize_loft(spec, hs, rng)
    if hs.world_plane == "topdown_arena":
        return _materialize_arena(spec, hs, rng)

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

    moving = hs.target_motion == "patrol"
    rng.shuffle(candidates)
    for (ax, ay, cx, cy) in candidates:
        if moving:
            # oscillate horizontally around the (hittable) centre; a TIMED shot must
            # then exist across the phase, which find_hitting_shot verifies exactly
            # as the oracle would (t mod P fold). This is the on-thesis "lead the
            # target" demo — the fold discipline transferred to physics.
            band = rng.uniform(40.0, 90.0)
            x0 = max(tw, cx - band)
            x1 = min(world_w - tw, cx + band)
            period = rng.choice([56, 72, 88])
            target = Target(rect=Rect(cx - tw / 2, cy - th / 2, tw, th),
                            motion="patrol", x0=x0, x1=x1, period=period,
                            offset=rng.randint(0, period - 1))
            level = _base_level(hs, world_w, world_h, launcher, ground_y, target)
            if find_hitting_shot(level) is None:
                continue
            if _naive_wins_moving(level):
                continue
            return _finalize(level, spec)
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

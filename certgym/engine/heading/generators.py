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
    """The aims the engine's launch naive_policies reach: the default aim plus the
    FULL +-1..4 nudge ladder in each direction (matches HeadingEngine.naive_policies).
    A shipped level must NOT be won by any of these (for a STATIC target the fire time
    is irrelevant, so a fire_t=0 simulate_shot check is exact)."""
    ax0, ay0 = level.aim0
    axm, axM, aym, ayM = level.aim_bounds()

    def clamp(ax, ay):
        return (min(max(ax, axm), axM), min(max(ay, aym), ayM))

    aims = [clamp(ax0, ay0)]
    for dx, dy in ((0, -1), (0, 1), (1, 0), (-1, 0)):   # up, down, right, left
        for k in (1, 2, 3, 4):
            aims.append(clamp(ax0 + dx * k, ay0 + dy * k))
    return aims


def _naive_wins(level: HeadingLevel) -> bool:
    """Run the ACTUAL engine naive_policies on the level (mirrors the gate's
    degeneracy_naive exactly, incl. fire timing) — used where the fire time matters
    (a moving target). Zero divergence from what the gate would reject."""
    from ..types import Action  # noqa: F401  (imported for parity/clarity)
    from .engine import HeadingEngine
    cap = int(getattr(level, "horizon", 0) or 300)
    for _name, act in HeadingEngine.naive_policies():
        e = HeadingEngine.instantiate(level)
        obs = e.reset()
        for _ in range(cap):
            sr = e.step(act(obs))
            obs = sr.obs
            if sr.terminated:
                if sr.success:
                    return True
                break
            if sr.truncated:
                break
    return False


def _spawn_trivially_winnable(level) -> bool:
    """Ground-truth non-triviality guard for an arena: can the target be destroyed
    WITHOUT navigating — i.e. by turning to some heading from spawn, optionally
    waiting for a moving-target phase, and firing? Drives the real ArenaEngine over
    every (heading x fire-phase) so it exactly matches what a fixed spawn policy could
    do (and correctly accounts for a chaser catching you first). If yes, the level is
    trivial (a spin-and-fire would win) and must be rejected."""
    from ..types import Action
    from .arena import ArenaEngine
    P = level.mover_period_lcm()
    for h in range(level.head_units):
        for d in range(P):
            e = ArenaEngine(level)
            e.reset()
            e.heading_u = h                 # turning is free/in-place; test every facing
            dead = False
            for _ in range(d):              # wait out a moving-target phase, then fire
                if e.step(Action.WAIT).terminated:
                    dead = True
                    break
            if dead:
                continue
            sr = e.step(Action.FIRE)
            for _ in range(level.flight_cap + 2):
                if sr.terminated:
                    break
                sr = e.step(Action.WAIT)
            if e.is_success():
                return True
    return False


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
    want_chase = hs.chaser
    moving = hs.target_motion == "patrol"
    if want_chase or moving:                    # smaller arena keeps the extra state dim tractable
        W, H = 520.0, 380.0
        a = (55.0, H / 2.0)
        if moving:
            tw = th = max(tw, 38.0)             # a moving enemy needs a bit more tolerance

    for _ in range(80):
        ty = rng.uniform(90, H - 90)
        if moving:
            cx = W - 120.0                      # a horizontally patrolling enemy on the right
            band = rng.uniform(55.0, 95.0)
            period = rng.choice([40, 52, 64])
            target = Target(rect=Rect(cx - tw / 2, ty - th / 2, tw, th), motion="patrol",
                            x0=cx - band, x1=cx + band, period=period,
                            offset=rng.randint(0, period - 1))
        else:
            target = Target(rect=Rect(W - 100, ty - th / 2, tw, th))
        tc = target.rect_at(0)
        gap_bottom = rng.random() < 0.5
        wx = rng.uniform(W * 0.40, W * 0.58)
        wall_h = H * 0.58
        wy = (H - wall_h) if gap_bottom else 0.0
        obstacles = (Rect(wx, wy, 26.0, wall_h),)
        if circle_blocked(a[0], a[1], 12.0, obstacles) or \
                circle_blocked(tc.cx, tc.cy, 6.0, obstacles):
            continue
        # non-trivial: the direct start->target line MUST be blocked (forces nav)
        if not seg_blocked(a[0], a[1], tc.cx, tc.cy, obstacles):
            continue
        chaser = (W - 80.0, ty, 260.0, 120.0) if want_chase else None  # (x0,y0,aggro,speed), slower than agent
        lvl = _arena_base(hs, W, H, a, target, obstacles, chaser)
        # ground-truth teeth: reject if a fixed spawn spin-and-fire (any heading /
        # phase) already wins — seg_blocked only covers the direct center ray.
        if _spawn_trivially_winnable(lvl):
            continue
        return _finalize(lvl, spec)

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
            if _naive_wins(level):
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

"""Integration: the GENERATOR must materialize load-bearing mechanics, not
cosmetic ones. These pin the coherence fixes against the real mock generator.
"""
from __future__ import annotations

from certgym.checks.coherence import Verdict, audit_coherence
from certgym.config import RunConfig
from certgym.engine.compose import materialize
from certgym.engine.grid.engine import GridEngine
from certgym.generation.mock import mock_spec
from certgym.oracle.grid_bfs import GridBFSOracle
from certgym.oracle.result import OracleStatus
from certgym.requirements.extract import RequirementKind as RK

CFG = RunConfig()


def _solvable(level):
    eng = GridEngine.instantiate(level)
    eng.reset()
    return GridBFSOracle().solve(eng, CFG.budget).status != OracleStatus.UNSOLVABLE


def test_generated_box_env_box_is_load_bearing():
    cmd = "push the box out of the way to reach the exit"
    vs = [_verdict(cmd, s, RK.BOX_PUSH) for s in range(6)]
    n = sum(v is not None and v.verdict == Verdict.SATISFIED for v in vs)
    assert n >= 5, f"only {n}/6 boxes load-bearing: {[(v.verdict.value, v.detail) if v else None for v in vs]}"


def test_generated_staged_quest_stage_order_satisfied():
    cmd = "collect all the coins then reach the exit"
    vs = [_verdict(cmd, s, RK.STAGE_ORDER) for s in range(5)]
    assert all(v is not None and v.verdict == Verdict.SATISFIED for v in vs), \
        [(v.verdict.value, v.detail) if v else None for v in vs]


def test_generated_teleporter_env_is_load_bearing():
    cmd = "use the teleporter to reach the exit"
    vs = [_verdict(cmd, s, RK.TELEPORTER_USED) for s in range(8)]
    n = sum(v is not None and v.verdict == Verdict.SATISFIED for v in vs)
    assert n >= 5, f"only {n}/8 teleporters load-bearing: {[(v.verdict.value) if v else None for v in vs]}"


def _corridor(W, H=3):
    return tuple((x, y) for x in range(W) for y in range(H) if y != 1 or x in (0, W - 1))


def test_terrain_ablation_is_tick_based_not_wall_based():
    """Terrain (ice/mud) load-bearing is tested by ABLATING the tile to normal FLOOR
    and comparing TICKS-to-win — the *behaviour* (slide/slow), not mere presence.
    A straight ice slide saves ticks; a forced mud crossing costs ticks."""
    from certgym.dsl.schema import Level, ObjectiveSpec, ObjectiveType

    # ICE: slide across 3 cells in one action vs 3 walked ticks => fewer ticks with ice.
    ice_lvl = Level(width=8, height=3, agent_start=(1, 1), walls=_corridor(8), goal=(6, 1),
                    ice=((2, 1), (3, 1), (4, 1)),
                    objective=ObjectiveSpec(ObjectiveType.REACH_GOAL), horizon=50)
    iv = next(v for v in audit_coherence("slide across the ice to the exit", ice_lvl,
                                         GridEngine, GridBFSOracle(), CFG.budget).verdicts
              if v.kind == RK.ICE_PRESENT)
    assert iv.verdict == Verdict.SATISFIED and "ticks-to-win" in iv.detail, iv

    # MUD: each tile costs 2 ticks => a forced mud crossing costs ticks.
    mud_lvl = Level(width=6, height=3, agent_start=(1, 1), walls=_corridor(6), goal=(4, 1),
                    mud=((2, 1), (3, 1)),
                    objective=ObjectiveSpec(ObjectiveType.REACH_GOAL), horizon=50)
    mv = next(v for v in audit_coherence("wade through the mud to the exit", mud_lvl,
                                         GridEngine, GridBFSOracle(), CFG.budget).verdicts
              if v.kind == RK.MUD_PRESENT)
    assert mv.verdict == Verdict.SATISFIED and "ticks-to-win" in mv.detail, mv


def test_generated_mud_env_is_load_bearing():
    cmd = "slog through the muddy swamp to reach the exit"
    vs = [_verdict(cmd, s, RK.MUD_PRESENT) for s in range(6)]
    n = sum(v is not None and v.verdict == Verdict.SATISFIED for v in vs)
    assert n >= 5, f"only {n}/6 mud crossings load-bearing: {[(v.verdict.value) if v else None for v in vs]}"


def test_generated_ice_env_is_load_bearing():
    cmd = "cross the icy frozen maze to the exit"
    vs = [_verdict(cmd, s, RK.ICE_PRESENT) for s in range(6)]
    n = sum(v is not None and v.verdict == Verdict.SATISFIED for v in vs)
    assert n >= 4, f"only {n}/6 ice slides load-bearing: {[(v.verdict.value) if v else None for v in vs]}"


def test_patrol_is_a_real_corridor_pace():
    # the guard should pace a real corridor (>=4 distinct cells, 2 directions), not
    # a 2-cell wiggle you walk right past.
    cmd = "navigate the corridors avoiding the patrolling guards to the exit"
    maxlen = 0
    for s in range(10):
        lv = materialize(mock_spec(cmd, seed=s))
        for e in lv.enemies:
            if not e.is_chase:
                maxlen = max(maxlen, len(set(e.path)))
    assert maxlen >= 4, f"patrols still too short (max distinct cells {maxlen})"


def test_generated_hazard_env_forces_a_detour():
    cmd = "dodge the deadly lava between you and the exit"
    vs = [_verdict(cmd, s, RK.HAZARD_PRESENT) for s in range(8)]
    n = sum(v is not None and v.verdict == Verdict.SATISFIED for v in vs)
    assert n >= 5, f"only {n}/8 hazards force a detour: {[(v.verdict.value, v.detail) if v else None for v in vs]}"


def test_hazard_detour_stays_solvable():
    cmd = "dodge the deadly lava between you and the exit"
    bad = [s for s in range(16) if not _solvable(materialize(mock_spec(cmd, seed=s)))]
    assert not bad, f"hazard detour stranded the solution on seeds {bad}"


def test_box_gate_plus_hazard_stays_solvable():
    cmd = "push the box aside and dodge the lava to reach the exit"
    bad = [s for s in range(12) if not _solvable(materialize(mock_spec(cmd, seed=s)))]
    assert not bad, f"box gate + hazard stranded the solution on seeds {bad}"


def test_carve_never_strands_the_key_behind_hazards():
    # regression: the chokepoint carve + later off-spine hazards/boxes could seal
    # the key into a pocket -> UNSOLVABLE. The key's access path is reserved, so
    # single-gate envs never strand; a rare multi-gate+hazard combo can over-
    # constrain, which certify's complete oracle backstops (reject -> repair re-
    # rolls) so it never SHIPS. Assert the stranding rate stays very low.
    cmd = "grab the key, avoid the lava, unlock the door, reach the exit"
    bad = [s for s in range(24) if not _solvable(materialize(mock_spec(cmd, seed=s)))]
    assert len(bad) <= 1, f"carve stranded too often: seeds {bad} (oracle backstops, but should be rare)"


def _coherent_key(cmd, seed):
    return _verdict(cmd, seed, RK.KEY_GATES_DOOR)


def _verdict(cmd, seed, kind):
    level = materialize(mock_spec(cmd, seed=seed))
    report = audit_coherence(cmd, level, GridEngine, GridBFSOracle(), CFG.budget)
    return report.verdict_for(kind)


def test_generated_key_env_key_is_load_bearing():
    cmd = "find the key to unlock the door to the exit"
    verdicts = [_coherent_key(cmd, s) for s in range(6)]
    n_satisfied = sum(v is not None and v.verdict == Verdict.SATISFIED for v in verdicts)
    # after the fix the key must be load-bearing across seeds (was 0/6 before)
    assert n_satisfied >= 5, f"only {n_satisfied}/6 seeds have a load-bearing key: " \
        f"{[(v.verdict.value, v.detail) for v in verdicts]}"


# --- new semantic mechanics: door-is-win / box-plate / turret-free chase / patrol --- #
def test_generated_open_door_key_is_load_bearing():
    # door-is-win (no goal tile): the key must gate the door (remove it => unsolvable).
    cmd = "grab the key and unlock the door"
    vs = [_verdict(cmd, s, RK.KEY_GATES_DOOR) for s in range(4)]
    assert all(v is not None and v.verdict == Verdict.SATISFIED for v in vs), \
        [(v.verdict.value, v.detail) if v else None for v in vs]


def test_generated_box_plate_is_load_bearing():
    cmd = "shove the crate onto the plate"
    vs = [_verdict(cmd, s, RK.BOX_PUSH) for s in range(4)]
    assert all(v is not None and v.verdict == Verdict.SATISFIED for v in vs), \
        [(v.verdict.value, v.detail) if v else None for v in vs]


def test_generated_chase_ships_load_bearing_in_open_layout():
    # self-verified chaser: at least one of seeds 0-3 ships with a load-bearing chaser
    # (shipping through the coherence gate PROVES CHASE_ENEMY is SATISFIED).
    import dataclasses

    from certgym.generation.repair import generate_and_certify
    cfg = dataclasses.replace(RunConfig(), offline=True)
    cmd = "a robber hunts you across the open field to the exit"
    shipped = []
    for s in range(4):
        r = generate_and_certify(cmd, cfg, seed=s)
        if r.shipped:
            v = r.cert.coherence.verdict_for(RK.CHASE_ENEMY)
            shipped.append((s, v.verdict.value if v else None))
    assert any(v == Verdict.SATISFIED.value for _, v in shipped), \
        f"no seed shipped a load-bearing chaser: {shipped}"


def test_generated_patrol_paces_in_front_of_a_pickup():
    # a load-bearing patrol should guard real content (a coin), not the bare midpoint.
    import dataclasses

    from certgym.generation.repair import generate_and_certify
    cfg = dataclasses.replace(RunConfig(), offline=True)
    cmd = "a guard paces in front of the coin, then reach the exit"
    ok = False
    for s in range(6):
        r = generate_and_certify(cmd, cfg, seed=s)
        if not r.shipped:
            continue
        pk = set(r.level.pickups)
        for e in r.level.enemies:
            if e.is_chase or not pk:
                continue
            if any(min(abs(c[0] - p[0]) + abs(c[1] - p[1]) for p in pk) <= 1 for c in e.path):
                ok = True
    assert ok, "no shipped patrol paced adjacent a pickup"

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

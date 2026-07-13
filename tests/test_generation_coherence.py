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


def test_carve_never_strands_the_key_behind_hazards():
    # regression: the chokepoint carve + later off-spine hazards/boxes could seal
    # the key into a pocket -> UNSOLVABLE. The key's access path must be reserved.
    cmd = "grab the key, avoid the lava, unlock the door, reach the exit"
    bad = [s for s in range(16) if not _solvable(materialize(mock_spec(cmd, seed=s)))]
    assert not bad, f"carve stranded the solution on seeds {bad}"


def _coherent_key(cmd, seed):
    level = materialize(mock_spec(cmd, seed=seed))
    report = audit_coherence(cmd, level, GridEngine, GridBFSOracle(), CFG.budget)
    return report.verdict_for(RK.KEY_GATES_DOOR)


def test_generated_key_env_key_is_load_bearing():
    cmd = "find the key to unlock the door to the exit"
    verdicts = [_coherent_key(cmd, s) for s in range(6)]
    n_satisfied = sum(v is not None and v.verdict == Verdict.SATISFIED for v in verdicts)
    # after the fix the key must be load-bearing across seeds (was 0/6 before)
    assert n_satisfied >= 5, f"only {n_satisfied}/6 seeds have a load-bearing key: " \
        f"{[(v.verdict.value, v.detail) for v in verdicts]}"

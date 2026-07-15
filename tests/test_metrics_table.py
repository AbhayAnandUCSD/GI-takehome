"""The metrics report — `agent_stats` is optional and MUST stay optional.

`render_markdown`'s signature has always advertised `agent_stats: Optional[...] = None`,
but the agent table dereferenced it unconditionally. `run_batch` is the only caller and
always passes None (freeform ships no built-in policy), so `--batch` — a command the
README tells you to run — raised AttributeError 100% of the time. Nothing covered
run_batch, so it went unnoticed. These tests pin the contract the signature promises.
"""
from __future__ import annotations

from certgym.metrics.funnel import STAGE_ORDER, FunnelStats
from certgym.metrics.table import render_markdown


def _funnel(total: int = 2, shipped: int = 1) -> FunnelStats:
    return FunnelStats(
        total=total,
        reached={s: total for s in STAGE_ORDER},
        passed={s: shipped for s in STAGE_ORDER},
        shipped=shipped,
        rates={"ship_rate": shipped / total, "solvable_rate": 1.0},
        reject_by_stage={},
    )


def test_no_agent_stats_renders_and_omits_the_section():
    md = render_markdown(_funnel(), cov={}, dist={}, agent_stats=None)
    assert "## Agent" not in md
    assert "## Funnel" in md          # the rest of the report is unaffected
    assert "## Diversity" in md


def test_agent_stats_renders_the_section():
    md = render_markdown(_funnel(), cov={}, dist={},
                         agent_stats={"attempted": 8, "solved": 7, "rate": 0.875})
    assert "## Agent" in md
    assert "| 8 | 7 | 87.5% |" in md


def test_empty_agent_stats_omits_the_section():
    # An empty dict means "no policy ran", not "a policy ran and scored zero" —
    # rendering 0/0 would read as a failed agent rather than an absent one.
    md = render_markdown(_funnel(), cov={}, dist={}, agent_stats={})
    assert "## Agent" not in md


def test_run_batch_call_shape():
    # The exact call run_batch.py makes. This is the regression that broke `--batch`.
    md = render_markdown(_funnel(), cov={}, dist={}, agent_stats=None,
                         repair={"lift": 0.1, "first_try_rate": 0.8, "final_rate": 0.9},
                         title="Certification Metrics")
    assert "repair lift 10.0%" in md

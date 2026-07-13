"""The LLM cost meter — the hard-cap guardrail."""
from __future__ import annotations

from certgym.generation import usage


class _U:
    def __init__(self, p, c):
        self.prompt_tokens, self.completion_tokens = p, c


def test_cost_accumulates_by_model_prefix():
    usage.reset()
    usage.record("gpt-4.1-mini", _U(1_000_000, 1_000_000))  # 0.40 + 1.60 = 2.00
    assert abs(usage.cost() - 2.00) < 1e-6
    usage.record("gpt-5.2-2025-12-11", _U(1_000_000, 0))     # gpt-5 prefix: 1.25
    assert abs(usage.cost() - (2.00 + 1.25)) < 1e-6
    usage.reset()


def test_over_and_snapshot():
    usage.reset()
    usage.record("gpt-4.1", _U(1_000_000, 0))  # 2.00
    assert usage.over(1.0) is True
    assert usage.over(5.0) is False
    snap = usage.snapshot()
    assert snap["total_cost"] == 2.0 and snap["total_calls"] == 1
    usage.reset()


def test_none_usage_is_ignored():
    usage.reset()
    usage.record("gpt-4.1", None)
    assert usage.cost() == 0.0
    usage.reset()

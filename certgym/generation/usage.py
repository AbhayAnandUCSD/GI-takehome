"""Process-wide LLM token/cost meter — the guardrail for a hard spend cap.

`llm_client` records every call's usage here; the sweep reads `cost()` to stop
before a budget ceiling. Prices are USD per 1M tokens (input, output); update as
needed. Unknown models fall back to a conservative estimate so we never *under*-
count spend.
"""
from __future__ import annotations

from threading import Lock

# USD per 1M tokens: (input, output). Longest matching prefix wins.
_PRICING = {
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5-pro": (15.00, 120.00),
    "gpt-5": (1.25, 10.00),      # covers gpt-5, gpt-5.1, gpt-5.2, ... via prefix
    "o1": (15.00, 60.00),
    "o3": (2.00, 8.00),
    "o4-mini": (1.10, 4.40),
}
_DEFAULT = (2.00, 8.00)  # conservative if unknown

_LOCK = Lock()
_totals = {}  # model -> {"in": int, "out": int, "calls": int}


def _price(model: str):
    for k in sorted(_PRICING, key=len, reverse=True):
        if model.startswith(k):
            return _PRICING[k]
    return _DEFAULT


def record(model: str, usage) -> None:
    if usage is None:
        return
    pt = int(getattr(usage, "prompt_tokens", 0) or 0)
    ct = int(getattr(usage, "completion_tokens", 0) or 0)
    with _LOCK:
        d = _totals.setdefault(model, {"in": 0, "out": 0, "calls": 0})
        d["in"] += pt
        d["out"] += ct
        d["calls"] += 1


def _cost_one(model: str, d: dict) -> float:
    pin, pout = _price(model)
    return d["in"] / 1e6 * pin + d["out"] / 1e6 * pout


def cost() -> float:
    with _LOCK:
        return sum(_cost_one(m, d) for m, d in _totals.items())


def over(limit: float) -> bool:
    return cost() >= limit


def snapshot() -> dict:
    with _LOCK:
        per = {m: {**d, "cost": round(_cost_one(m, d), 4)} for m, d in _totals.items()}
    per["total_cost"] = round(cost(), 4)
    per["total_calls"] = sum(d["calls"] for m, d in _totals.items() if isinstance(d, dict) and "calls" in d)
    return per


def reset() -> None:
    with _LOCK:
        _totals.clear()

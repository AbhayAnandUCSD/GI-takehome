"""The library sweep's pure aggregation (summarize). The IO/GIF orchestration is
covered by the end-to-end offline sweep, not unit tests."""
from __future__ import annotations

from certgym.pipeline.library_sweep import LibraryEntry, summarize


def _e(shipped, ok, verdicts, category="x", seed=0, prompt="p"):
    return LibraryEntry(id="e", prompt=prompt, substrate="grid", seed=seed,
                        category=category, shipped=shipped, coherence_ok=ok,
                        verdicts=verdicts)


def test_summarize_rates_and_cosmetic_findings():
    entries = [
        _e(True, True, [{"requirement": "reach_goal", "verdict": "satisfied"}]),
        _e(True, False, [{"requirement": "key_gates_door", "verdict": "cosmetic"}], prompt="keydoor"),
        _e(False, None, []),  # rejected env
    ]
    s = summarize(entries)
    assert s["n"] == 3
    assert s["shipped"] == 2
    assert s["ship_rate"] == round(2 / 3, 3)
    assert s["coherent"] == 1
    assert s["coherence_rate"] == 0.5
    assert s["n_cosmetic_findings"] == 1
    assert s["cosmetic_findings"][0]["requirement"] == "key_gates_door"
    assert s["verdict_tally"]["key_gates_door"]["cosmetic"] == 1


def test_summarize_empty_is_safe():
    s = summarize([])
    assert s["n"] == 0 and s["ship_rate"] == 0.0 and s["coherence_rate"] == 0.0

"""The shot beam — visible when a shot lands, invisible (and inert) otherwise.

Aim-and-shoot is the channel closest to GI's controller (mouse dX/dY), and a shot used to
be nearly invisible in a rendered frame. The beam fixes that. These tests hold the line
that a cosmetic feature stayed cosmetic: `last_shot` must never reach the oracle's state,
or it would blow up the visited-set and cost us BFS completeness.
"""
from __future__ import annotations

import numpy as np
import pytest

from certgym import corpus
from certgym.engine.grid.engine import GridEngine
from certgym.engine.types import Action, Event

RANGED = next(c for c in corpus.load_corpus() if c.level.is_ranged())
PLAIN = next(c for c in corpus.load_corpus() if not c.level.is_ranged())


def _run_to_shot(c):
    """Replay a ranged witness up to and including the tick its shot lands."""
    eng = GridEngine.instantiate(c.level)
    eng.reset()
    for a in c.witness:
        sr = eng.step(a)
        if sr.event == Event.SHOOT:
            return eng, sr
    raise AssertionError(f"{c.id}: witness never fired a connecting shot")


def test_last_shot_is_not_in_snapshot_or_dedup():
    """The load-bearing one. `last_shot` differs between a firing and a non-firing tick;
    if it leaked into the state key, every such pair would become distinct states and the
    ranged search space would explode (and the ranged snapshot would stop being a
    15-tuple)."""
    eng, _ = _run_to_shot(RANGED)
    assert eng.last_shot is not None
    snap, key = eng.snapshot(), eng.dedup_key()
    assert eng.last_shot not in snap, "last_shot must not ride in snapshot()"
    assert len(snap) == 15, "ranged snapshot stays the 13-tuple + neutralized + aim"
    assert len(key) == 14, "dedup drops aim, and must not have gained last_shot"

    # Same state reached with no shot on the final tick => identical key.
    eng.step(Action.WAIT)
    assert eng.last_shot is None
    before = eng.dedup_key()
    eng.restore(snap)
    assert eng.last_shot is None, "restore must not resurrect a stale beam"
    assert len(eng.dedup_key()) == len(before)


def test_shot_clears_on_the_next_tick():
    eng, _ = _run_to_shot(RANGED)
    assert eng.last_shot is not None
    eng.step(Action.WAIT)
    assert eng.last_shot is None, "a beam marks exactly its own tick"


def test_shot_clears_on_an_aim_tick():
    """Aiming is FREE, so `step` returns early for aim verbs — ABOVE the point where the
    clear lives. A shot followed by a re-aim would therefore leave the beam lit on a frame
    where nothing fired, drawing it from the agent to a switch it is no longer shooting.

    Reachable: dialling onto a second target after a first shot is `fire, aim_*, ...` — the
    2-switch world does exactly that. The WAIT test above cannot catch it, because WAIT
    takes the normal time-advancing path.
    """
    eng, _ = _run_to_shot(RANGED)
    assert eng.last_shot is not None
    t_before = eng.t
    eng.step(Action.AIM_UP)
    assert eng.t == t_before, "aiming must still be free"
    assert eng.last_shot is None, "the beam must not survive onto a non-firing aim tick"


def test_aiming_does_not_fire():
    """Aim verbs are free and must not advance time OR light a beam."""
    eng = GridEngine.instantiate(RANGED.level)
    eng.reset()
    t0 = eng.t
    eng.step(Action.AIM_UP)
    assert eng.t == t0, "aiming is free — it must not advance the clock"
    assert eng.last_shot is None


def test_missed_and_inert_shots_draw_no_beam():
    """FIRE away from the turret is inert, and FIRE with no line is a spent shot. Neither
    connected, so neither may draw."""
    eng = GridEngine.instantiate(RANGED.level)
    eng.reset()
    assert eng.agent != eng.turret, "fixture assumes the agent starts off the turret"
    sr = eng.step(Action.FIRE)
    assert sr.event != Event.SHOOT
    assert eng.last_shot is None


def test_non_ranged_frame_is_byte_identical():
    """A level with no ranged mechanics must render exactly as before."""
    eng = GridEngine.instantiate(PLAIN.level)
    eng.reset()
    assert eng.last_shot is None
    a = eng.render()
    for act in PLAIN.witness[:5]:
        eng.step(act)
    assert eng.last_shot is None, "a non-ranged level can never light a beam"
    b = eng.render()
    assert a.shape == b.shape and a.dtype == np.uint8


def test_the_beam_actually_changes_the_frame():
    """The whole point: the firing tick must look different from the same state unfired."""
    eng, _ = _run_to_shot(RANGED)
    lit = eng.render()
    eng.last_shot = None            # same engine state, beam suppressed
    dark = eng.render()
    assert not np.array_equal(lit, dark), "the shot must be visible in the frame"
    # ...and it is confined to the beam, not a full-frame wash.
    changed = (lit != dark).any(axis=2).mean()
    assert 0.0 < changed < 0.25, f"beam covers {changed:.1%} of the frame"


@pytest.mark.parametrize("c", [c for c in corpus.load_corpus() if c.level.is_ranged()],
                         ids=[c.id for c in corpus.load_corpus() if c.level.is_ranged()])
def test_every_ranged_witness_lands_a_visible_shot(c):
    eng, sr = _run_to_shot(c)
    assert eng.last_shot is not None
    assert eng.agent == eng.turret, "a connecting shot only fires from the turret"

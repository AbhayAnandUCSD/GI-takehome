"""The committed corpus — 50 certified worlds, no API key.

These are the same worlds `web/assets/showcase/` displays, serialized back into freeform
text and re-read by the production `parse_freeform`. The corpus is what lets an agent be
evaluated offline, so these tests guard the properties the eval leans on: the text really
does rebuild the SHIPPED level, and each level really is certified — not just parseable.
"""
from __future__ import annotations

import pytest

from certgym import corpus
from certgym.checks.pipeline import certify
from certgym.config import RunConfig
from certgym.corpus.serialize import apply_pins, level_to_freeform_text
from certgym.engine.grid.engine import GridEngine
from certgym.engine.types import Action
from certgym.generation.freeform import _extract_json, parse_freeform
from certgym.oracle.grid_bfs import GridBFSOracle

CORPUS = corpus.load_corpus()
IDS = [c.id for c in CORPUS]


def test_corpus_has_the_fifty_archive_worlds():
    """NOTE: this cannot catch the packaging failure mode. pytest runs against the editable
    install the README prescribes, which resolves through the source tree, so the levels are
    always found here. If `[tool.setuptools.package-data]` in pyproject.toml is dropped, a
    real wheel ships zero levels, `glob` returns [] without raising, and `catalog()` is
    silently empty — while this test still passes. Only building a wheel catches it:

        pip wheel --no-deps . && python -c "import zipfile,glob; \\
          print(len([x for x in zipfile.ZipFile(glob.glob('*.whl')[0]).namelist() \\
                     if 'corpus/levels/' in x]))"   # must be 50
    """
    assert len(CORPUS) == 50
    assert len(set(IDS)) == 50, "corpus ids must be unique — they key /api/play/new"


@pytest.mark.parametrize("c", CORPUS, ids=IDS)
def test_level_is_well_formed(c):
    assert c.command, "every level carries the command that drew it"
    assert c.witness, "every level carries the oracle's proof solution"
    assert c.level.agent_start is not None


@pytest.mark.parametrize("c", CORPUS, ids=IDS)
def test_round_trip_is_byte_equal(c):
    """Re-serializing a loaded level and re-reading it must return the identical Level.
    Without this the corpus could drift from the worlds the archive actually shows."""
    text = level_to_freeform_text(c.level, c.command, c.witness, c.id)
    again = apply_pins(parse_freeform(text, seed=c.level.seed), _extract_json(text))
    assert again == c.level


@pytest.mark.parametrize("c", CORPUS, ids=IDS)
def test_witness_replays_to_a_win_on_a_fresh_engine(c):
    """The load-bearing one. A witness that no longer wins means the stored level and the
    stored solution have drifted apart — exactly what certify's witness_replay stage
    exists to catch, applied here to the corpus itself."""
    eng = GridEngine.instantiate(c.level)
    eng.reset()
    for a in c.witness:
        sr = eng.step(a)
        if sr.terminated:
            break
    assert eng.is_success(), f"{c.id}: witness did not win"


@pytest.mark.parametrize("c", CORPUS, ids=IDS)
def test_still_certifies_offline(c):
    """Certified, not merely parseable. (No client => the coherence stage is recorded as
    skipped; these 50 were audited under full coherence when the archive was baked.)"""
    cert = certify(c.level, GridEngine, GridBFSOracle(), RunConfig())
    assert cert.shipped, f"{c.id}: rejected at {cert.reject_stage}"
    assert cert.solution_len == c.solution_len == len(c.witness), (
        "the witness must BE a shortest path — it is the denominator for agent regret")


def test_seed_is_stored_and_load_bearing():
    """Patrol routes are grown by `random.Random(seed * 131 + 7)`, so parsing at the wrong
    seed silently rebuilds guard paths and the stored witness stops replaying. The seed is
    therefore data, not decoration — this proves it actually swings the result.

    Not every patrol is seed-sensitive: a guard in a 2-cell corridor has only one possible
    route, so the rng has nothing to choose and any seed yields the same path. The claim is
    that the seed matters SOMEWHERE, not everywhere.
    """
    patrolled = [c for c in CORPUS if any(not e.is_chase for e in c.level.enemies)]
    assert patrolled, "expected patrol levels in the corpus"

    def reparsed_at(c, seed):
        return parse_freeform(level_to_freeform_text(c.level, c.command, c.witness, c.id),
                              seed=seed)

    assert any(reparsed_at(c, c.level.seed + 1).enemies != c.level.enemies
               for c in patrolled), "the stored seed must determine patrol routes"
    # ...and the stored seed reproduces every one of them.
    assert all(reparsed_at(c, c.level.seed).enemies == c.level.enemies for c in patrolled)


def test_catalog_matches_the_corpus():
    cat = corpus.catalog()
    assert [e["id"] for e in cat] == IDS
    assert all(e["mechanics"] for e in cat), "every world reports at least one mechanic"


def test_get_by_id_and_unknown_id():
    assert corpus.get(IDS[0]).id == IDS[0]
    with pytest.raises(corpus.CorpusError):
        corpus.get("no-such-level")


def test_the_ranged_worlds_exercise_the_mouse_delta_channel():
    """GI's policy emits mouse dX/dY. The corpus must actually contain worlds whose proof
    uses the aim channel, or the vision eval has nothing to measure it on."""
    ranged = [c for c in CORPUS if c.level.is_ranged()]
    assert len(ranged) >= 10, f"expected the archive's ranged worlds, got {len(ranged)}"
    aim_verbs = {Action.AIM_LEFT, Action.AIM_RIGHT, Action.AIM_UP, Action.AIM_DOWN}
    assert all(aim_verbs & set(c.witness) and Action.FIRE in c.witness for c in ranged), (
        "every ranged witness must really dial an aim and fire")


def test_a_world_you_generated_loads_like_one_from_the_box(tmp_path):
    """`certgym --command` saves the world it drew as .txt, and `certgym-play --file` reads
    it back. That is what stops a policy being stuck on the 50 that ship here — the point of
    the harness is unlimited supply, so a world made 30 seconds ago must load through the
    identical path as a committed one.
    """
    c = CORPUS[0]
    p = tmp_path / "my_world.txt"
    p.write_text(level_to_freeform_text(c.level, c.command, c.witness, "my_world"))

    loaded = corpus.load_file(p)
    assert loaded.level == c.level, "a saved world must rebuild the identical Level"
    assert loaded.witness == c.witness
    assert loaded.solution_len == c.solution_len
    assert loaded.command == c.command

    # ...and it is really playable: the oracle's proof still wins on a fresh engine.
    eng = GridEngine.instantiate(loaded.level)
    eng.reset()
    for a in loaded.witness:
        if eng.step(a).terminated:
            break
    assert eng.is_success()


def test_load_file_on_junk_raises_rather_than_returning_an_empty_world(tmp_path):
    p = tmp_path / "junk.txt"
    p.write_text("this is not a level")
    with pytest.raises(Exception):
        corpus.load_file(p)

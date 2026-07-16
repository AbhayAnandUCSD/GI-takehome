"""The training artifact (`--frames` / `--rm-bridge`) and the policy plug-in socket.

Both are the surfaces a consumer touches FIRST — the README's own copy-paste example loads
a policy by `module:Class`, and the RM-bridge tuples are the code-truth -> pixel labels the
whole reward-model pitch rests on. Neither had a test, and each shipped a bug that only
showed up off the happy path: the loader could not import the README's own `mypolicy.py`,
and a re-run left orphan frames referenced by no tuple.

No API key: every test drives a committed corpus world and its proven witness.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from certgym import corpus
from certgym.engine.grid.engine import GridEngine
from certgym.pipeline.run_batch import rm_bridge_dir, save_rm_bridge
from certgym.play_cli import _load_policy

WORLD = corpus.load_corpus()[0]


@pytest.fixture
def isolated_import(monkeypatch):
    """`_load_policy` mutates the PROCESS's sys.path, by design — that is the fix.

    Keep the blast radius inside one test: swap sys.path for a copy monkeypatch restores,
    and drop whatever got imported, so no later test in the suite can see a leftover cwd
    entry or a cached throwaway module and pass (or fail) because of it.
    """
    monkeypatch.setattr(sys, "path", list(sys.path))
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        sys.modules.pop(name, None)


# --------------------------------------------------------------------------- #
# the plug-in socket
# --------------------------------------------------------------------------- #
def test_load_policy_finds_a_module_in_the_invocation_cwd(tmp_path, monkeypatch, isolated_import):
    """The README's headline example, byte-for-byte.

    A console script's sys.path[0] is the bin dir, never the cwd, so `mypolicy:MyPolicy`
    raised ModuleNotFoundError for anyone who followed the README literally — the one
    command a consumer is most likely to run first.
    """
    (tmp_path / "mypolicy.py").write_text(
        "class MyPolicy:\n"
        "    def act(self, obs, frame):\n"
        '        return "up"\n'
    )
    monkeypatch.chdir(tmp_path)   # deliberately NOT syspath_prepend — that would fake the fix

    policy = _load_policy("mypolicy:MyPolicy")

    assert policy.act({}, None) == "up"


def test_load_policy_appends_cwd_so_it_cannot_shadow_an_installed_package(
        tmp_path, monkeypatch, isolated_import):
    """cwd goes on the END of sys.path — asserted on sys.path itself, deliberately.

    The obvious version of this test (drop a `json.py` in cwd, import json, check it wasn't
    hijacked) is VACUOUS: pytest has already imported json, so the sys.modules cache answers
    and sys.path is never consulted — it passes just as happily with `insert(0, cwd)`, the
    exact bug it looks like it pins. Assert the ordering directly instead: cwd must be
    searched AFTER the stdlib, or a stray PIL.py/json.py in someone's working directory
    becomes the real one for the rest of the process (and --gif breaks).
    """
    (tmp_path / "p.py").write_text("class P:\n    def act(self, obs):\n        return 'wait'\n")
    monkeypatch.chdir(tmp_path)

    _load_policy("p:P")

    cwd = os.getcwd()
    assert sys.path[-1] == cwd, "cwd must be APPENDED (searched last), never prepended"
    stdlib = os.path.dirname(os.__file__)
    if stdlib in sys.path:      # belt and braces: the ordering, stated as the property
        assert sys.path.index(cwd) > sys.path.index(stdlib)


def test_load_policy_rejects_a_malformed_spec():
    with pytest.raises(ValueError):
        _load_policy("no-colon-here")


# --------------------------------------------------------------------------- #
# where the tuples land
# --------------------------------------------------------------------------- #
def test_rm_bridge_dirs_are_unique_per_env_even_when_the_command_is_shared(tmp_path):
    """`--seeds N` gives N envs per command, so the dir cannot key on the command alone.

    It used to: all N seeds collapsed onto one path and overwrote each other, so
    `--rm-bridge 20` silently produced far fewer than twenty datasets.
    """
    same = [rm_bridge_dir(tmp_path, i, "a twisty maze to the exit") for i in range(5)]

    assert len(set(same)) == 5, "seeds of one command must not share a directory"
    assert all(d.parent == tmp_path / "rm_bridge" for d in same)
    assert same[0].name.endswith("_a-twisty-maze-to-the-exit"), "the slug stays readable"


def test_rm_bridge_dir_slug_cannot_escape_the_output_tree():
    """The command is LLM-authored text used as a path component."""
    d = rm_bridge_dir(Path("/out"), 0, "../../etc/passwd")

    assert ".." not in d.parts
    assert d.parent == Path("/out/rm_bridge")


# --------------------------------------------------------------------------- #
# the training artifact
# --------------------------------------------------------------------------- #
def _dump(tmp_path, witness=None):
    ok = save_rm_bridge(GridEngine, WORLD.level, list(witness or WORLD.witness),
                        WORLD.command, tmp_path, progress=lambda _m: None)
    assert ok, "save_rm_bridge must succeed on a certified corpus world + its witness"
    return json.loads((tmp_path / "tuples.json").read_text())


def test_rm_bridge_writes_every_field_the_readme_promises(tmp_path):
    """(frame, state, event, action, reward) per step — the README's exact five."""
    data = _dump(tmp_path)

    assert data["command"] == WORLD.command
    for row in data["steps"]:
        assert set(row) >= {"t", "frame", "state", "event", "action",
                            "reward_sparse", "reward_dense_logged"}
        assert (tmp_path / row["frame"]).exists(), "every frame ref must resolve on disk"


def test_rm_bridge_row_count_is_witness_plus_the_reset_frame(tmp_path):
    data = _dump(tmp_path)

    assert len(data["steps"]) == len(WORLD.witness) + 1
    assert data["steps"][0]["event"] == "reset"
    assert data["steps"][0]["action"] is None


def test_rm_bridge_reward_is_sparse_and_fires_once_on_the_win(tmp_path):
    """The isolation invariant: sparse is the label, dense is logged-only."""
    data = _dump(tmp_path)
    sparse = [r["reward_sparse"] for r in data["steps"]]

    assert sum(1 for r in sparse if r) == 1, "sparse reward must fire exactly once"
    assert sparse[-1] > 0 and data["steps"][-1]["event"] == "win"
    assert "NOT an optimization target" in data["note"]


def test_rm_bridge_rerun_leaves_no_orphan_frames(tmp_path):
    """A shorter run into a dir a longer one used must not inherit its tail.

    We only overwrite f000..fNNN, so without a wipe the leftovers stayed on disk — frames
    belonging to no tuple, and a PNG count that disagreed with tuples.json. That is silently
    corrupt training data, which is worse than a crash.
    """
    _dump(tmp_path)                                    # full witness
    short = _dump(tmp_path, witness=WORLD.witness[:3])  # ...then a shorter one, same dir

    on_disk = sorted(p.name for p in (tmp_path / "frames").glob("*.png"))
    assert len(on_disk) == len(short["steps"]) == 4
    assert on_disk == ["f000.png", "f001.png", "f002.png", "f003.png"]

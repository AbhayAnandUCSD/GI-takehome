#!/usr/bin/env python
"""Bake `certgym/corpus/levels/` from the 50 committed archive worlds. DEV-ONLY.

Reads the gitignored pool (`outputs/freeform_batch/shipped.pkl`) that `build_showcase.py`
baked the archive from, and writes each of the 50 worlds out as freeform text. After this
runs, the .txt files are the durable artifact and nobody needs the pickle again — which is
the entire point: the pool is untracked, schema-brittle across `Level` edits, and a pickle
is an arbitrary-code-execution surface. Text in git is none of those things.

The join is on `prompt` == the pool's `command`. That is the only durable link
`build_showcase.py` leaves behind, and it is exact: the pool's 135 commands are unique, so
all 50 cards resolve to exactly one record each.

Nothing ships unproven. Every level must round-trip to a byte-equal `Level`, replay its
witness to a win on a fresh engine, and clear the offline gate — or this aborts rather
than write a corpus that only looks right.

    python scripts/build_corpus.py

Note: the offline certify here SKIPS the coherence stage (it needs a client to read the
command). These 50 were audited under full coherence at bake time — that is what the
archive rebake commit means — so this is a re-verification gap, not an unchecked corpus.
"""

from __future__ import annotations

import json
import pickle
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from certgym.checks.pipeline import certify                      # noqa: E402
from certgym.config import RunConfig                             # noqa: E402
from certgym.corpus.serialize import level_to_freeform_text      # noqa: E402
from certgym.engine.grid.engine import GridEngine                # noqa: E402
from certgym.engine.types import Action                          # noqa: E402
from certgym.generation.freeform import _extract_json, parse_freeform  # noqa: E402
from certgym.oracle.grid_bfs import GridBFSOracle                # noqa: E402
from certgym.corpus.serialize import apply_pins                  # noqa: E402

POOL = ROOT / "outputs" / "freeform_batch" / "shipped.pkl"
INDEX = ROOT / "web" / "assets" / "showcase" / "index.json"
OUT = ROOT / "certgym" / "corpus" / "levels"


def _replays(level, witness) -> bool:
    """The witness must win on a FRESH engine — the same safety net certify uses."""
    eng = GridEngine.instantiate(level)
    eng.reset()
    for a in witness:
        sr = eng.step(Action(a))
        if sr.terminated:
            return bool(sr.success)
    return bool(eng.is_success())


def main() -> int:
    if not POOL.exists():
        print(f"FATAL: pool not found: {POOL}\n"
              "This is a dev-only script; the committed corpus/levels/*.txt are the artifact.")
        return 1

    pool = {w["command"].strip().lower(): w for w in pickle.load(POOL.open("rb"))}
    idx = json.loads(INDEX.read_text())
    cards = idx["cards"] if isinstance(idx, dict) else idx
    print(f"pool={len(pool)} records · archive={len(cards)} cards")

    built, problems = [], []
    for card in cards:
        rec = pool.get(card["prompt"].strip().lower())
        if rec is None:
            problems.append((card["file"], "no pool record for this prompt"))
            continue
        level, witness = rec["level"], rec["witness"]
        level_id = Path(card["file"]).stem

        try:
            text = level_to_freeform_text(level, rec["command"], witness, level_id)
        except Exception as e:  # noqa: BLE001
            problems.append((level_id, f"serialize: {type(e).__name__}: {e}"))
            continue

        rt = apply_pins(parse_freeform(text, seed=level.seed), _extract_json(text))
        if rt != level:
            problems.append((level_id, "round-trip is not byte-equal"))
            continue
        if not _replays(rt, witness):
            problems.append((level_id, "witness does not replay to a win"))
            continue
        cert = certify(rt, GridEngine, GridBFSOracle(), RunConfig())
        if not cert.shipped:
            problems.append((level_id, f"offline certify rejected at {cert.reject_stage}"))
            continue
        if cert.solution_len != len(witness):
            problems.append((level_id,
                             f"solution_len {cert.solution_len} != witness {len(witness)}"))
            continue
        built.append((level_id, text))

    if problems:
        print(f"\nABORT — {len(problems)} level(s) failed verification, nothing written:")
        for name, why in problems:
            print(f"  {name}: {why}")
        return 1

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for level_id, text in built:
        (OUT / f"{level_id}.txt").write_text(text)

    print(f"\nwrote {len(built)} levels -> {OUT.relative_to(ROOT)}")
    print("all verified: byte-equal round-trip · witness replays · offline certify · "
          "solution_len == len(witness)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

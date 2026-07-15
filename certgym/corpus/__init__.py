"""The certified corpus — the 50 archive worlds, as text, with no API key.

Generation needs a model, which makes every LLM-drawn world unreachable to anyone
without a key. That is fine for *making* environments and useless for *playing* them:
an agent harness needs certified worlds on hand, offline, deterministically, or nobody
can evaluate a policy against it.

So the 50 worlds behind `web/assets/showcase/` — the same ones the archive shows, baked
by `gpt-5.6-terra` and certified by the same gate — are committed here as freeform text
and re-read by the **existing, unmodified `parse_freeform`**. Provenance is intact (these
are the model's own drawings, not hand-authored stand-ins), the levels are diffable in
git, and `pytest` and `/api/play/*` reach them with no key and no network.

A corpus id is the archive card's file stem (`01_cross-from-the-south-gate-...`), so an
id maps 1:1 onto the GIF on the site: you can play exactly the world you are looking at.

Regenerate with `scripts/build_corpus.py` (dev-only; needs the gitignored pool pickle).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

from ..dsl.schema import Level, derive_mechanics
from ..engine.types import Action
# The SAME header reader `parse_freeform` uses. Sharing it is the point: a second
# implementation could disagree with the parser about what the header says.
from ..generation.freeform import _extract_json, parse_freeform
from .serialize import apply_pins

_LEVELS_DIR = Path(__file__).parent / "levels"


class CorpusError(KeyError):
    """No such corpus level."""


@dataclass(frozen=True)
class CorpusLevel:
    id: str
    command: str
    level: Level
    witness: Tuple[Action, ...]

    @property
    def solution_len(self) -> int:
        """The oracle's optimal solution length, in ticks. The witness IS a shortest
        path (grid BFS is complete and uniform-cost), so this is a proven optimum —
        which is what makes it a fair denominator for an agent's regret."""
        return len(self.witness)

    @property
    def mechanics(self) -> List[str]:
        return [m.value for m in derive_mechanics(self.level)] or ["nav"]


def _load_one(path: Path) -> CorpusLevel:
    text = path.read_text()
    header: Dict = _extract_json(text)
    # The seed is load-bearing, not decoration: patrol paths are grown by a
    # `random.Random(seed * 131 + 7)`, so parsing at the wrong seed silently rebuilds
    # every guard's route and the stored witness stops replaying.
    seed = int(header.get("seed", 0))
    level = apply_pins(parse_freeform(text, seed=seed), header)
    witness = tuple(Action(a) for a in header.get("witness", ()))
    return CorpusLevel(id=header.get("id") or path.stem,
                       command=header.get("command", ""),
                       level=level, witness=witness)


def load_file(path: Path) -> CorpusLevel:
    """Read ONE world from a .txt — the format `certgym --command` saves and this package
    ships. A world you generated loads through the identical path as one from the box, so
    nothing downstream (play, policies, the HTTP socket) can tell them apart."""
    return _load_one(Path(path))


@lru_cache(maxsize=1)
def load_corpus() -> Tuple[CorpusLevel, ...]:
    """Every certified level, ordered by id. Cached — levels are frozen and immutable."""
    return tuple(_load_one(p) for p in sorted(_LEVELS_DIR.glob("*.txt")))


def get(level_id: str) -> CorpusLevel:
    for c in load_corpus():
        if c.id == level_id:
            return c
    raise CorpusError(f"no corpus level {level_id!r}")


def catalog() -> List[Dict]:
    """A listing for discovery — enough to pick a world without loading every level."""
    return [{"id": c.id, "command": c.command, "mechanics": c.mechanics,
             "solutionLen": c.solution_len,
             "width": c.level.width, "height": c.level.height}
            for c in load_corpus()]

#!/usr/bin/env python
"""Bake the frontend's world showcase from the freeform pool.

Every world here was DRAWN by the LLM from the prompt beneath it and certified by the
gate (solvable, non-trivial, and coherent — each requested mechanic proven load-bearing
by ablation). Nothing is hand-authored, and nothing comes from the retired knob path.

The corpus is deliberately ordered as an argument:

    Act 1  the floor      pure navigation, no gadgets       — the baseline
    Act 2  one gadget     key/button/box/hazard/collect/    — the coverage argument
                          carry/teleporter/ice/mud/patrol/chase
    Act 3  the headline   aim-and-shoot (mouse-delta)       — the differentiator
    Act 4  the finale     staged showpieces                 — it composes

Three surfaces, one bake:

    assets/showcase/  50 archive cards (256px) + index.json
    assets/book/      24 intro-book pages (360px) + index.json
    assets/hero_*.gif  2 README hero worlds  (480px)

Worlds come from the accumulated freeform pool (`outputs/freeform_batch/shipped.pkl`).
Anything the pool lacks is generated with the same function and model that built the
pool, so provenance stays uniform. A prompt that still won't certify is SUBSTITUTED from
the pool's spares and logged — the archive always lands on exactly 50.

    python scripts/build_showcase.py              # bake all three surfaces
    python scripts/build_showcase.py --no-gen     # pool only; never call the model
"""
from __future__ import annotations

import dataclasses
import json
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from certgym.config import RunConfig
from certgym.dsl.schema import Level, derive_mechanics
from certgym.engine.grid.engine import GridEngine
from certgym.engine.types import Action
from certgym.recording.gif import save_gif
from certgym.recording.recorder import record_actions

POOL = Path("outputs/freeform_batch/shipped.pkl")
# Inside web/ on purpose: .github/workflows/pages.yml uploads `path: web`, so web/ IS the
# published site root. Anything the frontend references must live under it or it 404s on
# Pages. The README reaches these as web/assets/... (GitHub resolves from the repo root).
ASSETS = Path("web/assets")
MODEL = "gpt-5.6-terra"          # the model that built the pool — keep provenance uniform

N_ARCHIVE = 50                   # the archive ships exactly this many
N_BOOK = 24                      # 12 leaves x 2 faces
PX_ARCHIVE, PX_BOOK, PX_HERO = 256, 360, 480

# The README hero: the headline mechanic, and proof it composes.
HERO_LEFT = "the switch sits across a lava moat, shoot it to unseal the door"
HERO_RIGHT = "a grand vault: two keys, a shoot-switch, and the loot, then escape"

# --------------------------------------------------------------------------- #
# The corpus — (act, family, prompt). Order IS the argument.
# --------------------------------------------------------------------------- #
A1, A2, A3, A4 = "Act 1 · The floor", "Act 2 · One gadget at a time", "Act 3 · The headline", "Act 4 · The finale"

CORPUS = [
    (A1, "reach_goal", "a big sprawling maze with no enemies"),
    (A1, "reach_goal", "get from the entrance hall to the far vault across the map"),
    (A1, "reach_goal", "navigate to the room in the top-right corner"),
    (A1, "reach_goal", "cross from the south gate to the north exit"),
    (A1, "reach_goal", "reach the tower at the center of the maze"),

    (A2, "key", "two keys guard two doors that both block the only path out"),
    (A2, "key", "a maze where you grab the key, unlock the door, and reach the exit"),
    (A2, "key", "a vault with two doors, each needing its own key"),
    (A2, "key", "a labyrinth of locked doors and hidden keys to the throne"),
    (A2, "key", "collect three keys to unlock the final gate"),

    (A2, "button", "step on the button to raise the portcullis blocking the exit"),
    (A2, "button", "a pressure plate opens the sealed gate to the goal"),
    (A2, "button", "press the hidden button that unlocks the way out"),
    (A2, "button", "find the pressure plate that opens the vault door"),

    (A2, "box", "push the boxes out of the way to reach the exit"),
    (A2, "box", "shove the crate onto the plate to open the way"),
    (A2, "box", "a corridor of crates you must shove aside to reach the goal"),
    (A2, "box", "cross the crate bridge to the goal"),
    (A2, "box", "a sokoban vault: shove the crate to bridge the gap to the exit"),

    (A2, "hazard", "dodge the deadly lava lanes to reach the exit"),
    (A2, "hazard", "a floor of fire pits between you and the goal"),
    (A2, "hazard", "a lava moat surrounds the exit, find the safe crossing"),
    (A2, "hazard", "a minefield of hazards guarding the flag"),
    (A2, "hazard", "hot coals block the hall to the vault"),
    (A2, "hazard", "a corridor lined with fire — reach the flag"),

    (A2, "collect", "gather all the coins in the arena"),
    (A2, "collect", "collect all the loot dotted around the vault"),
    (A2, "collect", "pick up every crystal in the cavern"),

    (A2, "carry", "carry the orb to the altar across the hall"),
    (A2, "carry", "haul the canister to the drop point"),
    (A2, "carry", "deliver the package to the far marker"),

    (A2, "teleporter", "warp past the wall to the goal"),
    (A2, "teleporter", "use the teleporter to reach the sealed exit"),
    (A2, "teleporter", "a portal is the sole way into the sealed vault"),
    (A2, "teleporter", "the exit is walled off, only the teleporter reaches it"),

    (A2, "ice", "cross the icy, slippery, frozen maze to the exit"),
    (A2, "ice", "cross the slippery ice past a patrol to the sealed exit"),
    (A2, "ice", "fetch the key, cross the ice, dodge the patrol, reach the exit"),

    (A2, "mud", "slog through the muddy swamp to reach the exit"),
    (A2, "mud", "gather the gems, cross the mud, reach the goal"),

    (A2, "patrol", "navigate the corridors avoiding the patrolling guard"),
    (A2, "patrol", "a compact maze with a single patrolling enemy"),
    (A2, "patrol", "a patrol-guarded corridor maze to the sealed exit"),
    (A2, "patrol", "a guard patrols the corridor guarding the key to the exit"),

    (A2, "chase", "a chaser hunts you across an open field"),
    (A2, "chase", "a robber hunts you through the maze to the exit"),

    (A3, "shoot", "an island switch reachable only by a shot, opening the way out"),
    (A3, "shoot", "a guard blocks the only corridor out — gun him down and escape"),
    (A3, "shoot", "two guards seal the hall, shoot them both and reach the exit"),
    (A3, "shoot", HERO_LEFT),
    (A3, "shoot", "snipe the distant switch to drop the portcullis blocking the exit"),
    (A3, "shoot", "shoot the switch across the chasm to open the sealed exit"),
    (A3, "shoot", "a shooting gallery: hit the switch behind the pillars to open the exit"),
    (A3, "shoot", "a switch behind a lava wall that only a shot can flip, opening the gate to the exit"),

    (A4, "staged", HERO_RIGHT),
    (A4, "staged", "collect three gems in three rooms, then shoot the switch to escape"),
]

# Trimming 56 -> 50 takes slots from the LARGEST of these families first (ties broken by
# this order), never below MIN_PER_FAMILY. The thin families — mud=2, chase=2, collect=3,
# carry=3, ice=3, staged=2 — are absent here and so are never cut: they are the coverage
# argument, and one is all it takes to make it.
TRIM_ORDER = ["hazard", "box", "key", "button", "teleporter", "patrol"]
MIN_PER_FAMILY = 3


# --------------------------------------------------------------------------- #
# pool
# --------------------------------------------------------------------------- #
def load_pool() -> Dict[str, dict]:
    """command (lowercased) -> {command, level, witness}. The accumulated freeform store."""
    if not POOL.exists():
        sys.exit(f"no pool at {POOL} — it is gitignored; re-run the freeform batch to rebuild it.")
    return {w["command"].strip().lower(): w for w in pickle.load(open(POOL, "rb"))}


def family_of(level: Level) -> str:
    """The world's headline family — the first (rarest) thing it demands."""
    if level.stages:
        return "staged"
    if level.is_ranged():
        return "shoot"
    if level.item is not None:
        return "carry"
    if level.teleporters:
        return "teleporter"
    if level.buttons:
        return "button"
    if level.boxes:
        return "box"
    if level.ice:
        return "ice"
    if level.mud:
        return "mud"
    if any(e.kind.value == "chase" for e in level.enemies):
        return "chase"
    if level.enemies:
        return "patrol"
    if level.hazards:
        return "hazard"
    if level.pickups:
        return "collect"
    if level.keys:
        return "key"
    return "reach_goal"


def generate(prompts: List[str]) -> Dict[str, dict]:
    """Draw the missing worlds with the SAME function + model that built the pool."""
    from certgym.generation.freeform import generate_and_certify_freeform
    from certgym.generation.llm_client import LLMClient

    cfg = dataclasses.replace(RunConfig(), model=MODEL, max_repairs=5, seed=0)
    client = LLMClient(cfg)
    if not client.available:
        print("  ! no OPENAI_API_KEY — skipping generation, will substitute from the pool")
        return {}

    def one(cmd: str):
        try:
            r = generate_and_certify_freeform(cmd, cfg, seed=cfg.seed, client=client, hybrid=True)
        except Exception as exc:  # noqa: BLE001 — one bad draw must not kill the bake
            print(f"  ✗ {cmd[:56]:56s} {type(exc).__name__}: {exc}")
            return None
        if not r.shipped:
            print(f"  ✗ {cmd[:56]:56s} rejected at {r.reject_stage}: {r.reject_reason[:44]}")
            return None
        print(f"  ✓ {cmd[:56]:56s} {r.cert.solution_len} ticks, {r.attempts + 1} attempt(s)")
        return {"command": cmd, "level": r.level, "witness": [a.value for a in r.cert.witness]}

    out = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(one, prompts):
            if res:
                out[res["command"].strip().lower()] = res
    if out:
        _append_pool(list(out.values()))
    return out


def _append_pool(fresh: List[dict]) -> None:
    """Accumulate new worlds into the pool so a re-bake never re-pays the model."""
    store = pickle.load(open(POOL, "rb"))
    seen = {w["command"].strip().lower() for w in store}
    added = [w for w in fresh if w["command"].strip().lower() not in seen]
    if not added:
        return
    store.extend(added)
    pickle.dump(store, open(POOL, "wb"))
    print(f"  + pool: {len(store) - len(added)} -> {len(store)} worlds (accumulated)")


# --------------------------------------------------------------------------- #
# render
# --------------------------------------------------------------------------- #
def slug(text: str, n: int = 44) -> str:
    keep = "".join(c if c.isalnum() else "-" for c in text.lower())
    while "--" in keep:
        keep = keep.replace("--", "-")
    return keep.strip("-")[:n].strip("-")


def downscale(frames: List[np.ndarray], max_px: int) -> List[np.ndarray]:
    """Shrink the long edge to max_px, NEAREST so the pixel look survives.

    render_frame() is a fixed 32px/tile, so a 20x14 grid bakes to 640x448 — roughly 2x
    what any of these slots display. Downscaling here quarters the committed bytes.
    """
    h, w = frames[0].shape[:2]
    scale = max_px / float(max(w, h))
    if scale >= 1.0:
        return frames
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return [np.asarray(Image.fromarray(f).resize(size, Image.NEAREST)) for f in frames]


def bake(world: dict, path: Path, max_px: int) -> int:
    """Render one world's oracle proof to a single-pane GIF. Returns bytes written."""
    traj = record_actions(GridEngine, world["level"], [Action(a) for a in world["witness"]])
    save_gif(downscale(traj.frames, max_px), path, fps=6)
    return path.stat().st_size


# --------------------------------------------------------------------------- #
# selection
# --------------------------------------------------------------------------- #
def resolve(pool: Dict[str, dict], allow_gen: bool) -> List[dict]:
    """Corpus -> concrete worlds. Generate what's missing; substitute what won't ship."""
    have, missing = [], []
    for act, fam, prompt in CORPUS:
        w = pool.get(prompt.strip().lower())
        if w:
            have.append({**w, "act": act, "family": fam})
        else:
            missing.append((act, fam, prompt))

    print(f"corpus: {len(CORPUS)} prompts | in pool: {len(have)} | missing: {len(missing)}")
    if missing and allow_gen:
        print(f"\ngenerating {len(missing)} missing world(s) with {MODEL}:")
        fresh = generate([p for _, _, p in missing])
        still = []
        for act, fam, prompt in missing:
            w = fresh.get(prompt.strip().lower())
            if w:
                have.append({**w, "act": act, "family": fam})
            else:
                still.append((act, fam, prompt))
        missing = still

    # Substitute anything that still won't ship, from pool worlds outside the corpus.
    if missing:
        used = {w["command"].strip().lower() for w in have}
        spares: Dict[str, List[dict]] = {}
        for key, w in pool.items():
            if key in used:
                continue
            spares.setdefault(family_of(w["level"]), []).append(w)
        for act, fam, prompt in missing:
            bucket = spares.get(fam) or []
            if not bucket:
                print(f"  ! DROPPED (no {fam} spare): {prompt[:60]}")
                continue
            sub = bucket.pop(0)
            print(f"  ~ SUBSTITUTED {fam}: wanted {prompt[:40]!r} -> shipped {sub['command'][:40]!r}")
            have.append({**sub, "act": act, "family": fam})

    # Trim to exactly N_ARCHIVE. Always cut from the LARGEST trimmable family, so the
    # loss spreads instead of gutting one — cutting the first over-covered family in a
    # fixed order would delete every hazard world before touching a 5th key world.
    counts: Dict[str, int] = {}
    for w in have:
        counts[w["family"]] = counts.get(w["family"], 0) + 1
    while len(have) > N_ARCHIVE:
        pool_fams = [f for f in TRIM_ORDER if counts.get(f, 0) > MIN_PER_FAMILY]
        if not pool_fams:
            print(f"  - trimmed (no family above the floor): {have[-1]['command'][:52]}")
            have.pop()
            continue
        fam = max(pool_fams, key=lambda f: (counts[f], -TRIM_ORDER.index(f)))
        # drop that family's LONGEST solution — the least readable as a small looping card
        victim = max((w for w in have if w["family"] == fam), key=lambda w: len(w["witness"]))
        have.remove(victim)
        counts[fam] -= 1
        print(f"  - trimmed {fam} {counts[fam] + 1}->{counts[fam]} "
              f"({len(victim['witness'])} ticks): {victim['command'][:46]}")

    order = {a: i for i, a in enumerate([A1, A2, A3, A4])}
    have.sort(key=lambda w: (order[w["act"]], len(w["witness"])))
    return have


# --------------------------------------------------------------------------- #
def main(argv: List[str]) -> int:
    allow_gen = "--no-gen" not in argv
    pool = load_pool()
    print(f"pool: {len(pool)} certified freeform worlds\n")

    worlds = resolve(pool, allow_gen)
    if len(worlds) != N_ARCHIVE:
        print(f"\n! landed on {len(worlds)}, not {N_ARCHIVE} — the archive copy says fifty; fix before shipping")

    # ---- archive ----------------------------------------------------------
    out = ASSETS / "showcase"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.gif"):
        f.unlink()
    total, manifest = 0, []
    print(f"\nbaking {len(worlds)} archive cards -> {out}/")
    for i, w in enumerate(worlds, 1):
        name = f"{i:02d}_{slug(w['command'])}.gif"
        total += bake(w, out / name, PX_ARCHIVE)
        manifest.append({
            "file": name,
            "prompt": w["command"],
            "act": w["act"],
            "family": w["family"],
            "mechanics": [m.value for m in derive_mechanics(w["level"])] or ["nav"],
            "solutionLen": len(w["witness"]),
        })
    (out / "index.json").write_text(json.dumps(manifest, indent=1))
    print(f"  {len(worlds)} gifs, {total/1e6:.2f} MB")

    # ---- book: shortest witnesses, one per world, spread across the acts ----
    book_out = ASSETS / "book"
    book_out.mkdir(parents=True, exist_ok=True)
    for f in book_out.glob("*.gif"):
        f.unlink()
    picks = sorted(worlds, key=lambda w: len(w["witness"]))[:N_BOOK]
    btotal, bmanifest = 0, []
    print(f"\nbaking {len(picks)} book pages -> {book_out}/")
    for i, w in enumerate(picks, 1):
        name = f"{i:02d}_{slug(w['command'])}.gif"
        btotal += bake(w, book_out / name, PX_BOOK)
        bmanifest.append({"file": name, "prompt": w["command"]})
    (book_out / "index.json").write_text(json.dumps(bmanifest, indent=1))
    print(f"  {len(picks)} gifs, {btotal/1e6:.2f} MB")

    # ---- README hero -------------------------------------------------------
    htotal = 0
    print("\nbaking README hero:")
    for side, prompt in (("left", HERO_LEFT), ("right", HERO_RIGHT)):
        w = next((x for x in worlds if x["command"].strip().lower() == prompt.strip().lower()), None)
        if w is None:
            print(f"  ! hero_{side}: {prompt[:50]!r} not in the shipped 50 — skipped")
            continue
        htotal += bake(w, ASSETS / f"hero_{side}.gif", PX_HERO)
        print(f"  hero_{side}.gif  <- {prompt[:56]}")

    print(f"\ntotal committed: {(total + btotal + htotal)/1e6:.2f} MB")
    print(f"commit:  git add {ASSETS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

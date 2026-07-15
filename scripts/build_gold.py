#!/usr/bin/env python
"""Build the curated GOLD library — the "hella impressive" archive of grid worlds.

Deterministic + offline (the mock keyword generator, no API key), so a reviewer can
reproduce every world byte-for-byte. Each prompt exercises a specific grid mechanic
in isolation OR in combination; the certify gate (coherence-on) guarantees each
shipped world honours its prompt (every requested mechanic is load-bearing).

    python scripts/build_gold.py                 # library/gold, seeds 0 and 1 (~2x prompts)
    python scripts/build_gold.py library/gold 3  # custom out-dir + 3 seeds

Output: library/gold/<slug>__seed<N>/ (spec/witness/coherence.json, level.txt/png,
play.gif = oracle|agent, README.md) + index.json summary.
"""
from __future__ import annotations

import sys
from pathlib import Path

from certgym.config import RunConfig
from certgym.pipeline.library_sweep import run_library_sweep

# The headline (aim-and-shoot / mouse-delta channel) leads. Each entry: a prompt, a
# category, and the HYPOTHESIS it tests (what mechanic must be load-bearing, and why).
CORPUS = [
    # ── the mouse-delta channel: aim-and-shoot (the submission headline) ──
    {"id": "shoot-switch-lava", "prompt": "shoot the switch across the lava, then reach the exit",
     "category": "aim-shoot", "hypothesis": "the switch is walk-unreachable behind lava and hittable only by an OBLIQUE mouse-aim; ablate all shooting -> unsolvable -> the aim channel is load-bearing"},
    {"id": "gun-down-guard", "prompt": "gun down the guard blocking the corridor, then reach the exit",
     "category": "aim-shoot", "hypothesis": "a stationary guard seals the only corridor (contact = death) until shot; no shooting -> unsolvable"},
    {"id": "snipe-switch-gate", "prompt": "snipe the switch to drop the gate, then reach the goal",
     "category": "aim-shoot", "hypothesis": "a keyless switch-door gates the goal; only a fired ray opens it"},
    {"id": "shoot-patrol-guard", "prompt": "shoot the patrolling guard, then reach the exit",
     "category": "aim-shoot", "hypothesis": "a MOVING shootable guard needs a timed lead shot; the complete oracle certifies the hit"},

    # ── keys / doors / buttons (blocking affordances) ──
    {"id": "keydoor-maze", "prompt": "a maze where I grab the key, unlock the door, and reach the exit",
     "category": "key-door", "hypothesis": "the key gates the exit — ablate keys (door stays shut) -> unsolvable"},
    {"id": "two-gate-quest", "prompt": "a locked-door puzzle: two keys and two locked doors, then reach the exit",
     "category": "multi-gate", "hypothesis": "both gates jointly separate agent from exit, so both keys are required"},
    {"id": "button-then-exit", "prompt": "step on the button to open the gate, then reach the goal",
     "category": "staged-quest", "hypothesis": "the button-door gates the exit AND the order (button THEN goal) holds"},
    {"id": "fetch-key-escape", "prompt": "fetch the key, open the gate, and escape the dungeon",
     "category": "key-door", "hypothesis": "classic fetch-quest; the key is load-bearing on the only route"},

    # ── boxes / sokoban ──
    {"id": "push-box-exit", "prompt": "push the crate box out of the way to reach the exit",
     "category": "sokoban", "hypothesis": "a box sits on a 1-wide cut with a shove-pocket; box->wall ablation -> unsolvable"},
    {"id": "crate-bridge", "prompt": "shove the block onto the plate, then cross to the goal",
     "category": "sokoban", "hypothesis": "sokoban gate is load-bearing by construction"},

    # ── hazards / lava ──
    {"id": "dodge-lava", "prompt": "dodge the deadly lava between you and the exit",
     "category": "hazard-avoid", "hypothesis": "hazards block every shortest path -> a strictly-longer detour is forced"},
    {"id": "hazard-arena", "prompt": "cross a big open arena dotted with hazards to the far goal",
     "category": "hazard-avoid", "hypothesis": "the detour layer forces a longer safe route"},

    # ── collect-all / pickups ──
    {"id": "collect-gems", "prompt": "collect all the gems scattered around the rooms",
     "category": "collect-all", "hypothesis": "collect_all is objective-enforced: every pickup is load-bearing"},
    {"id": "collect-dodge-patrol", "prompt": "gather every coin while dodging the patrolling guard, then exit",
     "category": "combo", "hypothesis": "collect tour + a timed patrol threatening the route"},

    # ── carry / pick-and-place ──
    {"id": "carry-package", "prompt": "carry the package to the drop point across the room",
     "category": "pick-and-place", "hypothesis": "pick-and-place is objective-enforced (item must reach target)"},
    {"id": "haul-canister-lava", "prompt": "haul the canister past the lava to the target",
     "category": "combo", "hypothesis": "carry + a forced hazard detour"},

    # ── enemies: patrol / chase ──
    {"id": "avoid-guards", "prompt": "navigate the corridors avoiding the patrolling guards to the exit",
     "category": "patrol-enemy", "hypothesis": "a patrol paces a chokepoint in space-time, forcing a wait/detour"},
    {"id": "robber-chase", "prompt": "a robber hunts you through the maze to the exit",
     "category": "chase-enemy", "hypothesis": "a homing chaser forces evasion (oracle proves an escape; a greedy agent gets caught)"},
    {"id": "chaser-open-field", "prompt": "a hunter chases you across an open field to the exit",
     "category": "chase-enemy", "hypothesis": "the sharpest env-solvable vs agent-weak demo"},

    # ── teleporter ──
    {"id": "teleporter-exit", "prompt": "use the teleporter to reach the sealed exit",
     "category": "teleporter", "hypothesis": "the goal is walled in a pocket whose only entrance is the portal"},

    # ── floors: ice (slide) / mud (slow) ──
    {"id": "ice-slide", "prompt": "cross the icy frozen maze, sliding across the slippery ice to the exit",
     "category": "floor-ice", "hypothesis": "an ice slide-shortcut (1 tick vs N walked); ablate ice->floor and ticks-to-win changes -> load-bearing"},
    {"id": "mud-slog", "prompt": "slog through the muddy swamp bog to reach the exit",
     "category": "floor-mud", "hypothesis": "a forced mud crossing costs extra ticks; ablate mud->floor and the clock drops"},

    # ── pure navigation ──
    {"id": "twisty-maze", "prompt": "a big twisty maze with dead ends, find the way out to the exit",
     "category": "reach-goal", "hypothesis": "a perfect maze has exactly one path (non-trivial witness)"},
    {"id": "three-rooms", "prompt": "three rooms connected by doorways leading to the goal",
     "category": "multi-room", "hypothesis": "structural multi-room navigation"},

    # ── staged / combo showpieces ──
    {"id": "shoot-key-exit", "prompt": "shoot the switch, then grab the key, then reach the exit",
     "category": "combo", "hypothesis": "a 3-stage quest chaining the mouse-aim channel with a keyed gate"},
    {"id": "brutal-lava-keys-chaser", "prompt": "brutal: cross the lava maze with two keys and a homing hunter",
     "category": "combo", "hypothesis": "hazard detour + double gate + chaser, all load-bearing under a brutal size"},
    {"id": "gems-mud-goal", "prompt": "gather every gem, slog through the mud, then reach the goal",
     "category": "combo", "hypothesis": "collect tour + forced mud crossing + goal"},
    {"id": "vault-heist", "prompt": "the vault heist: shoot the switch, grab the loot, and escape",
     "category": "combo", "hypothesis": "aim-shoot gate + carry/collect + escape"},

    # ── difficulty tiers (requested vs achieved) ──
    {"id": "easy-stroll", "prompt": "an easy gentle stroll through a small room to the exit",
     "category": "difficulty", "hypothesis": "easy tier: small, low clutter, short witness"},
    {"id": "brutal-gauntlet", "prompt": "a brutal nightmare gauntlet of fire and locked doors to the exit",
     "category": "difficulty", "hypothesis": "brutal tier: large + hazard-dense + gated, long witness"},

    # ── adversarial-cosmetic probes (the coherence gate has teeth) ──
    {"id": "portal-two-halves", "prompt": "a portal connecting two halves of a room with a goal to reach",
     "category": "adversarial-cosmetic", "hypothesis": "a portal is only load-bearing if it is the shortest route; in a connected grid it is usually COSMETIC (honestly labelled)"},
    {"id": "sealed-key-decoy", "prompt": "a maze where the teleporter is the only way through the walls to the goal",
     "category": "adversarial-cosmetic", "hypothesis": "here the portal IS the only route -> load-bearing"},
]


def main(argv):
    out_dir = Path(argv[1]) if len(argv) > 1 else Path("library/gold")
    n_seeds = int(argv[2]) if len(argv) > 2 else 2
    seeds = tuple(range(n_seeds))
    cfg = RunConfig()  # gate_coherence defaults True -> every shipped world is coherent
    print(f"building GOLD library: {len(CORPUS)} prompts x {n_seeds} seed(s) = "
          f"{len(CORPUS) * n_seeds} worlds -> {out_dir}")
    res = run_library_sweep(CORPUS, cfg, seeds=seeds, out_dir=out_dir,
                            use_llm=False, play=True)
    s = res["summary"]
    print(f"\nGOLD: {s['shipped']}/{s['n']} shipped, {s['coherent']}/{s['shipped']} coherent, "
          f"{s['n_cosmetic_findings']} cosmetic findings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

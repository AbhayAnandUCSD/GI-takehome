"""Curated demoable GIF library for the artifact: a small, diverse, hand-picked
set spanning the fix win, the honest remaining bugs, and all 3 substrates.
Runs the real LLM with play=True (oracle|agent GIFs)."""
import json
from pathlib import Path
from certgym.config import RunConfig
from certgym.generation import usage
from certgym.pipeline.library_sweep import run_library_sweep

CURATED = [
    {"id": "keydoor-maze", "prompt": "a maze where I grab the key, unlock the door, and reach the exit",
     "substrate": "grid", "category": "key-door",
     "hypothesis": "the key must gate the exit — ablating it must make the goal unreachable, else it's a cosmetic key (this is the fix)"},
    {"id": "two-gate-quest", "prompt": "a locked-door puzzle: two keys and two locked doors, then reach the exit",
     "substrate": "grid", "category": "multi-gate",
     "hypothesis": "both gates should jointly separate the agent from the exit so both keys are required"},
    {"id": "button-then-exit", "prompt": "step on the button to open the gate, then reach the goal",
     "substrate": "grid", "category": "staged-quest",
     "hypothesis": "the button-door must gate the exit AND the stage order (button THEN goal) must hold"},
    {"id": "push-box-exit", "prompt": "push the boxes out of the way to reach the exit",
     "substrate": "grid", "category": "sokoban",
     "hypothesis": "a box must block the only path so pushing is required — NOW load-bearing by construction (shove-into-pocket sokoban gate)"},
    {"id": "dodge-lava", "prompt": "dodge the deadly lava between you and the exit",
     "substrate": "grid", "category": "hazard-avoid",
     "hypothesis": "the optimal path must detour around the lava — NOW load-bearing (hazard blocks every shortest path)"},
    {"id": "robber-chase", "prompt": "a robber hunts you through the maze to the exit",
     "substrate": "grid", "category": "chase-enemy",
     "hypothesis": "a homing chaser should force a detour/wait — cosmetic chasers are now rejected by the gate (oracle-verify deferred)"},
    {"id": "avoid-guards", "prompt": "navigate the corridors avoiding the patrolling guards to the exit",
     "substrate": "grid", "category": "patrol-enemy",
     "hypothesis": "a patrol should threaten the solution in space-time"},
    {"id": "collect-gems", "prompt": "collect all the gems scattered around the rooms",
     "substrate": "grid", "category": "collect-all",
     "hypothesis": "collect_all is objective-enforced, so every pickup is load-bearing by the win predicate"},
    {"id": "carry-package", "prompt": "carry the package to the drop point across the room",
     "substrate": "grid", "category": "pick-and-place",
     "hypothesis": "pick-and-place is objective-enforced (the item must reach the target)"},
    {"id": "teleporter-exit", "prompt": "use the teleporter to reach the exit",
     "substrate": "grid", "category": "teleporter",
     "hypothesis": "a portal is only load-bearing if it's the shortest route — usually cosmetic in a connected grid"},
    {"id": "twisty-maze", "prompt": "a big twisty maze with dead ends, find the way out to the exit",
     "substrate": "grid", "category": "reach-goal",
     "hypothesis": "pure navigation: a perfect maze has exactly one path (non-trivial witness)"},
    {"id": "ice-slide", "prompt": "cross the icy frozen maze, sliding across the slippery ice to the exit",
     "substrate": "grid", "category": "floor-ice",
     "hypothesis": "ice must force a slide the solution rides — ablate ice->wall and the forced crossing is unsolvable"},
    {"id": "mud-slog", "prompt": "slog through the muddy swamp to reach the exit",
     "substrate": "grid", "category": "floor-mud",
     "hypothesis": "mud must be a forced crossing on the only path; each step into mud costs 2 ticks (slow)"},
    {"id": "aim-bullseye", "prompt": "aim and fire to hit the bullseye target",
     "substrate": "heading", "category": "aim-launch",
     "hypothesis": "positive-only: target hittable on the aim grid but not by naive default aims"},
    {"id": "aim-moving-drone", "prompt": "lead and shoot the moving drone with your cannon",
     "substrate": "heading", "category": "aim-launch",
     "hypothesis": "a moving target requires leading the shot (timing macro)"},
    {"id": "cornhole-toss", "prompt": "toss the beanbag into the cornhole landing zone",
     "substrate": "heading", "category": "lofted-throw",
     "hypothesis": "top-down lofted throw must land in the zone (fake-z arc)"},
    {"id": "arena-turret", "prompt": "navigate around the cover and shoot the turret in the arena",
     "substrate": "heading", "category": "twin-stick",
     "hypothesis": "a mobile agent must steer around cover, then fire — cover should be load-bearing"},
    {"id": "arena-chaser", "prompt": "a chaser hunts you while you line up the shot on the enemy",
     "substrate": "heading", "category": "twin-stick",
     "hypothesis": "the chaser should pressure the agent while it repositions to fire"},
    {"id": "plat-lava-flag", "prompt": "jump over the lava pit to reach the flag",
     "substrate": "platformer", "category": "reach-goal",
     "hypothesis": "positive-only physics; KNOWN bug: platformer lava sits in gaps that already kill (inert)"},
    {"id": "plat-key-door", "prompt": "grab the key to open the locked door before the flag",
     "substrate": "platformer", "category": "key-door",
     "hypothesis": "positive-only: coherence necessity is reported unknown, never a false proof"},
]

out = Path("outputs/library_gifs")
usage.reset()
rep = run_library_sweep(CURATED, RunConfig(), seeds=(0,), out_dir=out,
                        use_llm=True, model="gpt-4.1-mini", play=True, max_cost=10, workers=6)
s = rep["summary"]
print("\n=== CURATED GIF LIBRARY ===")
print(json.dumps({k: s[k] for k in ("n", "shipped", "coherence_rate", "spend")}, indent=2))

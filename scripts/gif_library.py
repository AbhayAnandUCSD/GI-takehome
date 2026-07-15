"""Curated demoable GIF library for the artifact: a small, diverse, hand-picked
set of grid environments spanning the fix win and the honest remaining bugs.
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
]

out = Path("outputs/library_gifs")
usage.reset()
rep = run_library_sweep(CURATED, RunConfig(), seeds=(0,), out_dir=out,
                        use_llm=True, model="gpt-4.1-mini", play=True, max_cost=10, workers=6)
s = rep["summary"]
print("\n=== CURATED GIF LIBRARY ===")
print(json.dumps({k: s[k] for k in ("n", "shipped", "coherence_rate", "spend")}, indent=2))

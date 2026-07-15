#!/usr/bin/env python
"""Big freeform generation run WITH THE LLM REQUIREMENT EXTRACTOR IN THE GATE.

The real product path: the model DRAWS each level; certify (incl. coherence, whose answer-key
is now the LLM extractor via gate_coherence_llm=True) proves it solvable + load-bearing, feeding
a specific critique back on failure. Runs prompts in parallel; saves every shipped world (level +
oracle witness) for rendering, plus a JSON data report (ship?/loops/reject/solution-len/coherence
verdicts/requirement kinds demanded) so we can see exactly what the new extractor asked for.

    python scripts/freeform_batch.py gpt-5.6-terra 12    # model, workers
"""
import dataclasses, json, pickle, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from certgym.config import RunConfig
from certgym.generation.freeform import generate_and_certify_freeform
from certgym.generation.llm_client import LLMClient
from certgym.generation import usage

# 56 prompts — every grid feature in isolation AND in combination, plus the cases the
# keyword extractor historically misread (shoot-the-sealed-switch / gun-down-guard).
PROMPTS = [
    # basics / structure
    "a twisty maze that leads to the exit",
    "a big sprawling maze with no enemies",
    "an easy stroll through three connected rooms",
    # key / door
    "grab the key to unlock the door, then reach the exit",
    "two keys and two locked doors, then reach the exit",
    "fetch the key, open the gate, escape the dungeon",
    "a maze where you grab the key, unlock the door, and reach the exit",
    # button
    "step on the button to open the gate, then reach the goal",
    "press the switch to drop the gate, then run to the exit",
    # box / sokoban
    "shove the crate onto the plate to open the way",
    "push the boxes out of the way to reach the exit",
    "cross the crate bridge to the goal",
    # hazard
    "dodge the deadly lava between you and the exit",
    "a room full of hazards you must skirt to reach the goal",
    "a corridor lined with fire — reach the flag",
    # patrol
    "navigate the corridors avoiding the patrolling guard",
    "three rooms guarded by patrols, one way out",
    "a compact maze with a single patrolling enemy",
    # chase
    "a robber hunts you through the maze to the exit",
    "a chaser hunts you across an open field",
    "a hazard gauntlet with a homing hunter on your tail",
    # teleporter
    "use the teleporter to reach the sealed exit",
    "a teleporter maze strewn with scattered keys",
    "warp across the map to the walled-off exit",
    # ice
    "cross the icy, slippery, frozen maze to the exit",
    "an ice-slide shortcut past the lava to the goal",
    # mud
    "slog through the muddy swamp to reach the exit",
    "gather the gems, cross the mud, reach the goal",
    # collect
    "collect all the gems scattered across the rooms",
    "gather every coin, dodging the patrol, then exit",
    "collect every gem then reach the far exit",
    # carry
    "carry the package to the drop point across the room",
    "haul the canister past the lava to the target",
    "carry the orb through the twisty maze to the plate",
    # shoot switch (turret / snipe / unreachable) — the headline + previously broken
    "reach the turret and shoot the switch across the lava, then reach the exit",
    "snipe the switch to drop the gate, then reach the goal",
    "shoot the switch behind the wall to open the way, then exit",
    "a switch sealed behind lava opens the gate, then reach the exit",
    "shoot the switch across the lava, then reach the exit",
    # shoot guard
    "gun down the guard blocking the corridor, then escape",
    "shoot the patrolling guard, then reach the exit",
    # combos / staged
    "shoot the switch, grab the key, then reach the exit",
    "a brutal lava maze with two keys and a patrol",
    "brutal: lava, twin keys, and a homing hunter",
    "shoot the guard, then collect every gem, then exit",
    "unlock two doors, dodge the lava, reach the exit",
    "slippery ice and deep mud between you and the flag",
    "the vault: shoot the switch, grab the loot, escape",
    "collect all pickups while dodging two patrols",
    "a nightmare maze of fire and locked doors",
    "fetch the key, cross the ice, dodge the patrol, reach the exit",
    "press the button, then shove the crate onto the plate, then leave",
    "first grab the key, then collect all the gems, finally reach the exit",
    "a guard patrols the corridor guarding the key to the exit",
    "a wide arena dotted with coins and a chaser",
    "cross the slippery ice past a patrol to the sealed exit",
]

OUT = Path("outputs/freeform_batch")
OUT.mkdir(parents=True, exist_ok=True)


def _one(cmd, cfg, client):
    r = generate_and_certify_freeform(cmd, cfg, seed=cfg.seed, client=client, hybrid=True)
    verdicts, demanded = {}, []
    if r.cert is not None and r.cert.coherence is not None:
        for v in r.cert.coherence.verdicts:
            verdicts[v.kind.value] = v.verdict.value
            demanded.append(v.kind.value)
    return {
        "command": cmd,
        "shipped": r.shipped,
        "attempts": r.attempts + 1,
        "reject_stage": r.reject_stage,
        "reject_reason": (r.reject_reason or "")[:120],
        "solution_len": r.cert.solution_len if r.cert else 0,
        "demanded": sorted(set(demanded)),
        "coherence": verdicts,
        "_level": r.level if r.shipped else None,
        "_witness": [a.value for a in (r.cert.witness or [])] if (r.shipped and r.cert) else [],
    }


def main(argv):
    model = argv[1] if len(argv) > 1 else "gpt-5.6-terra"
    workers = int(argv[2]) if len(argv) > 2 else 12
    cfg = dataclasses.replace(RunConfig(), model=model, offline=False, max_repairs=5,
                              gate_coherence_llm=True)   # <-- the NEW LLM extractor in the gate
    client = LLMClient(cfg)
    assert client.available, "need OPENAI_API_KEY in .env"
    print(f"FREEFORM + LLM-extractor coherence gate | model={model} | {len(PROMPTS)} prompts | "
          f"{workers} workers | up to {cfg.max_repairs+1} loops\n", flush=True)

    results = [None] * len(PROMPTS)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_one, p, cfg, client): i for i, p in enumerate(PROMPTS)}
        done = 0
        for f in as_completed(futs):
            i = futs[f]
            try:
                results[i] = f.result()
            except Exception as e:
                results[i] = {"command": PROMPTS[i], "shipped": False, "attempts": 0,
                              "reject_stage": "exception", "reject_reason": f"{type(e).__name__}: {e}",
                              "solution_len": 0, "demanded": [], "coherence": {},
                              "_level": None, "_witness": []}
            done += 1
            r = results[i]
            print(f"  [{done:>2}/{len(PROMPTS)}] {'SHIP' if r['shipped'] else 'rej '} "
                  f"loops={r['attempts']:<2} {r['command'][:46]:<48} "
                  f"{('' if r['shipped'] else r['reject_stage'] or '')}", flush=True)

    ship = sum(1 for r in results if r["shipped"])
    sp = usage.snapshot()

    # data report (drop the heavy level objects from JSON)
    report = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    (OUT / "report.json").write_text(json.dumps({
        "model": model, "n": len(PROMPTS), "shipped": ship,
        "ship_rate": round(100 * ship / len(PROMPTS), 1),
        "cost_usd": round(sp.get("total_cost", 0), 3), "calls": sp.get("total_calls", 0),
        "results": report,
    }, indent=2))

    # shipped worlds -> pickle for rendering (reuses scripts/freeform_render.py format)
    saved = [{"command": r["command"], "level": r["_level"], "witness": r["_witness"]}
             for r in results if r["shipped"]]
    with open("/tmp/freeform_shipped.pkl", "wb") as fh:
        pickle.dump(saved, fh)

    print(f"\n{'='*70}\nSHIP: {ship}/{len(PROMPTS)} ({100*ship//len(PROMPTS)}%)  "
          f"| spend ${sp.get('total_cost',0):.3f}  calls={sp.get('total_calls',0)}", flush=True)
    print(f"report -> {OUT/'report.json'}   worlds -> /tmp/freeform_shipped.pkl", flush=True)
    # quick reject breakdown
    from collections import Counter
    rej = Counter(r["reject_stage"] for r in results if not r["shipped"])
    if rej:
        print("rejects:", dict(rej), flush=True)


if __name__ == "__main__":
    main(sys.argv)

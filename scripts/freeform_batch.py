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

# Wave 2 — dungeon crawls (staged/multi-room), multi-key/multi-door, location-based, and
# complex combos. Grows the gallery toward 100. Accumulates on top of the persistent store.
PROMPTS = [
    # dungeon / staged (ordered multi-room)
    "a three-room dungeon: grab the key in the first room, unlock the door to the second, reach the exit in the third",
    "descend through four chambers, each gated by a button you press in turn",
    "a dungeon crawl: unlock the door, cross the hall, then reach the throne room",
    "first clear the antechamber, then find the key, finally escape through the sealed gate",
    "a two-room dungeon where the key to the exit is guarded by a patrol",
    "explore three connected chambers to find the key, then reach the far exit",
    "a locked dungeon: press the button in room one to open room two, then reach the goal",
    "a vault dungeon: shoot the switch in the first chamber, grab the loot, then escape",
    "wind through a multi-room dungeon collecting every gem, then reach the exit",
    "a four-room maze dungeon, a key hidden per room, unlock your way to the exit",
    # multi-key / multi-door
    "three keys for three locked doors, then the exit",
    "a vault with two doors, each needing its own key",
    "collect three keys to unlock the final gate",
    "two locked doors in a row, a key for each, then reach the goal",
    "grab the red key then the blue key to open two gates to the exit",
    "unlock three sequential doors, each behind the last, to reach the vault",
    "two keys guard two doors that both block the only path out",
    # location-based
    "the exit is in the far northeast corner past two rooms",
    "cross from the south gate to the north exit",
    "navigate to the room in the top-right corner",
    "reach the tower at the center of the maze",
    "start bottom-left, weave to the exit at top-right",
    "the treasure is in the innermost room — dig through the outer chambers",
    "get from the entrance hall to the far vault across the map",
    # complex combos
    "shoot the switch, cross the ice, grab the key, then reach the exit",
    "a gauntlet: use the teleporter, then unlock a door, then reach the goal",
    "collect all gems across three rooms guarded by patrols, then escape",
    "shove two crates onto two plates to open the gate, then reach the exit",
    "grab the key, dodge the chaser, cross the mud, reach the exit",
    "shoot the guard, grab the key, unlock the door, then reach the goal",
    "a teleporter shortcut past a patrol to a key-locked exit",
    "cross the ice, shoot the switch across the gap, then reach the exit",
    "collect every coin then shoot the switch to open the final gate",
    "push the crate onto the plate, then grab the key, then escape the dungeon",
    "dodge two patrols to reach the key, then unlock the exit",
    "grab two keys in a guarded dungeon, then reach the exit",
    "shoot two switches to drop two gates, then reach the goal",
    # shoot variety
    "snipe the distant switch to open the gate, then reach the exit",
    "an island switch you can only reach by shooting, then escape",
    "gun down two guards blocking the hall, then reach the exit",
    "a shooting gallery: hit the switch behind the pillars, then reach the goal",
    "shoot the switch across the chasm, then cross to the exit",
    # mechanic-rich single
    "an icy dungeon where you slide between locked rooms to the exit",
    "a teleporter hub connecting four rooms to the vault",
    "a sokoban vault: shove the crate to bridge the gap to the exit",
    "a patrol-guarded corridor maze to the sealed exit",
    "carry the relic through three chambers to the altar",
    "a chaser stalks you through a twisting dungeon to the exit",
    "a key hidden behind a shoot-open switch, then the exit",
    # more combos to pad toward 100
    "shoot the switch, then navigate three rooms to the exit",
    "unlock a door, cross the ice, dodge a patrol, reach the goal",
    "a dungeon: collect the key, press the button, then reach the exit",
    "grab the key past a chaser, then teleport to the exit",
    "a grand vault: two keys, a shoot-switch, and the loot, then escape",
    "a labyrinth of locked doors and hidden keys to the throne",
    "a four-stage quest: button, key, crate, then the exit",
    "weave through a patrol-filled dungeon to the sealed vault",
    "collect three gems in three rooms, then shoot the switch to escape",
    "an ice maze with a key-locked exit and a lurking chaser",
    "a teleporter dungeon: warp between rooms to gather two keys, then exit",
    "a corridor of crates you must shove aside to reach the goal",
    "the deepest vault: shoot in, grab the loot, teleport out",
]

OUT = Path("outputs/freeform_batch")
OUT.mkdir(parents=True, exist_ok=True)
STORE = OUT / "shipped.pkl"   # persistent accumulator across waves (dedup by command)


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

    # load the persistent accumulator; skip prompts we've already shipped
    store = pickle.load(open(STORE, "rb")) if STORE.exists() else []
    have = {w["command"] for w in store}
    todo = [p for p in PROMPTS if p not in have]
    print(f"FREEFORM + LLM-extractor coherence gate | model={model} | store={len(store)} worlds | "
          f"{len(todo)}/{len(PROMPTS)} new prompts | {workers} workers | up to {cfg.max_repairs+1} loops\n",
          flush=True)

    results = [None] * len(todo)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_one, p, cfg, client): i for i, p in enumerate(todo)}
        done = 0
        for f in as_completed(futs):
            i = futs[f]
            try:
                results[i] = f.result()
            except Exception as e:
                results[i] = {"command": todo[i], "shipped": False, "attempts": 0,
                              "reject_stage": "exception", "reject_reason": f"{type(e).__name__}: {e}",
                              "solution_len": 0, "demanded": [], "coherence": {},
                              "_level": None, "_witness": []}
            done += 1
            r = results[i]
            print(f"  [{done:>2}/{len(todo)}] {'SHIP' if r['shipped'] else 'rej '} "
                  f"loops={r['attempts']:<2} {r['command'][:46]:<48} "
                  f"{('' if r['shipped'] else r['reject_stage'] or '')}", flush=True)

    ship = sum(1 for r in results if r["shipped"])
    sp = usage.snapshot()

    # append new ships to the persistent store (dedup by command)
    for r in results:
        if r["shipped"]:
            store.append({"command": r["command"], "level": r["_level"], "witness": r["_witness"]})
    pickle.dump(store, open(STORE, "wb"))
    # the renderer reads the FULL cumulative set
    with open("/tmp/freeform_shipped.pkl", "wb") as fh:
        pickle.dump(store, fh)

    # data report for THIS wave (drop the heavy level objects from JSON)
    report = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    (OUT / "report_wave.json").write_text(json.dumps({
        "model": model, "new_prompts": len(todo), "shipped_this_wave": ship,
        "store_total": len(store),
        "ship_rate": round(100 * ship / max(1, len(todo)), 1),
        "cost_usd": round(sp.get("total_cost", 0), 3), "calls": sp.get("total_calls", 0),
        "results": report,
    }, indent=2))

    print(f"\n{'='*70}\nWAVE SHIP: {ship}/{len(todo)} ({100*ship//max(1,len(todo))}%)  "
          f"| STORE TOTAL: {len(store)} worlds  | spend ${sp.get('total_cost',0):.3f}  "
          f"calls={sp.get('total_calls',0)}", flush=True)
    print(f"report -> {OUT/'report_wave.json'}   worlds -> {STORE} ({len(store)} total)", flush=True)
    # quick reject breakdown
    from collections import Counter
    rej = Counter(r["reject_stage"] for r in results if not r["shipped"])
    if rej:
        print("rejects:", dict(rej), flush=True)


if __name__ == "__main__":
    main(sys.argv)

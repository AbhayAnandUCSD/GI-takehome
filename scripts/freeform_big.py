#!/usr/bin/env python
"""Freeform accuracy with coherence IN the loop, run in PARALLEL.

The offline keyword parser is a dumb reproducibility floor. This measures the real
question: can an LLM freeform *coherent* (load-bearing) worlds — put the coherence
gate INSIDE the repair loop so the model is told "your guard is cosmetic, fix it"
and re-draws. Runs prompts concurrently (thread pool) so a frontier model is fast in
wall-clock. Saves every shipped world (level + oracle witness) for rendering.

    python scripts/freeform_big.py gpt-5.6-terra 20 12   # model, n_prompts, workers
"""
import dataclasses, json, sys, pickle
from concurrent.futures import ThreadPoolExecutor
from certgym.config import RunConfig
from certgym.generation.freeform import (
    FREEFORM_SYSTEM, build_freeform_prompt, parse_freeform, structural_repair, FreeformParseError)
from certgym.generation.llm_client import LLMClient, LLMError
from certgym.generation.feedback import describe_failure
from certgym.checks.pipeline import certify
from certgym.engine.registry import engine_for
from certgym.oracle.registry import oracle_for
from certgym.dsl.schema import Substrate
from certgym.generation import usage

PROMPTS = [
 "a twisty maze to the exit",
 "grab the key and unlock the door",
 "two keys and two locked doors then reach the exit",
 "shove the crate onto the plate",
 "push the boxes out of the way to reach the exit",
 "dodge the deadly lava to reach the exit",
 "collect all the gems then reach the exit",
 "carry the package to the drop point across the room",
 "a guard patrols the corridor guarding the key to the exit",
 "a guard blocks the key, then reach the exit",
 "a robber hunts you across the open field to the exit",
 "use the teleporter to reach the sealed exit",
 "cross the icy slippery frozen maze to the exit",
 "reach the turret and shoot the switch across the lava, then reach the exit",
 "press the button to open the gate then reach the goal",
 "three rooms connected by doors to the goal",
 "a brutal lava maze with two keys and a patrol",
 "shoot the switch, then grab the key, then reach the exit",
 "a guard blocks the key AND lava guards the exit",
 "three walls boxing in a guard you must sneak around to the exit",
]


def freeform_coherent(cmd, cfg, client):
    """One prompt: freeform draw -> structural_repair -> certify(WITH coherence) -> feedback -> retry."""
    EC = engine_for(Substrate.GRID)
    ORC = oracle_for(Substrate.GRID)      # fresh per task (thread-safe)
    feedback = None
    lvl = cert = None
    for attempt in range(cfg.max_repairs + 1):
        try:
            raw = client.complete(system=FREEFORM_SYSTEM, user=build_freeform_prompt(cmd, feedback))
        except LLMError:
            feedback = "The previous attempt produced no usable output. Draw the grid + JSON line."
            cert = None
            continue
        try:
            lvl = parse_freeform(raw, seed=0)
        except FreeformParseError as e:
            feedback = str(e); cert = None
            continue
        lvl, _ = structural_repair(lvl)
        cert = certify(lvl, EC, ORC, cfg, command=cmd)   # coherence ON
        if cert.shipped:
            return cmd, True, attempt + 1, lvl, cert
        feedback = describe_failure(cert)
    return cmd, False, cfg.max_repairs + 1, lvl, cert


def main(argv):
    model = argv[1] if len(argv) > 1 else "gpt-5.6-terra"
    n = int(argv[2]) if len(argv) > 2 else len(PROMPTS)
    workers = int(argv[3]) if len(argv) > 3 else 10
    cfg = dataclasses.replace(RunConfig(), model=model, offline=False, max_repairs=5)
    client = LLMClient(cfg)
    prompts = PROMPTS[:n]
    print(f"FREEFORM + coherence-in-loop | model={model} | {len(prompts)} prompts | {workers} workers | up to {cfg.max_repairs+1} loops\n", flush=True)

    results = [None] * len(prompts)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(freeform_coherent, p, cfg, client): i for i, p in enumerate(prompts)}
        from concurrent.futures import as_completed
        for f in as_completed(futs):
            i = futs[f]
            try:
                results[i] = f.result()
            except Exception as e:
                results[i] = (prompts[i], False, 0, None, None)
                print(f"  ERR {prompts[i][:40]}: {type(e).__name__}", flush=True)

    print(f"{'prompt':<56}{'ship':<6}{'loops':<7}reject-if-failed", flush=True)
    ship = 0
    saved = []
    for cmd, ok, loops, lvl, cert in results:
        if ok:
            ship += 1
            saved.append({"command": cmd, "level": lvl, "witness": [a.value for a in (cert.witness or [])]})
        rej = "" if ok else (f"{cert.reject_stage}:{(cert.reject_reason or '')[:30]}" if cert else "no-cert")
        print(f"{cmd[:56]:<56}{('Y' if ok else 'n'):<6}{str(loops):<7}{rej}", flush=True)

    sp = usage.snapshot()
    print(f"\nCOHERENT-SHIP: {ship}/{len(prompts)} ({100*ship//max(1,len(prompts))}%) | model={model} | spend ${sp.get('total_cost',0):.3f} calls={sp.get('total_calls',0)}", flush=True)
    # persist the shipped worlds for rendering
    with open("/tmp/freeform_shipped.pkl", "wb") as fh:
        pickle.dump(saved, fh)
    print(f"saved {len(saved)} shipped worlds -> /tmp/freeform_shipped.pkl", flush=True)


if __name__ == "__main__":
    main(sys.argv)

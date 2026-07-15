#!/usr/bin/env python
"""Generate 30 TOUGH freeform worlds with the conversational verify loop, render them, and build a
self-contained HTML gallery to browse on localhost (prompt + oracle-play GIF + coherence status).

    python scripts/freeform_showcase.py gpt-5.6-terra 12    # model, workers
    python -m http.server 8123 -d outputs/freeform_showcase # then open http://127.0.0.1:8123
"""
import base64, dataclasses, sys, html
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from PIL import Image
from certgym.config import RunConfig
from certgym.generation.freeform import generate_and_certify_freeform
from certgym.generation.llm_client import LLMClient
from certgym.generation import usage
from certgym.engine.grid.engine import GridEngine
from certgym.engine.types import Action
from certgym.recording.recorder import record_actions
from certgym.recording.gif import save_gif
from certgym.dsl.schema import derive_mechanics

OUT = Path("outputs/freeform_showcase"); OUT.mkdir(parents=True, exist_ok=True)

PROMPTS = [
 "a sprawling twisty maze with dead ends to the exit",
 "grab the brass key and unlock the vault door",
 "two keys and two locked doors guard the throne, then reach it",
 "shove the boulder onto the pressure plate to open the way",
 "push the crates aside to clear a path to the exit",
 "wade around the deadly lava moat to reach the idol",
 "collect every gem scattered across the chambers",
 "carry the fragile orb to the altar across the hall",
 "sneak past the patrolling sentry guarding the key, then escape",
 "a hunter stalks you across the open arena to the exit",
 "the only way across the chasm is the teleporter",
 "slide across the frozen lake to the far shore",
 "slog through the swamp mud to the ruins",
 "reach the turret and snipe the switch across the lava, then escape",
 "hit the button to drop the portcullis, then reach the goal",
 "three rooms, each with a patrol, one exit",
 "a dungeon: find the key, open the cell, then flee past the guard",
 "shoot the switch, grab the key, then reach the exit",
 "three walls box in a guard you must sneak around to the loot",
 "a heist: snipe the alarm switch, then flee to the getaway car",
 "a brutal lava labyrinth with a homing chaser",
 "cross the icy bridge over the lava to the exit",
 "push the crate onto the plate while dodging the patrol",
 "gather all the orbs in the mud-flooded caverns",
 "a spaceship: hit the airlock button, then reach the escape pod",
 "a switch sealed behind lava opens the gate to the treasure",
 "navigate the corridor maze avoiding two patrols to the vault",
 "the goal is walled off — teleport in and grab it",
 "a fortress: two keyed gates and a guard before the throne",
 "a frozen cavern: slide past the chaser to the exit",
]


def _slug(s): return "".join(c if c.isalnum() else "-" for c in s.lower())[:40].strip("-")


def main(argv):
    model = argv[1] if len(argv) > 1 else "gpt-5.6-terra"
    workers = int(argv[2]) if len(argv) > 2 else 12
    cfg = dataclasses.replace(RunConfig(), model=model, offline=False, max_repairs=6)
    client = LLMClient(cfg)
    print(f"freeform showcase | model={model} | {len(PROMPTS)} prompts | {workers} workers | conversational loop (<= {cfg.max_repairs+1})\n", flush=True)

    results = [None] * len(PROMPTS)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(generate_and_certify_freeform, p, cfg, 0, client, True): i for i, p in enumerate(PROMPTS)}
        done = 0
        for f in as_completed(futs):
            i = futs[f]; done += 1
            try:
                results[i] = f.result()
            except Exception as e:
                results[i] = None
                print(f"  [{done}/{len(PROMPTS)}] ERR {PROMPTS[i][:40]}: {type(e).__name__}", flush=True)
            r = results[i]
            if r is not None:
                print(f"  [{done}/{len(PROMPTS)}] {'SHIP' if r.shipped else 'fail'} ({r.attempts+1} loops) {PROMPTS[i][:44]}", flush=True)

    cards, ship = [], 0
    for i, r in enumerate(results):
        prompt = PROMPTS[i]
        if r is None or not r.shipped:
            reason = (r.reject_reason[:50] if r else "error") if r else "error"
            cards.append(("fail", prompt, None, f"rejected: {html.escape(reason)}", r.attempts + 1 if r else 0, ""))
            continue
        ship += 1
        try:
            traj = record_actions(GridEngine, r.level, [Action(a.value) for a in r.cert.witness])
            slug = _slug(prompt)
            gp = OUT / f"{i:02d}_{slug}.gif"
            save_gif(traj.frames, gp, fps=6)
            b64 = base64.b64encode(gp.read_bytes()).decode()
            mechs = ", ".join(m.value for m in derive_mechanics(r.level)) or "nav"
            coh = getattr(r.cert.coherence, "ok", None)
            cards.append(("ship", prompt, b64, mechs, r.attempts + 1, "coherent" if coh else "shipped"))
        except Exception as e:
            cards.append(("fail", prompt, None, f"render err {type(e).__name__}", r.attempts + 1, ""))

    # HTML gallery
    tiles = []
    for kind, prompt, b64, sub, loops, badge in cards:
        img = (f'<img src="data:image/gif;base64,{b64}" style="width:100%;image-rendering:pixelated;border-radius:8px 8px 0 0"/>'
               if b64 else '<div style="aspect-ratio:1.3;display:flex;align-items:center;justify-content:center;color:#a5301f;background:#1c1108;border-radius:8px 8px 0 0">rejected</div>')
        border = "#3a6b34" if kind == "ship" else "#5f1a11"
        meta = f'<span style="color:#c9a24a">{loops} loop{"s" if loops!=1 else ""}</span>' + (f' · <span style="color:#4a8a3f">{badge}</span>' if badge else '')
        tiles.append(
            f'<figure style="margin:0;background:#22190f;border:1px solid {border};border-radius:10px;overflow:hidden">'
            f'{img}<figcaption style="padding:9px 11px">'
            f'<div style="font-size:13px;color:#efe6d2;line-height:1.35">{html.escape(prompt)}</div>'
            f'<div style="font-size:11px;color:#8a6a34;margin-top:5px">{html.escape(sub)}</div>'
            f'<div style="font-size:11px;margin-top:3px">{meta}</div></figcaption></figure>')
    sp = usage.snapshot()
    header = (f'<div style="font-family:Cinzel,serif;color:#e6c778;font-size:26px">Freeform · {model}</div>'
              f'<div style="color:#c9a24a;margin:6px 0 20px">{ship}/{len(PROMPTS)} shipped coherent · conversational verify loop · spend ${sp.get("total_cost",0):.2f}</div>')
    page = ('<body style="margin:0;background:#15100b;font-family:EB Garamond,Georgia,serif;padding:28px">'
            + header
            + '<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:18px">'
            + "".join(tiles) + "</div></body>")
    (OUT / "index.html").write_text(page)
    print(f"\nSHIPPED {ship}/{len(PROMPTS)} coherent | spend ${sp.get('total_cost',0):.3f} | gallery -> {OUT/'index.html'}", flush=True)


if __name__ == "__main__":
    main(sys.argv)

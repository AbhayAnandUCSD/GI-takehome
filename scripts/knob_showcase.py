#!/usr/bin/env python
"""The KNOB path (deterministic keyword mock -> materialize -> certify) on the SAME 30 prompts as
the freeform showcase, rendered into a gallery for side-by-side comparison.

    python scripts/knob_showcase.py            # offline keyword mock (instant, free, reproducible)
    python scripts/knob_showcase.py gpt-5.6-terra   # LLM-knobs (the model emits typed knobs)
"""
import base64, dataclasses, sys, html
from pathlib import Path
from certgym.config import RunConfig
from certgym.generation.repair import generate_and_certify
from certgym.engine.registry import engine_for
from certgym.engine.types import Action
from certgym.recording.recorder import record_actions
from certgym.dsl.schema import Substrate, derive_mechanics
from certgym.recording.gif import save_gif
from freeform_showcase import PROMPTS           # the identical 30 prompts (scripts/ is on sys.path)

OUT = Path("outputs/knob_showcase"); OUT.mkdir(parents=True, exist_ok=True)


def _slug(s): return "".join(c if c.isalnum() else "-" for c in s.lower())[:40].strip("-")


def main(argv):
    model = argv[1] if len(argv) > 1 else None       # None => offline keyword mock
    cfg = RunConfig() if model is None else dataclasses.replace(RunConfig(), model=model, offline=False)
    label = "offline keyword mock" if model is None else f"LLM-knobs · {model}"
    EC = engine_for(Substrate.GRID)
    workers = int(argv[2]) if len(argv) > 2 else (1 if model is None else 12)
    print(f"knob showcase | {label} | {len(PROMPTS)} prompts | {workers} workers\n", flush=True)

    from concurrent.futures import ThreadPoolExecutor, as_completed
    results = [None] * len(PROMPTS)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(generate_and_certify, p, cfg, 0): i for i, p in enumerate(PROMPTS)}
        done = 0
        for f in as_completed(futs):
            i = futs[f]; done += 1
            try:
                results[i] = f.result()
            except Exception as e:
                results[i] = e
            r = results[i]
            print(f"  [{done}/{len(PROMPTS)}] {'SHIP' if getattr(r,'shipped',False) else 'fail'} {PROMPTS[i][:44]}", flush=True)

    cards, ship = [], 0
    for i, prompt in enumerate(PROMPTS):
        g = results[i]
        if not hasattr(g, "shipped"):
            cards.append(("fail", prompt, None, f"err {type(g).__name__}", 0)); continue
        if not g.shipped:
            cards.append(("fail", prompt, None, f"rejected: {html.escape((g.cert.reject_reason or g.cert.reject_stage or '')[:44])}", g.attempts + 1)); continue
        ship += 1
        try:
            traj = record_actions(EC, g.level, [Action(a.value) for a in g.cert.witness])
            gp = OUT / f"{i:02d}_{_slug(prompt)}.gif"; save_gif(traj.frames, gp, fps=6)
            b64 = base64.b64encode(gp.read_bytes()).decode()
            mechs = ", ".join(m.value for m in derive_mechanics(g.level)) or "nav"
            cards.append(("ship", prompt, b64, f"{g.spec.objective.type.value} · {mechs}", g.attempts + 1))
        except Exception as e:
            cards.append(("fail", prompt, None, f"render err {type(e).__name__}", g.attempts + 1))

    tiles = []
    for kind, prompt, b64, sub, loops in cards:
        img = (f'<img src="data:image/gif;base64,{b64}" style="width:100%;image-rendering:pixelated;border-radius:8px 8px 0 0"/>'
               if b64 else '<div style="aspect-ratio:1.3;display:flex;align-items:center;justify-content:center;color:#a5301f;background:#1c1108;border-radius:8px 8px 0 0">rejected</div>')
        border = "#3a6b34" if kind == "ship" else "#5f1a11"
        tiles.append(
            f'<figure style="margin:0;background:#22190f;border:1px solid {border};border-radius:10px;overflow:hidden">'
            f'{img}<figcaption style="padding:9px 11px">'
            f'<div style="font-size:13px;color:#efe6d2;line-height:1.35">{html.escape(prompt)}</div>'
            f'<div style="font-size:11px;color:#8a6a34;margin-top:5px">{html.escape(sub)}</div></figcaption></figure>')
    header = (f'<div style="font-family:Cinzel,serif;color:#e6c778;font-size:26px">Knob path · {label}</div>'
              f'<div style="color:#c9a24a;margin:6px 0 20px">{ship}/{len(PROMPTS)} shipped coherent · load-bearing by construction</div>')
    (OUT / "index.html").write_text(
        '<body style="margin:0;background:#15100b;font-family:EB Garamond,Georgia,serif;padding:28px">'
        + header + '<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:18px">'
        + "".join(tiles) + "</div></body>")
    print(f"\nKNOB SHIPPED {ship}/{len(PROMPTS)} | gallery -> {OUT/'index.html'}", flush=True)


if __name__ == "__main__":
    main(sys.argv)

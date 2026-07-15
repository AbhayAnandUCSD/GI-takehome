#!/usr/bin/env python
"""Render the shipped freeform worlds (from /tmp/freeform_shipped.pkl) into GIFs +
a montage PNG + a self-contained HTML gallery so we can SEE what freeform produced."""
import base64, io, pickle, sys
from pathlib import Path
import numpy as np
from PIL import Image
from certgym.engine.grid.engine import GridEngine
from certgym.engine.types import Action
from certgym.recording.recorder import record_actions
from certgym.recording.gif import save_gif

OUT = Path("outputs/freeform_terra_gallery")
OUT.mkdir(parents=True, exist_ok=True)


def _slug(s): return "".join(c if c.isalnum() else "-" for c in s.lower())[:36].strip("-")


def main():
    shipped = pickle.load(open("/tmp/freeform_shipped.pkl", "rb"))
    print(f"rendering {len(shipped)} shipped freeform worlds...")
    cards, first_frames = [], []
    for i, w in enumerate(shipped):
        lvl = w["level"]
        acts = [Action(a) for a in w["witness"]]
        traj = record_actions(GridEngine, lvl, acts)
        slug = _slug(w["command"])
        # oracle-play GIF
        gif_path = OUT / f"{i:02d}_{slug}.gif"
        save_gif(traj.frames, gif_path, fps=6)
        # level png (first frame)
        Image.fromarray(traj.frames[0]).save(OUT / f"{i:02d}_{slug}.png")
        first_frames.append(traj.frames[0])
        b64 = base64.b64encode(gif_path.read_bytes()).decode()
        cards.append(f'<figure style="margin:0"><img src="data:image/gif;base64,{b64}" '
                     f'style="width:100%;border:1px solid #493916;border-radius:8px;image-rendering:pixelated"/>'
                     f'<figcaption style="font-size:12px;color:#c9a24a;margin-top:6px">{w["command"]}</figcaption></figure>')
        print(f"  [{i}] {w['command'][:50]}  ({len(traj.frames)} frames)")

    # montage PNG (grid of first frames) for quick viewing
    pad = 6
    hmax = max(f.shape[0] for f in first_frames)
    wmax = max(f.shape[1] for f in first_frames)
    cols = 3
    rows = (len(first_frames) + cols - 1) // cols
    canvas = np.full(((hmax + pad) * rows + pad, (wmax + pad) * cols + pad, 3), 24, np.uint8)
    for i, f in enumerate(first_frames):
        r, c = divmod(i, cols)
        y, x = pad + r * (hmax + pad), pad + c * (wmax + pad)
        canvas[y:y + f.shape[0], x:x + f.shape[1]] = f
    Image.fromarray(canvas).save(OUT / "montage.png")

    html = (f"<h2 style='font-family:sans-serif;color:#e6c778'>Freeform (gpt-5.6-terra) — "
            f"{len(shipped)} certified worlds · LLM requirement extractor in the gate</h2>"
            "<div style='display:grid;grid-template-columns:repeat(3,1fr);gap:16px;background:#15100b;padding:16px'>"
            + "".join(cards) + "</div>")
    (OUT / "gallery.html").write_text(html)
    print(f"\nmontage -> {OUT/'montage.png'}\ngallery -> {OUT/'gallery.html'}")


if __name__ == "__main__":
    main()

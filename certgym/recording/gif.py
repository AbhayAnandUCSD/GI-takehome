"""GIF export for recorded trajectories.

Two products:
  * ``save_gif`` — a single run's frames as an animated GIF.
  * ``side_by_side`` — two runs (e.g. oracle vs. agent) stacked horizontally with
    a captioned header, padded to equal length. This is the qualitative diff you
    eyeball to see where an agent diverges from the certified solution.
"""

from __future__ import annotations

import os
from typing import List, Tuple

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from .recorder import Trajectory


def _ensure_parent(path) -> None:
    parent = os.path.dirname(os.path.abspath(str(path)))
    if parent:
        os.makedirs(parent, exist_ok=True)


def save_gif(frames: List[np.ndarray], path, fps: int = 6) -> None:
    """Write ``frames`` (each (H, W, 3) uint8) as an animated GIF at ``path``."""
    if not frames:
        raise ValueError("save_gif: no frames to write")
    _ensure_parent(path)
    prepared = [np.asarray(f, dtype=np.uint8) for f in frames]
    duration = 1.0 / float(fps) if fps > 0 else 0.1
    imageio.mimsave(str(path), prepared, duration=duration, loop=0)


def _label_bar(width: int, text_left: str, text_right: str, height: int = 18) -> np.ndarray:
    """A dark caption strip of the given width with two left/right-justified labels."""
    bar = Image.new("RGB", (max(width, 1), height), (24, 24, 28))
    draw = ImageDraw.Draw(bar)
    draw.text((4, 4), str(text_left), fill=(235, 235, 235))
    half = max(width // 2, 1)
    draw.text((half + 4, 4), str(text_right), fill=(235, 235, 235))
    return np.asarray(bar, dtype=np.uint8)


def _frame_at(traj_frames: List[np.ndarray], idx: int) -> np.ndarray:
    """Frame ``idx``, or the last frame if ``idx`` is past the end (pad-by-repeat)."""
    if not traj_frames:
        raise ValueError("side_by_side: a trajectory has no frames")
    if idx >= len(traj_frames):
        return np.asarray(traj_frames[-1], dtype=np.uint8)
    return np.asarray(traj_frames[idx], dtype=np.uint8)


def side_by_side(
    left: Trajectory,
    right: Trajectory,
    path,
    labels: Tuple[str, str] = ("oracle", "agent"),
    fps: int = 6,
    gap: int = 8,
) -> None:
    """Stack ``left`` and ``right`` runs horizontally into one captioned GIF."""
    lframes, rframes = left.frames, right.frames
    if not lframes or not rframes:
        raise ValueError("side_by_side: both trajectories must have frames")

    n = max(len(lframes), len(rframes))

    # Normalize each side to a common height so hstack works even if the two runs
    # rendered at slightly different sizes.
    lh = max(f.shape[0] for f in lframes)
    rh = max(f.shape[0] for f in rframes)
    h = max(lh, rh)
    lw = max(f.shape[1] for f in lframes)
    rw = max(f.shape[1] for f in rframes)

    def _fit(frame: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        fr = np.asarray(frame, dtype=np.uint8)
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        fh = min(fr.shape[0], target_h)
        fw = min(fr.shape[1], target_w)
        canvas[:fh, :fw] = fr[:fh, :fw]
        return canvas

    total_w = lw + gap + rw
    gap_col = np.full((h, gap, 3), 40, dtype=np.uint8)
    bar = _label_bar(total_w, labels[0], labels[1])

    out_frames: List[np.ndarray] = []
    for i in range(n):
        lf = _fit(_frame_at(lframes, i), h, lw)
        rf = _fit(_frame_at(rframes, i), h, rw)
        row = np.hstack([lf, gap_col, rf])
        combined = np.vstack([bar, row])
        out_frames.append(combined)

    save_gif(out_frames, path, fps=fps)

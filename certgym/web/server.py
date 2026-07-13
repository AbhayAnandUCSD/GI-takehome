"""HTTP layer for the certgym web UI — stdlib only (no Flask/FastAPI).

Three JSON endpoints wrap the harness; everything is same-origin so there is no
CORS to worry about:

  POST /api/generate     {prompt, offline, seed} -> spec + certify funnel + the
                         certified oracle solution as base64-PNG frames.
  POST /api/play/reset   {session}               -> a fresh playable engine, initial frame.
  POST /api/play/step    {session, action}       -> step the human's engine, new frame + status.

Frames are the existing `render_frame` output (32px icon tiles) encoded as PNG
data URLs. Per-prompt state (the concrete Level + a live engine for human play)
lives in a small LRU-capped, lock-guarded in-memory store keyed by a session id.
"""

from __future__ import annotations

import base64
import dataclasses
import io
import json
import threading
import traceback
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

_HTML = (Path(__file__).parent / "index.html").read_text()

# session_id -> {"level", "engine_cls", "human", "steps"}. Capped LRU so a long-
# running server can't grow without bound.
_SESSIONS: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_SESSIONS_CAP = 32
_LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _png_b64(frame) -> str:
    """(H,W,3) uint8 ndarray -> a `data:image/png;base64,...` URL."""
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _put_session(sid: str, data: Dict[str, Any]) -> None:
    with _LOCK:
        _SESSIONS[sid] = data
        _SESSIONS.move_to_end(sid)
        while len(_SESSIONS) > _SESSIONS_CAP:
            _SESSIONS.popitem(last=False)


def _get_session(sid: str) -> Dict[str, Any]:
    with _LOCK:
        sess = _SESSIONS.get(sid)
        if sess is not None:
            _SESSIONS.move_to_end(sid)
        return sess


# --------------------------------------------------------------------------- #
# endpoint logic (kept import-light so the module is cheap to import for tests)
# --------------------------------------------------------------------------- #
def generate(body: Dict[str, Any]) -> Dict[str, Any]:
    from ..config import RunConfig
    from ..dsl.schema import Substrate, derive_mechanics
    from ..engine.registry import engine_for
    from ..generation.mock import wants_dungeon, wants_physics
    from ..generation.repair import generate_and_certify
    from ..recording.recorder import record_actions

    prompt = str(body.get("prompt", "")).strip()
    if not prompt:
        return {"ok": False, "error": "empty prompt"}
    offline = bool(body.get("offline", True))
    try:
        seed = int(body.get("seed", 0))
    except (TypeError, ValueError):
        seed = 0

    # substrate: explicit selector wins; "auto" (default) routes dungeon prompts.
    want = str(body.get("substrate", "auto")).lower()
    if want == "physics_dungeon":
        substrate = Substrate.PHYSICS_DUNGEON
    elif want == "dungeon":
        substrate = Substrate.DUNGEON
    elif want == "grid":
        substrate = Substrate.GRID
    elif wants_dungeon(prompt):
        substrate = Substrate.PHYSICS_DUNGEON if wants_physics(prompt) else Substrate.DUNGEON
    else:
        substrate = Substrate.GRID

    cfg = dataclasses.replace(RunConfig(), offline=offline, seed=seed)
    r = generate_and_certify(prompt, cfg, seed=seed, substrate=substrate)

    funnel = [
        {
            "stage": s.stage,
            "passed": bool(s.passed),
            "costMs": round(s.cost_ms, 1),
            "reason": s.detail.get("reason", ""),
        }
        for s in r.cert.stages
    ]

    out: Dict[str, Any] = {
        "ok": True,
        "shipped": bool(r.shipped),
        "prompt": prompt,
        "seed": seed,
        "offline": offline,
        "attempts": r.attempts,
        "funnel": funnel,
        "objective": r.spec.objective.type.value,
        "template": r.spec.generator.template.value,
        "substrate": substrate.value,
    }

    if not r.shipped:
        out.update(
            {
                "rejectStage": r.cert.reject_stage,
                "rejectReason": r.cert.reject_reason,
            }
        )
        return out

    engine_cls = engine_for(r.spec.substrate)
    eng = engine_cls.instantiate(r.level)
    eng.reset()
    traj = record_actions(engine_cls, r.level, r.cert.witness)
    mechanics = [m.value for m in derive_mechanics(r.level)] or ["nav"]

    sid = uuid.uuid4().hex
    _put_session(sid, {"level": r.level, "engine_cls": engine_cls, "human": None, "steps": 0})

    # width/height differ by substrate (grid = tile counts; physics = pixel world);
    # the frontend sizes the canvas from the frame's own pixels, so this is a label.
    lv = r.level
    if hasattr(lv, "width") and hasattr(lv, "height"):
        disp_w, disp_h = lv.width, lv.height
    else:
        disp_w, disp_h = int(getattr(lv, "world_w", 0)), int(getattr(lv, "world_h", 0))

    out.update(
        {
            "session": sid,
            "width": disp_w,
            "height": disp_h,
            "horizon": getattr(r.level, "horizon", r.spec.horizon),
            "mechanics": mechanics,
            "solutionLen": r.cert.solution_len,
            "ascii": eng.ascii(),
            "solveFrames": [_png_b64(f) for f in traj.frames],
            "solveSuccess": bool(traj.success),
        }
    )
    if getattr(r.level, "rooms", None) is not None:  # any progression (grid or physics dungeon)
        # per-frame room index so the UI can show "Room i/N" as the solve animates
        out["nRooms"] = len(r.level.rooms)
        out["frameRooms"] = _witness_room_track(engine_cls, r.level, r.cert.witness)
    return out


def _witness_room_track(engine_cls, level, witness):
    """The active-room index at each recorded frame (len == len(frames))."""
    eng = engine_cls.instantiate(level)
    eng.reset()
    track = [eng.active]
    for a in witness:
        sr = eng.step(a)
        track.append(eng.active)
        if sr.done:
            break
    return track


def play_reset(body: Dict[str, Any]) -> Dict[str, Any]:
    sess = _get_session(str(body.get("session", "")))
    if sess is None:
        return {"ok": False, "error": "unknown or expired session — generate a world first"}
    eng = sess["engine_cls"].instantiate(sess["level"])
    eng.reset()
    sess["human"] = eng
    sess["steps"] = 0
    return {"ok": True, "frame": _png_b64(eng.render()), "steps": 0, "done": False}


def play_step(body: Dict[str, Any]) -> Dict[str, Any]:
    from ..engine.types import Action

    sess = _get_session(str(body.get("session", "")))
    if sess is None:
        return {"ok": False, "error": "unknown or expired session — generate a world first"}
    eng = sess.get("human")
    if eng is None:
        return {"ok": False, "error": "call /api/play/reset first"}
    try:
        action = Action(str(body.get("action", "wait")))
    except ValueError:
        return {"ok": False, "error": f"bad action {body.get('action')!r}"}

    sr = eng.step(action)
    sess["steps"] += 1
    resp = {
        "ok": True,
        "frame": _png_b64(eng.render()),
        "done": bool(sr.done),
        "success": bool(eng.is_success()),
        "terminal": bool(eng.is_terminal()),
        "event": sr.event.value,
        "t": sr.info.get("t"),
        "steps": sess["steps"],
        "horizon": eng.level.horizon,
    }
    room = sr.info.get("room")
    if room is not None:  # dungeon: report which room the player is in
        resp["roomIndex"] = room
        resp["nRooms"] = len(getattr(eng, "rooms", []))
    return resp


_ROUTES = {
    "/api/generate": generate,
    "/api/play/reset": play_reset,
    "/api/play/step": play_step,
}


# --------------------------------------------------------------------------- #
# HTTP handler
# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    server_version = "certgym-web/0.1"

    def log_message(self, fmt, *args):  # keep the console quiet-ish
        pass

    def _send_json(self, obj: Dict[str, Any], code: int = 200) -> None:
        payload = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            body = _HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._send_json({"ok": False, "error": "not found"}, code=404)

    def do_POST(self):  # noqa: N802
        route = _ROUTES.get(self.path)
        if route is None:
            self._send_json({"ok": False, "error": "not found"}, code=404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else b"{}"
            body = json.loads(raw or b"{}")
            self._send_json(route(body))
        except Exception as exc:  # noqa: BLE001 — surface any harness error to the UI
            traceback.print_exc()
            self._send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, code=500)


def serve(port: int = 8000, host: str = "127.0.0.1") -> None:
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"certgym web UI  ->  http://{host}:{port}")
    print("(Ctrl-C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye.")
        httpd.shutdown()

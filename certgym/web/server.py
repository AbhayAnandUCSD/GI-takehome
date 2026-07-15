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

# The static frontend bundle lives at the repo root in web/ (the SAME bundle GitHub
# Pages serves). Serving it here means `python -m certgym.web` hosts the exact Pages
# UI *plus* the LLM backend (/api/generate) at the same origin. Fall back to the
# legacy in-package page if the bundle isn't present.
WEB_DIR = Path(__file__).resolve().parents[2] / "web"
_LEGACY_HTML = Path(__file__).parent / "index.html"

_CTYPES = {
    ".html": "text/html; charset=utf-8", ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png",
    ".gif": "image/gif", ".ico": "image/x-icon", ".woff": "font/woff",
    ".woff2": "font/woff2", ".map": "application/json", ".txt": "text/plain; charset=utf-8",
}


def _static_path(url_path: str):
    """Resolve a URL path to a real file inside WEB_DIR (traversal-safe); else None."""
    rel = url_path.lstrip("/") or "index.html"
    if not WEB_DIR.exists():
        return _LEGACY_HTML if rel == "index.html" and _LEGACY_HTML.is_file() else None
    target = (WEB_DIR / rel).resolve()
    try:
        target.relative_to(WEB_DIR.resolve())
    except ValueError:
        return None
    return target if target.is_file() else None


def health() -> Dict[str, Any]:
    """Report whether the LLM path is available (a key is configured server-side)."""
    from ..config import RunConfig

    cfg = RunConfig()
    return {"ok": True, "llm": (not cfg.offline) and bool(cfg.api_key()), "offline": bool(cfg.offline)}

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
def _objective_label(level) -> str:
    """Human-readable win description for a freeform Level (staged quests included)."""
    stages = level.resolved_stages()
    leaves = [leaf for st in stages for leaf in st]
    if len(leaves) == 1:
        return leaves[0].type.value
    return " -> ".join(" & ".join(l.type.value for l in st) for st in stages)


def _generate_offline(prompt: str, seed: int) -> Dict[str, Any]:
    """The deterministic knob path (mock keyword spec -> materialize -> certify), no API key needed.
    Kept for the endpoint tests and as the no-key server fallback; the browser's own in-browser JS
    handles the no-key UI. (Slated for /archive once the requirement extractor goes LLM-based.)"""
    from ..config import RunConfig
    from ..dsl.schema import derive_mechanics
    from ..engine.registry import engine_for
    from ..generation.repair import generate_and_certify
    from ..recording.recorder import record_actions

    cfg = dataclasses.replace(RunConfig(), offline=True, seed=seed)
    r = generate_and_certify(prompt, cfg, seed=seed)
    funnel = [{"stage": s.stage, "passed": bool(s.passed), "costMs": round(s.cost_ms, 1),
               "reason": s.detail.get("reason", "")} for s in r.cert.stages]
    out: Dict[str, Any] = {
        "ok": True, "shipped": bool(r.shipped), "prompt": prompt, "seed": seed, "offline": True,
        "attempts": r.attempts, "funnel": funnel,
        "objective": r.spec.objective.type.value, "template": r.spec.generator.template.value,
    }
    if not r.shipped:
        out.update({"rejectStage": r.cert.reject_stage, "rejectReason": r.cert.reject_reason})
        return out
    engine_cls = engine_for(r.spec.substrate)
    eng = engine_cls.instantiate(r.level); eng.reset()
    traj = record_actions(engine_cls, r.level, r.cert.witness)
    sid = uuid.uuid4().hex
    _put_session(sid, {"level": r.level, "engine_cls": engine_cls, "human": None, "steps": 0})
    out.update({
        "session": sid, "width": r.level.width, "height": r.level.height, "horizon": r.spec.horizon,
        "mechanics": [m.value for m in derive_mechanics(r.level)] or ["nav"],
        "solutionLen": r.cert.solution_len, "ascii": eng.ascii(),
        "solveFrames": [_png_b64(f) for f in traj.frames], "solveSuccess": bool(traj.success),
    })
    return out


# The web UI's LLM path is FREEFORM: the model DRAWS the level (ASCII), a conversational verify loop
# repairs it against the certify gate, and only a SOLVABLE + LOAD-BEARING world ships. The frontend
# sends offline:false when a key is configured (auto-detected via /api/health) and offline:true
# otherwise — so this dispatches to freeform online, the deterministic knob path offline.
def generate(body: Dict[str, Any]) -> Dict[str, Any]:
    import os

    from ..config import RunConfig
    from ..dsl.schema import Substrate, derive_mechanics
    from ..engine.registry import engine_for
    from ..generation.freeform import generate_and_certify_freeform
    from ..generation.llm_client import LLMClient
    from ..recording.recorder import record_actions

    prompt = str(body.get("prompt", "")).strip()
    if not prompt:
        return {"ok": False, "error": "empty prompt"}
    try:
        seed = int(body.get("seed", 0))
    except (TypeError, ValueError):
        seed = 0
    if bool(body.get("offline", False)):
        return _generate_offline(prompt, seed)

    model = os.environ.get("OPENAI_MODEL") or "gpt-5.6-terra"
    cfg = dataclasses.replace(RunConfig(), offline=False, seed=seed, model=model, max_repairs=6,
                              gate_coherence_llm=True)
    client = LLMClient(cfg)
    if not client.available:
        return {"ok": False,
                "error": "freeform needs OPENAI_API_KEY set server-side (offline uses the in-browser demo)"}

    r = generate_and_certify_freeform(prompt, cfg, seed, client, hybrid=True)

    # r.cert is None only if it never reached certify (LLM/parse failure) — degrade gracefully.
    funnel = [
        {"stage": s.stage, "passed": bool(s.passed),
         "costMs": round(s.cost_ms, 1), "reason": s.detail.get("reason", "")}
        for s in (r.cert.stages if r.cert is not None else [])
    ]

    out: Dict[str, Any] = {
        "ok": True,
        "shipped": bool(r.shipped),
        "prompt": prompt,
        "seed": seed,
        "offline": False,
        "attempts": r.attempts,
        "funnel": funnel,
        "objective": _objective_label(r.level) if r.level is not None else "?",
        "template": "freeform",
        "model": model,
    }

    if not r.shipped:
        out.update({"rejectStage": r.reject_stage, "rejectReason": r.reject_reason})
        return out

    engine_cls = engine_for(Substrate.GRID)
    eng = engine_cls.instantiate(r.level)
    eng.reset()
    traj = record_actions(engine_cls, r.level, r.cert.witness)
    mechanics = [m.value for m in derive_mechanics(r.level)] or ["nav"]

    sid = uuid.uuid4().hex
    _put_session(sid, {"level": r.level, "engine_cls": engine_cls, "human": None, "steps": 0})

    out.update(
        {
            "session": sid,
            "width": r.level.width,
            "height": r.level.height,
            "horizon": r.level.horizon,
            "mechanics": mechanics,
            "solutionLen": r.cert.solution_len,
            "ascii": eng.ascii(),
            "solveFrames": [_png_b64(f) for f in traj.frames],
            "solveSuccess": bool(traj.success),
        }
    )
    return out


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
    return {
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
        if path == "/api/health":
            self._send_json(health())
            return
        if path == "/":
            path = "/index.html"
        fp = _static_path(path)
        if fp is None:
            self._send_json({"ok": False, "error": "not found"}, code=404)
            return
        body = fp.read_bytes()
        ctype = _CTYPES.get(fp.suffix.lower(), "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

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

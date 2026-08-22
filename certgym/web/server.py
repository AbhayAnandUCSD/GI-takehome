"""HTTP layer for the Book of Worlds web UI — stdlib only (no Flask/FastAPI).

JSON endpoints wrap the harness; everything is same-origin so there is no CORS to worry
about. Only /api/generate needs a key or spends money — the play surface is free, which is
what makes it usable as an agent socket:

  POST /api/generate     {prompt, offline, seed} -> spec + certify funnel + the
                         certified oracle solution as base64-PNG frames.  COSTS MONEY.
  POST /api/play/catalog {}                      -> every pre-certified corpus world.
  POST /api/play/new     {id}                    -> a session on one of them. FREE, no key.
  POST /api/play/reset   {session}               -> a fresh playable engine, initial frame.
  POST /api/play/step    {session, action(s)}    -> step the engine, new frame + status.

The last four are the "bring your own policy" path: catalog -> new -> reset -> step is a
frames-in, actions-out loop over plain JSON, so a policy in any language can play a
certified world without importing certgym or holding an API key.

Frames are the existing `render_frame` output (32px icon tiles) encoded as PNG
data URLs. Per-prompt state (the concrete Level + a live engine for human play)
lives in a small LRU-capped, lock-guarded in-memory store keyed by a session id.
"""

from __future__ import annotations

import base64
import dataclasses
import datetime
import io
import json
import os
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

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
    llm = bool(cfg.api_key())
    b = budget_status()
    if llm and _over_budget() is not None:
        llm = False       # wallet shut — don't offer a button that can only 429
    return {"ok": True, "llm": llm, "budget": b}


# --------------------------------------------------------------------------- #
# spend caps                                                                  #
# --------------------------------------------------------------------------- #
# /api/generate spends REAL money (~$0.05/attempt, and the repair loop can burn
# several). A public, keyed, unauthenticated endpoint IS a spending endpoint.
#
# NOBODY is limited by COUNT. Not per-IP, not per-minute. Generate as much as you like:
# the dollars are the only thing worth protecting, and a dollar cap protects them
# exactly. A per-IP cooldown used to sit here and was deleted after measuring it — a
# generation takes 45s-4min, so a few-second cooldown can never fire for a sequential
# caller. It only ever looked like security.
#
# Both caps are needed and neither implies the other: $15/day x 30 = $450, so the
# monthly cap binds first; but without a daily one, one bad day spends the month by
# lunchtime.
_DAILY_USD = float(os.environ.get("CERTGYM_DAILY_USD", "15"))
_MONTHLY_USD = float(os.environ.get("CERTGYM_MONTHLY_USD", "300"))
# NOT a rate limit — a server-health valve. The gate is CPU-bound (a complete BFS plus
# one re-solve per mechanic), so unbounded parallel generations just make every one of
# them slower and risk an OOM. 0 disables it entirely.
_GLOBAL_CONCURRENCY = int(os.environ.get("CERTGYM_CONCURRENCY", "0"))
# Spend must OUTLIVE the process. usage.cost() only counts calls THIS process made, so a
# restart (deploy, crash, OOM) silently resets the cap to zero — that is not a cap, it is
# "spend $15 per restart". Persist the ledger.
_SPEND_FILE = Path(os.environ.get("CERTGYM_SPEND_FILE",
                                  str(Path(__file__).resolve().parents[2] / ".spend.json")))

_RL_LOCK = threading.Lock()
_inflight = {"n": 0}
_meter = {"base": 0.0}      # usage.cost() as of the last banked delta


def _utc_day() -> str:
    return datetime.datetime.utcnow().strftime("%Y-%m-%d")


def _seconds_to_utc_midnight() -> int:
    now = datetime.datetime.utcnow()
    nxt = (now + datetime.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, int((nxt - now).total_seconds()))


def _load_spend() -> Dict[str, Any]:
    """The durable ledger, rolled over to today/this month."""
    try:
        d = json.loads(_SPEND_FILE.read_text())
    except Exception:  # noqa: BLE001 — a missing/corrupt ledger must never wedge the server
        d = {}
    day, month = _utc_day(), _utc_day()[:7]
    if d.get("day") != day:
        d["day"], d["day_usd"] = day, 0.0
    if d.get("month") != month:
        d["month"], d["month_usd"] = month, 0.0
    return d


def _bank_spend() -> Dict[str, Any]:
    """Fold whatever usage.cost() accrued since the last call into the durable ledger.

    usage.cost() is a monotonic, process-life meter; this turns it into per-day and
    per-month totals that survive a restart.
    """
    from ..generation import usage

    total = usage.cost()
    d = _load_spend()
    delta = max(0.0, total - _meter["base"])
    if delta:
        _meter["base"] = total
        d["day_usd"] = round(d.get("day_usd", 0.0) + delta, 6)
        d["month_usd"] = round(d.get("month_usd", 0.0) + delta, 6)
    try:
        _SPEND_FILE.write_text(json.dumps(d))
    except Exception:  # noqa: BLE001 — a read-only disk must not break generation
        pass
    return d


def budget_status() -> Dict[str, Any]:
    with _RL_LOCK:
        d = _bank_spend()
    return {"daySpent": round(d.get("day_usd", 0.0), 4), "dayLimit": _DAILY_USD,
            "monthSpent": round(d.get("month_usd", 0.0), 4), "monthLimit": _MONTHLY_USD}


def _over_budget() -> Optional[Dict[str, Any]]:
    b = budget_status()
    if b["monthSpent"] >= _MONTHLY_USD:
        return {"ok": False, "rateLimited": True, "retryAfter": _seconds_to_utc_midnight(),
                "error": "This month's generation budget is spent. The archive is what it built."}
    if b["daySpent"] >= _DAILY_USD:
        return {"ok": False, "rateLimited": True, "retryAfter": _seconds_to_utc_midnight(),
                "error": "Today's generation budget is spent — it resets at midnight UTC. "
                         "The archive below is what it built."}
    return None


def _rate_limit(ip: str) -> Optional[Dict[str, Any]]:
    """None => allowed (and a slot is taken — the caller MUST _rate_release())."""
    deny = _over_budget()
    if deny is not None:
        return deny
    with _RL_LOCK:
        if _GLOBAL_CONCURRENCY and _inflight["n"] >= _GLOBAL_CONCURRENCY:
            return {"ok": False, "rateLimited": True, "retryAfter": 20,
                    "error": "Someone else is conjuring right now — try again in a moment."}
        _inflight["n"] += 1
    return None


def _rate_release() -> None:
    with _RL_LOCK:
        _bank_spend()       # bank what this request spent BEFORE the next check reads it
        _inflight["n"] = max(0, _inflight["n"] - 1)


# session_id -> {"level", "engine_cls", "human", "steps"}. Capped LRU so a long-
# running server can't grow without bound.
#
# The cap must exceed the corpus (50), or the natural benchmark shape — mint a session per
# world, then step them — silently evicts the earliest ones and they come back "unknown or
# expired session" 18 levels in. A session is a Level reference plus one engine, so the
# headroom is cheap; a wrong answer that arrives quietly is not.
_SESSIONS: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_SESSIONS_CAP = 128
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


# The web UI's generation path is FREEFORM: the model DRAWS the level (ASCII), a conversational
# verify loop repairs it against the certify gate, and only a SOLVABLE + LOAD-BEARING world ships.
# Generation is LLM-only, so an OPENAI_API_KEY must be configured server-side.
def generate(body: Dict[str, Any]) -> Dict[str, Any]:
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

    cfg = dataclasses.replace(RunConfig(), seed=seed, max_repairs=6)
    model = cfg.model
    client = LLMClient(cfg)
    if not client.available:
        return {"ok": False,
                "error": "freeform needs OPENAI_API_KEY set server-side (generation is LLM-only)"}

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


_MAX_BATCH = 64


def _play_view(eng, sess) -> Dict[str, Any]:
    """The minimal live state a PNG cannot carry.

    The browser needs the agent's cell to turn a mouse position into an aim vector, and
    the frame is just pixels. Deliberately NOT ``eng.state()``: that embeds the ascii art
    and the full wall/hazard lists on every keystroke, next to a ~30KB image.
    """
    ranged = bool(getattr(eng, "_has_ranged", False))
    turret = getattr(eng, "turret", None)
    return {
        "frame": _png_b64(eng.render()),
        "agent": list(eng.agent),
        "aim": list(eng.aim),
        "aimMax": eng.level.aim_max if ranged else None,   # null <=> non-ranged (hide mouse-aim)
        # The firing station. FIRE only neutralises while agent == turret, so a human who
        # isn't standing on it will click and click and nothing will happen. The frame
        # draws it, but a picture doesn't explain the rule — the UI has to.
        "turret": list(turret) if turret is not None else None,
        "stage": eng.stage,
        "nStages": len(eng.level.resolved_stages()),
        "t": eng.t,
        "horizon": eng.level.horizon,
        "steps": sess["steps"],
        "legal": [a.value for a in eng.action_space()],
    }


def play_reset(body: Dict[str, Any]) -> Dict[str, Any]:
    sess = _get_session(str(body.get("session", "")))
    if sess is None:
        return {"ok": False, "error": "unknown or expired session — POST /api/play/new or /api/generate first"}
    eng = sess["engine_cls"].instantiate(sess["level"])
    eng.reset()
    sess["human"] = eng
    sess["steps"] = 0
    return {"ok": True, "done": False, **_play_view(eng, sess)}


def play_step(body: Dict[str, Any]) -> Dict[str, Any]:
    """Apply one action, or a BATCH of them, and render ONCE.

    Batching is what makes mouse-aim viable over HTTP: dialling the aim to where the
    cursor is costs up to 4*aim_max free AIM_* verbs, and a shot is `[aim..., fire]`.
    One POST, one PNG — not seven. The legacy single ``action`` form is unchanged.
    """
    from ..engine.types import Action

    sess = _get_session(str(body.get("session", "")))
    if sess is None:
        return {"ok": False, "error": "unknown or expired session — POST /api/play/new or /api/generate first"}
    eng = sess.get("human")
    if eng is None:
        return {"ok": False, "error": "call /api/play/reset first"}

    raw = body.get("actions")
    if raw is None:
        raw = [body.get("action", "wait")]
    if not isinstance(raw, list) or not (1 <= len(raw) <= _MAX_BATCH):
        return {"ok": False, "error": f"bad action batch — expected a list of 1..{_MAX_BATCH} verbs"}
    try:
        actions = [Action(str(a)) for a in raw]
    except ValueError:
        return {"ok": False, "error": f"bad action in {raw!r}"}

    # A verb this level does not offer (fire on a maze) is a client bug, not a no-op:
    # say so rather than silently burning a tick.
    legal = set(eng.action_space())
    illegal = [a.value for a in actions if a not in legal]
    if illegal:
        return {"ok": False, "error": f"bad action {illegal[0]!r} — not legal on this level"}

    events: list = []
    sr = None
    for a in actions:
        sr = eng.step(a)
        sess["steps"] += 1
        events.append(sr.event.value)
        if sr.done:                       # win / death / horizon — drop the rest of the batch
            break

    return {
        "ok": True,
        "done": bool(sr.done),
        "success": bool(eng.is_success()),
        "terminal": bool(eng.is_terminal()),
        "truncated": bool(sr.truncated),  # distinguishes "ran out of time" from "died"
        "event": sr.event.value,          # the LAST event (legacy shape)
        "events": events,
        "applied": len(events),           # < len(actions) iff we stopped at a terminal
        **_play_view(eng, sess),
    }


def play_catalog(body: Dict[str, Any]) -> Dict[str, Any]:
    """Every certified world an external policy can play. Free, no key, no model.

    ``corpus.load_corpus()`` is an lru_cached read of committed text — structurally
    incapable of spending money, which is why this route sits outside the rate limiter.
    """
    from ..corpus import catalog

    return {"ok": True, "levels": catalog()}


def play_new(body: Dict[str, Any]) -> Dict[str, Any]:
    """Mint a play session on a pre-certified corpus world: ``{"id": "<corpus id>"}``.

    This is the socket. ``/api/generate`` mints sessions too, but it needs an API key and
    spends real money, so it cannot be how someone points a policy at this harness. Here the
    world is drawn and certified already — the gate ran when the archive was baked — so the
    whole thing is a disk read, and ``/api/play/reset`` + ``/api/play/step`` then drive it
    unchanged (they read only the four session keys and never ask where a session came from).

    Corpus worlds only: a client-posted level would be UNCERTIFIED, and certifying one here
    would cost a BFS and still could not run the coherence audit without a key. Serving only
    proven worlds is what keeps "plug your policy into a *certified* environment" true.
    """
    from ..corpus import CorpusError, get
    from ..dsl.schema import Substrate
    from ..engine.registry import engine_for

    try:
        c = get(str(body.get("id", "")))
    except CorpusError:
        return {"ok": False,
                "error": "unknown level id — POST /api/play/catalog for the list"}

    engine_cls = engine_for(Substrate.GRID)
    eng = engine_cls.instantiate(c.level)
    eng.reset()
    sid = uuid.uuid4().hex
    _put_session(sid, {"level": c.level, "engine_cls": engine_cls, "human": None, "steps": 0})
    return {
        "ok": True,
        "session": sid,
        "id": c.id,
        "command": c.command,
        "width": c.level.width,
        "height": c.level.height,
        "horizon": c.level.horizon,
        "mechanics": c.mechanics,
        "objective": _objective_label(c.level),
        # The oracle's proven optimum, in ticks. Served so a policy can score itself against
        # a real lower bound instead of a guess — grid BFS is complete, so nothing can beat it.
        "solutionLen": c.solution_len,
        "ascii": eng.ascii(),
    }


_ROUTES = {
    "/api/generate": generate,
    "/api/play/catalog": play_catalog,
    "/api/play/new": play_new,
    "/api/play/reset": play_reset,
    "/api/play/step": play_step,
}


# --------------------------------------------------------------------------- #
# HTTP handler
# --------------------------------------------------------------------------- #
# CORS                                                                        #
# --------------------------------------------------------------------------- #
# The public site is static (GitHub Pages) fronted by Vercel, and Vercel used to proxy
# /api/* here so the frontend could fetch a *relative* URL and stay same-origin. That is
# dead: a Vercel rewrite to an external destination is capped at 120 SECONDS on every
# plan, and it cannot be raised. A hard prompt legitimately takes longer than that — the
# model draws, the gate runs a complete BFS, then coherence ablates each mechanic and
# re-solves once per mechanic — so the browser saw `TypeError: Failed to fetch` while the
# backend went right on working and answered 200 at 120s into a connection nobody was
# holding any more. The fix is to stop going through the proxy, which means the browser
# talks to this server cross-origin, which means CORS.
#
# An ALLOW-LIST, not `*`. /api/generate spends real money on an unauthenticated call, so
# the set of pages allowed to spend it is worth naming explicitly. Note this is not a
# security boundary — curl ignores CORS entirely, and the spend caps are what actually
# protect the wallet — it just keeps a random page from quietly billing you.
_ALLOWED_ORIGINS = frozenset({
    "https://www.abhayanand.com",
    "https://abhayanand.com",
    "https://abhayananducsd.github.io",
})


def _cors_origin(origin: str) -> Optional[str]:
    """Echo back `origin` if it may call this API, else None.

    Localhost is allowed on ANY port so `python -m certgym.web` and a separately-served
    frontend can talk during development without editing this list.
    """
    if not origin:
        return None
    if origin in _ALLOWED_ORIGINS:
        return origin
    for prefix in ("http://localhost:", "http://127.0.0.1:"):
        if origin.startswith(prefix) and origin[len(prefix):].isdigit():
            return origin
    return None


# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    server_version = "certgym-web/0.1"

    def log_message(self, fmt, *args):  # keep the console quiet-ish
        pass

    def _send_cors(self) -> None:
        """Emit the CORS headers, if this request's Origin is one we answer.

        Vary: Origin because the answer depends on the request header — without it a
        cache could hand an allowed origin's response to a disallowed one, or worse,
        cache the no-header version and lock the real frontend out.
        """
        allowed = _cors_origin(self.headers.get("Origin", ""))
        if allowed is None:
            return
        self.send_header("Access-Control-Allow-Origin", allowed)
        self.send_header("Vary", "Origin")

    def _send_json(self, obj: Dict[str, Any], code: int = 200) -> None:
        payload = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self._send_cors()
        self.end_headers()
        self.wfile.write(payload)

    def do_OPTIONS(self):  # noqa: N802
        """Preflight. A POST carrying Content-Type: application/json is not a 'simple'
        request, so the browser asks permission here BEFORE it will send the real one —
        answer this wrong and /api/generate never gets called at all."""
        self.send_response(204)
        self._send_cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "86400")
        self.send_header("Content-Length", "0")
        self.end_headers()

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
        self._send_cors()
        self.end_headers()
        self.wfile.write(body)

    def _client_ip(self) -> str:
        """The real client, not the proxy. Vercel/CF put the origin first in
        X-Forwarded-For; trusting the socket alone would rate-limit the whole world as
        one IP the moment this sits behind a rewrite."""
        xff = self.headers.get("X-Forwarded-For", "")
        if xff:
            return xff.split(",")[0].strip()
        return (self.client_address[0] if self.client_address else "?")

    def do_POST(self):  # noqa: N802
        route = _ROUTES.get(self.path)
        if route is None:
            self._send_json({"ok": False, "error": "not found"}, code=404)
            return
        # Only /api/generate spends money. Playing is free — never throttle a keypress.
        limited = self.path == "/api/generate"
        if limited:
            deny = _rate_limit(self._client_ip())
            if deny is not None:
                self._send_json(deny, code=429)
                return
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else b"{}"
            body = json.loads(raw or b"{}")
            self._send_json(route(body))
        except Exception as exc:  # noqa: BLE001 — surface any harness error to the UI
            traceback.print_exc()
            self._send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, code=500)
        finally:
            if limited:
                _rate_release()      # must run even on a raised route / broken pipe


def serve(port: int = 8000, host: str = "127.0.0.1") -> None:
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"The Book of Worlds  ->  http://{host}:{port}")
    print("(Ctrl-C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye.")
        httpd.shutdown()

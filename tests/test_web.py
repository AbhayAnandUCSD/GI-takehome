"""Smoke tests for the web backend (certgym/web/server.py).

Generation is LLM-only now, so we don't exercise `/api/generate`'s model path here
(that needs a key + network). Instead we test the deterministic contracts the browser
relies on: the empty-prompt error, the health shape, and the human-play round trip —
seeding a session directly with a materialized level so no LLM is involved.
"""

from __future__ import annotations

from certgym.dsl.schema import (
    EnvSpec, GeneratorSpec, ObjectiveSpec, ObjectiveType, RewardSpec, Substrate, Template,
)
from certgym.engine.compose import materialize
from certgym.engine.grid.engine import GridEngine
from certgym.web import server


def _seed_session(sid: str = "test-sid") -> str:
    lvl = materialize(EnvSpec(Substrate.GRID, ObjectiveSpec(ObjectiveType.REACH_GOAL),
                              GeneratorSpec(template=Template.OPEN, width=8, height=6),
                              RewardSpec(), horizon=100, seed=0, command="test"))
    server._put_session(sid, {"level": lvl, "engine_cls": GridEngine, "human": None, "steps": 0})
    return sid


def test_health_reports_llm_flag():
    h = server.health()
    assert h["ok"] is True and "llm" in h


def test_generate_empty_prompt_is_a_clean_error():
    out = server.generate({"prompt": "   "})
    assert out["ok"] is False and "empty" in out["error"]


def test_play_reset_then_step_round_trip():
    sid = _seed_session()

    reset = server.play_reset({"session": sid})
    assert reset["ok"] and reset["frame"].startswith("data:image/png;base64,")
    assert reset["steps"] == 0

    step = server.play_step({"session": sid, "action": "up"})
    assert step["ok"] and step["steps"] == 1
    assert step["frame"].startswith("data:image/png;base64,")
    assert step["event"] in {"move", "blocked", "wait"}  # a legal, non-terminal first move
    assert "done" in step and "success" in step and "terminal" in step


def test_play_rejects_bad_action_and_unknown_session():
    sid = _seed_session("test-sid-2")
    server.play_reset({"session": sid})

    bad = server.play_step({"session": sid, "action": "teleport"})
    assert bad["ok"] is False and "bad action" in bad["error"]

    missing = server.play_step({"session": "does-not-exist", "action": "up"})
    assert missing["ok"] is False


# --------------------------------------------------------------------------- #
# batched actions + the state a PNG cannot carry                              #
# --------------------------------------------------------------------------- #
def _seed_ranged(sid: str = "ranged-sid") -> str:
    """A ranged session: switch behind lava, shootable only."""
    lvl = materialize(EnvSpec(Substrate.GRID, ObjectiveSpec(ObjectiveType.REACH_GOAL),
                              GeneratorSpec(template=Template.OPEN, width=12, height=10,
                                            n_switches=1),
                              RewardSpec(), horizon=200, seed=3, command="shoot the switch"))
    server._put_session(sid, {"level": lvl, "engine_cls": GridEngine, "human": None, "steps": 0})
    return sid


def test_play_step_applies_a_batch_in_order_and_renders_once():
    sid = _seed_session("batch-sid")
    server.play_reset({"session": sid})
    r = server.play_step({"session": sid, "actions": ["right", "right", "down"]})
    assert r["ok"] is True
    assert r["applied"] == 3 and len(r["events"]) == 3
    assert r["steps"] == 3
    assert r["frame"].startswith("data:image/png;base64,")   # ONE frame, not three


def test_play_step_single_action_form_is_unchanged():
    """The legacy {action: ...} shape must keep every key it had."""
    sid = _seed_session("legacy-sid")
    server.play_reset({"session": sid})
    r = server.play_step({"session": sid, "action": "up"})
    for k in ("ok", "frame", "done", "success", "terminal", "event", "t", "steps", "horizon"):
        assert k in r, f"legacy key {k!r} disappeared"
    assert r["steps"] == 1


def test_play_step_batch_stops_at_a_terminal():
    """Verbs after a win must NOT be applied — the batch drops on `done`."""
    from certgym.config import RunConfig, SearchBudget
    from certgym.oracle.grid_bfs import GridBFSOracle

    sid = _seed_session("term-sid")
    sess = server._get_session(sid)
    res = GridBFSOracle().solve(GridEngine.instantiate(sess["level"]), SearchBudget())
    witness = [a.value for a in res.witness]
    server.play_reset({"session": sid})
    r = server.play_step({"session": sid, "actions": witness + ["up"] * 5})
    assert r["success"] is True and r["done"] is True
    assert r["applied"] == len(witness), "kept stepping after the win"


def test_play_step_rejects_bad_batches():
    sid = _seed_session("bad-sid")
    server.play_reset({"session": sid})
    assert server.play_step({"session": sid, "actions": []})["ok"] is False
    assert "bad action" in server.play_step({"session": sid, "actions": ["teleport"]})["error"]
    assert server.play_step({"session": sid, "actions": ["up"] * 200})["ok"] is False


def test_play_step_rejects_a_verb_this_level_does_not_offer():
    """fire on a maze is a client bug — say so, don't silently burn a tick."""
    sid = _seed_session("illegal-sid")
    server.play_reset({"session": sid})
    r = server.play_step({"session": sid, "action": "fire"})
    assert r["ok"] is False and "bad action" in r["error"]


def test_play_view_exposes_what_the_mouse_needs():
    sid = _seed_session("view-sid")
    sess = server._get_session(sid)
    r = server.play_reset({"session": sid})
    assert r["agent"] == list(sess["level"].agent_start)
    assert r["aimMax"] is None, "a non-ranged level must not advertise an aim"
    assert "aim_left" not in r["legal"] and "fire" not in r["legal"]
    assert r["t"] == 0 and r["nStages"] >= 1


def test_ranged_play_view_and_free_aim_over_the_wire():
    sid = _seed_ranged()
    r = server.play_reset({"session": sid})
    assert r["aimMax"] == 5 and r["aim"] == [1, 0]
    assert "fire" in r["legal"]
    # aim verbs are FREE: the clock must not move across the wire either
    r2 = server.play_step({"session": sid, "actions": ["aim_up", "aim_up", "aim_left"]})
    assert r2["ok"] is True
    assert r2["aim"] == [0, -2], r2["aim"]
    assert r2["t"] == 0, "aiming cost a tick — aim must be free"


def test_play_reset_gives_a_fresh_engine():
    sid = _seed_session("fresh-sid")
    server.play_reset({"session": sid})
    server.play_step({"session": sid, "actions": ["right", "down"]})
    r = server.play_reset({"session": sid})
    assert r["t"] == 0 and r["steps"] == 0
    assert r["agent"] == list(server._get_session(sid)["level"].agent_start)


# --------------------------------------------------------------------------- #
# the agent socket: catalog -> new -> reset -> step, with no key and no spend  #
# --------------------------------------------------------------------------- #
def test_catalog_lists_every_certified_world():
    out = server.play_catalog({})
    assert out["ok"] is True
    levels = out["levels"]
    assert len(levels) == 50
    assert all({"id", "command", "mechanics", "solutionLen"} <= set(e) for e in levels)


def test_play_new_mints_a_session_from_a_corpus_id():
    first = server.play_catalog({})["levels"][0]
    out = server.play_new({"id": first["id"]})
    assert out["ok"] is True
    assert out["session"] and out["id"] == first["id"]
    # The proven optimum is served so a policy can score itself against a real lower
    # bound rather than a guess.
    assert out["solutionLen"] == first["solutionLen"]
    assert server._get_session(out["session"]) is not None


def test_play_new_rejects_an_unknown_id():
    out = server.play_new({"id": "no-such-world"})
    assert out["ok"] is False and "catalog" in out["error"]


def test_the_oracle_proof_replays_over_http():
    """The whole pitch as an assertion.

    A world nobody generated in this process — no key, no model, no spend — is fetched by
    id, played over the same JSON surface an external policy would use, and the oracle's
    certified proof solution wins. If this passes, "point your policy at a certified world"
    is true rather than aspirational.
    """
    from certgym import corpus

    c = corpus.load_corpus()[0]
    new = server.play_new({"id": c.id})
    assert server.play_reset({"session": new["session"]})["ok"] is True

    out = server.play_step({"session": new["session"],
                            "actions": [a.value for a in c.witness]})
    assert out["ok"] is True, out.get("error")
    assert out["success"] is True, "the oracle's own proof must win over HTTP"
    assert out["applied"] == len(c.witness)


def test_a_ranged_world_replays_its_aim_and_fire_over_http():
    """The mouse-delta channel survives the JSON round trip — aim verbs and FIRE are just
    actions on the wire, which is what lets a controller-style policy drive this."""
    from certgym import corpus
    from certgym.engine.types import Action

    c = next(x for x in corpus.load_corpus() if x.level.is_ranged())
    new = server.play_new({"id": c.id})
    # The turret is drawn in the map the socket hands out, so a policy can find it — a shot
    # only connects while the agent stands on it.
    assert "T" in new["ascii"]
    assert Action.FIRE.value in new["legal"] if "legal" in new else True

    server.play_reset({"session": new["session"]})
    verbs = [a.value for a in c.witness]
    assert Action.FIRE.value in verbs and any(v.startswith("aim_") for v in verbs)
    out = server.play_step({"session": new["session"], "actions": verbs})
    assert out["success"] is True, "aim + fire must survive the JSON round trip"


def test_a_frame_comes_back_as_a_png_and_carries_no_dense_reward():
    """`dense` is a logged-only channel and must never be an optimisation target. The play
    view is deliberately not eng.state(), so it cannot leak one — pinned here so it stays
    that way."""
    from certgym import corpus

    new = server.play_new({"id": corpus.load_corpus()[0].id})
    view = server.play_reset({"session": new["session"]})
    assert view["frame"].startswith("data:image/png;base64,")
    assert "dense" not in view and "dense" not in str(view.get("legal", ""))


def test_a_session_per_corpus_world_does_not_evict():
    """The natural benchmark shape: mint a session for every world, then play them. With a
    cap below the corpus size the earliest sessions are evicted silently and come back
    'unknown or expired' partway through a run."""
    from certgym import corpus

    ids = [c.id for c in corpus.load_corpus()]
    sids = [server.play_new({"id": i})["session"] for i in ids]
    assert server.play_reset({"session": sids[0]})["ok"] is True, "the first session was evicted"


# --------------------------------------------------------------------------- #
# CORS                                                                        #
# --------------------------------------------------------------------------- #
# These are the only tests here that go over a real socket, and they have to. Every
# other test calls a route function directly, so it can never see a header — and the
# headers ARE the contract: the deployed frontend is on a different origin than the
# backend (Vercel's proxy caps a rewrite at 120s, shorter than a hard generate), so if
# the preflight is wrong the browser refuses to send /api/generate at all and the site
# fails with `TypeError: Failed to fetch` while the backend sits there healthy.

import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest


@pytest.fixture()
def live_server():
    """A real Handler on a real ephemeral port, torn down after the test."""
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=5)


def _request(url: str, method: str, origin: str | None):
    req = urllib.request.Request(url, method=method)
    if origin is not None:
        req.add_header("Origin", origin)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, dict(r.headers)
    except urllib.error.HTTPError as e:      # a 4xx/5xx still carries headers
        return e.code, dict(e.headers)


def test_preflight_lets_the_deployed_frontend_post(live_server):
    origin = "https://www.abhayanand.com"
    code, hdrs = _request(f"{live_server}/api/generate", "OPTIONS", origin)
    assert code == 204
    assert hdrs.get("Access-Control-Allow-Origin") == origin
    # Without Content-Type in the allowed headers the browser will not send a JSON POST,
    # which is the only kind this API accepts.
    assert "Content-Type" in hdrs.get("Access-Control-Allow-Headers", "")
    assert "POST" in hdrs.get("Access-Control-Allow-Methods", "")


def test_an_allowed_origin_gets_its_own_origin_echoed_and_a_vary(live_server):
    origin = "https://abhayananducsd.github.io"
    code, hdrs = _request(f"{live_server}/api/health", "GET", origin)
    assert code == 200
    assert hdrs.get("Access-Control-Allow-Origin") == origin
    # Vary: Origin or a cache can serve one origin's answer to another — including
    # serving the no-header version to the real frontend and locking it out.
    assert "Origin" in hdrs.get("Vary", "")


def test_an_unlisted_origin_gets_no_grant(live_server):
    """/api/generate spends real money on an unauthenticated call, so the allow-list is
    an allow-list. Note the request still SUCCEEDS — CORS is enforced by the browser,
    not the server; the absence of the header is what stops a hostile page reading it."""
    code, hdrs = _request(f"{live_server}/api/health", "GET", "https://evil.example.com")
    assert code == 200
    assert "Access-Control-Allow-Origin" not in hdrs


def test_localhost_is_allowed_on_any_port_for_development(live_server):
    origin = "http://localhost:5173"
    _, hdrs = _request(f"{live_server}/api/health", "GET", origin)
    assert hdrs.get("Access-Control-Allow-Origin") == origin


def test_a_same_origin_request_carries_no_cors_headers(live_server):
    """No Origin header at all — `python -m certgym.web` serving both halves. Nothing
    to grant, and emitting a header anyway would be noise."""
    _, hdrs = _request(f"{live_server}/api/health", "GET", None)
    assert "Access-Control-Allow-Origin" not in hdrs

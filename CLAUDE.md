# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**The Book of Worlds** is a harness that turns a text command into a **certified** 2D training environment: generate → verify → play → measure. The differentiator is the **certification gate**, not the generation. Read `README.md` for the pitch.

**The product is "The Book of Worlds"; the Python package is still `certgym`.** The name change is brand-only and deliberate — the package name, the `certgym` console script, `python -m certgym.*`, and the `CERTGYM_*` env vars all reach LIVE deployed infrastructure (Cloud Run + GitHub Pages + Vercel). Renaming the env vars alone would leave the deployed service setting variables nothing reads, silently dropping the spend caps back to defaults. So: user-visible text says The Book of Worlds; identifiers say `certgym`. Don't "fix" the mismatch.

This repo is **grid-only** and **freeform-only**: the LLM draws each level directly (ASCII), and the gate certifies it. The old offline/knob generation path (mock keyword generator, typed-knob LLM generator, the keyword requirement extractor) and the retired platformer/heading substrates all live in the gitignored `/archive/` — see git history if you need them. **Generation requires an `OPENAI_API_KEY`; the test suite does not** (tests build `Level`s programmatically).

## Commands

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                          # editable install (enables the `certgym` script)
echo "OPENAI_API_KEY=sk-..." > .env       # generation is the LLM drawing levels; a key is required

python -m certgym.cli --command "a maze with a locked door and a key"
python -m certgym.cli --repl              # interactive: type a prompt -> drawn + certified env (oracle proof GIF)
python -m certgym.cli --batch commands.txt --seeds 5   # the metrics run -> outputs/metrics.md
python -m certgym.web                     # local browser UI + the freeform /api/generate backend at :8000

# `certgym-play` (certgym/play_cli.py) is a SEPARATE console script, split by cost: `certgym`
# GENERATES (key required, spends money); this only plays already-certified worlds, so the
# harness needs nothing — only the default VisionPolicy wants a key, and replacing it is the point.
certgym-play --list                       # the 50 committed corpus worlds — NO key needed
certgym-play --world 25_a-floor-of-fire   # a vision LLM plays it, one frame at a time
certgym-play --world 25_a-floor-of-fire --gif out.gif   # ...beside the oracle's proof

pytest -q                                 # full suite (399 tests, deterministic, NO key needed)
pytest tests/test_ranged.py -q            # the aim-and-shoot (mouse-delta) tests
```

Use `.venv/bin/python` when invoking scripts outside an activated venv. Secrets load from `.env` via `config.py` (python-dotenv). No key ⇒ `LLMClient.available` is False ⇒ generation errors out clearly, but `pytest` still runs (the gate's coherence stage is skipped when no client is passed — tests audit via `audit_coherence(dag=...)` instead).

## Architecture: one certify gate, one substrate (grid)

The flow (see the mermaid diagram in `README.md`): `text -> LLM draws ASCII -> parse_freeform -> Level -> certify -> repair-or-ship -> oracle proof + metrics`. The shipped artifact is the certified env plus the oracle's proof solution; the consumer (GI) brings the policy that trains on it.

**The oracle IS the reference agent** — it plays every world it certifies, and the proof GIF is that playthrough. But it reads code state, so `agent/` exists for policies that don't: `LLMPolicy` (the ASCII map) and `VisionPolicy` (the rendered frame, via `LLMClient.choose_vision`), both driven by `agent/loop.py::run_episode(engine_cls, level, policy, cfg)`. The contract is one method, `act(obs) -> Action` (`act(obs, frame)` for pixels). **`GreedyPolicy` is deliberately NOT restored** — it predates aim-shoot and ice/mud, so it never emits `AIM_*`/`FIRE` (0/12 ranged) and its BFS treats ice as plain floor while the engine slides, i.e. it can slide into lava; fixing it means reimplementing the oracle. Two measurement rules the policies enforce: **a fallback returns `WAIT` and is counted, never a hidden solver** (a rescued episode must not be scored on someone else's planner), and **`VisionPolicy` is never told its aim vector** — the aim ray is drawn, so reading it off the picture is the mouse-delta channel under test.

For policies that aren't Python-importable (GI's isn't), `certgym/corpus/` + `/api/play/{catalog,new}` is the socket — see below.

**Freeform is the only generator.** `generation/freeform.py::generate_and_certify_freeform` runs the loop: the model **draws** the level as ASCII (`FREEFORM_SYSTEM` prompt), `parse_freeform` turns it into a concrete `Level`, the very same `certify()` gate scores it, and on rejection a specific machine critique is fed back as the next conversation turn so the model revises its *own* previous draft (≤ `cfg.max_repairs`). `hybrid=True` runs `structural_repair` (connectivity/hazard fix) on each draft first so the model only has to fix load-bearing.

`engine/compose.py::materialize` (`EnvSpec -> Level`, the old typed-knob compiler) is **retained only as internal/test infrastructure** — it lets the test suite build gadget levels deterministically with no API key. No CLI/web/user path reaches it; freeform bypasses it entirely (it draws tiles, then reuses ~10 geometry helpers from `engine/grid/generators.py` for connectivity/turret placement).

The gate is written **substrate-agnostically** (it depends only on the `Engine` ABC in `engine/base.py` and the `Oracle` ABC in `oracle/base.py`, never on grid specifics), so a new substrate would touch only its own files plus the three registries (`engine/registry.py`, `oracle/registry.py`, `engine/compose.py`) — but today grid is the only registered substrate.

The certify gate (`checks/pipeline.py::certify`) runs cheapest-first, fail-fast: `static → instantiate → degeneracy_pre → oracle → witness_replay → degeneracy_naive → degeneracy_post → coherence` (8 stages; see `metrics/funnel.py::STAGE_ORDER`). Each stage is a metrics-funnel row; an env `ships` only if all pass. `certify(..., client=)` takes an explicit LLM client: the freeform/web paths pass one (so the coherence stage runs its LLM extractor); with no client the coherence stage is recorded as **skipped** (the test path).

Generation lives in `generation/`: `freeform.py` (THE generator) + `llm_client.py` (provider-agnostic) + `feedback.py` + `usage.py`. Metrics in `metrics/`, recording/GIFs in `recording/`, the batch metrics run in `pipeline/run_batch.py`.

## The browser frontend (`web/`)

`certgym/web/server.py` is the **freeform backend**: `python -m certgym.web` serves the static `web/` bundle AND exposes `/api/generate` (freeform LLM), `/api/health`, `/api/play/*`. `web/certgym.js` (the client-side JS port) is **maintained separately** and is out of scope for the Python harness — don't edit it here.

**`web/` IS the published site root** — `.github/workflows/pages.yml` uploads `path: web`, so anything the page references must live under `web/` or it 404s on Pages while working fine on localhost. This is why the baked worlds are at `web/assets/`, not the repo root.

**The archive and the intro book are BAKED, not live.** Freeform is the only generator and it needs an LLM, so it cannot run client-side; a freeform archive must ship as pre-rendered GIFs. `scripts/build_showcase.py` bakes all three surfaces from the accumulated pool (`outputs/freeform_batch/shipped.pkl` — gitignored, **the committed GIFs are the durable artifact**):

- `web/assets/showcase/` — 50 archive cards + `index.json` (`file · prompt · act · family · mechanics · solutionLen`)
- `web/assets/book/` — 24 intro-book pages + `index.json`
- `web/assets/hero_{left,right}.gif` — the README hero pair

`index.json` is the single source for the archive grid **and** the composer's "what can I ask for?" panel, so the two cannot drift. Anything the corpus lacks is drawn with the same function + model that built the pool (`generate_and_certify_freeform`, `gpt-5.6-terra`) and accumulated back into it, so a re-bake never re-pays the model and provenance stays uniform. A prompt that won't certify is substituted from the pool's spares and logged — the archive always lands on exactly 50.

The composer stays **live and in-browser** (`certgym.js`'s own demo generator) so Pages works with no key; the panel footer says so plainly. The LLM badge + engine toggle are dev-only and **self-hide** whenever `/api/health` reports no key — which is always on Pages.

## Hosting: three free surfaces, one origin

The live site is `https://www.abhayanand.com/bookofworlds/`, and it is stitched from three
places that must agree:

- **GitHub Pages** serves `web/` (`.github/workflows/pages.yml`) — the whole static site.
- **Vercel** (`Portfolio` repo, `vercel.json`) fronts the domain: it rewrites
  `/bookofworlds/*` to Pages and `/bookofworlds/api/*` to the backend. That rewrite is why
  the frontend can fetch a *relative* `api/health` and still reach Python.
- **Cloud Run** (`scripts/deploy_cloudrun.sh`, project `bookofworlds-abhay`) runs this
  Dockerfile — the freeform backend. Free tier, scale-to-zero, `--cpu=2` because the gate
  is CPU-bound search; a 0.1-CPU free box is what made a complex prompt take 4m15s and time
  out upstream. `--max-instances=1` is a **correctness** constraint, not a cost one: the
  spend ledger is a file on the instance, so two instances would mean two full daily caps.

The backend URL is hardcoded in exactly two places — `Portfolio/vercel.json` and the
`CERTGYM_BACKEND_URL` repo variable that `keepwarm.yml` pings. Change one, change both.

**Losing the backend is not an outage.** `probeBackend` sees `/api/*` fail, `llmReady` stays
false, the LLM badge self-hides, and the archive, the book and play mode keep working —
they are baked. Only the composer's Generate button goes away. `scripts/teardown_backend.sh`
is that path on purpose.

## Coherence audit: is each requested mechanic *load-bearing*?

`certify` proves an env is **solvable** and **non-trivial**, but historically never asked whether a *requested* mechanic is **necessary**. A level for "find the key to unlock the door" could be solvable **without ever touching the key** — the key/door cosmetic. This layer closes that gap (the `coherence` stage is a default-on certify gate, `RunConfig.gate_coherence`):

- **`requirements/extract.py`** — `command -> RequirementDAG` via an **LLM-only** extractor (`_extract_llm`). It reads *only* the command (never the drawn level), so the answer-key stays structurally independent of the (also-LLM) generator. `extract()` requires an available client and raises `LLMError` otherwise — there is no deterministic fallback. Each `Requirement` carries `load_bearing`, `unsatisfiable`, and `necessity`.
- **`checks/coherence.py::audit_coherence(command, level, …, client=, dag=)`** — the **ablation** test. It gets the requirements from the LLM extractor (`client`) OR from an injected `dag` (the test path — build the DAG directly, prove the ablation with no key). For each requirement: mutate the `Level` and re-run the oracle. **Blocking** affordance (key/box/button/shoot): *keep the barrier, delete the affordance* → still SOLVABLE ⇒ **cosmetic** (proof), UNSOLVABLE ⇒ **load-bearing**. **Constraint** (hazard/enemy) / **shortcut** (teleporter) / **terrain** (ice/mud): remove/normalize it and compare shortest length / ticks-to-win. Grid BFS is **complete** so verdicts are proofs. A free **witness-usage** check (read `StepResult.event` on the replayed witness) corroborates.
- **Utility is not necessity** (`Requirement.necessity`, default False). The shortcut/terrain ablations above ask *"does this mechanic matter?"* — a portal that saves 4 ticks passes. A prompt like "a portal is the **sole** way into the **sealed** vault" asserts something strictly stronger: the goal is UNREACHABLE without it. The extractor sets `necessity=True` only for an explicit only-way/sealed/walled-off claim (conservative — a false necessity claim rejects a level the user would accept); then `_SHORTCUT`/`_TERRAIN` demand an **UNSOLVABLE** ablation for SATISFIED, and merely-shorter becomes `Verdict.NOT_NECESSARY` → a hard reject with a critique the redraw loop acts on. **`necessity=False` is byte-identical to the pre-necessity audit** (verified: 135 shipped levels × 15 kinds, identical verdicts). `_BLOCKING` (key/button/box/shoot) is untouched — its ablation already tests unsolvable-without.
- **`theme/skin.py`** — semantic skin vocabulary: prompt nouns → emoji/label. **Pure presentation** — provably cannot affect certification.
- **The gate enforces load-bearing; the generator does not guarantee it.** Because the LLM draws freely, a raw draft is often cosmetic — the `FREEFORM_SYSTEM` prompt instructs the model to place each mechanic on the critical path, and the `coherence` stage **hard-rejects** anything still cosmetic/missing/mis-ordered, feeding a specific critique back for the redraw. (The retained `materialize` path in `engine/grid/generators.py` still carves load-bearing chokepoints by construction, but that is test/internal infrastructure now, not a user generator.)

## Invariants that MUST be preserved (each caused or would cause a subtle bug)

- **Grid `snapshot()` keeps the REAL timestep, the monotonic `stage` index, and live chase-enemy positions; `dedup_key()` folds `t → t mod P` where `P = lcm` of PATROL periods only.** The oracle (`oracle/grid_bfs.py`) uses `snapshot()` to restore and `dedup_key()` for its visited-set. Never fold `t` into `snapshot` (corrupts `obs['t']` and horizon/truncation on replay); never use `snapshot` as the visited key (enemy-free levels never dedup → WAIT-loop state blow-up). **Patrol** enemies are a pure function of `t` (folded); **chase** enemies are genuine state carried in `snapshot` and NEVER folded (their position depends on the agent's trajectory, not `t`) — and they must be excluded from `P` (use `Level.patrol_period_lcm()`).
- **Grid win is a staged quest:** an ordered tuple of stages, each an `all_of` conjunction of typed sub-goal leaves (`reach_goal`/`collect_all`/`pick_and_place`/`collect_key`/`press_button`/`shoot_target`). The engine carries a monotonic `stage` int (in `snapshot`, so it flows into `dedup_key` and keeps BFS complete); win = all stages cleared in order. The 3 classic objectives are the degenerate single-stage/single-leaf case (`Level.resolved_stages()` returns `((objective,),)` when `stages` is empty) → zero migration. Non-triviality (`min_solution_len`) scales ×#stages.
- **Chase-enemy dynamics are memoryless + deterministic:** next cell is a pure function of `(agent_pos, enemy_pos, walls, doors, boxes)` with a fixed UP/DOWN/LEFT/RIGHT tie-break and Bresenham line-of-sight aggro — no per-enemy memory, so determinism and witness-replay hold and BFS stays complete. The agent/enemy **swap** (trading cells in one tick) is death for chase enemies only. Cap: ≤1 chaser and grid ≤12×12 (enforced in `generators.py`) so the `agent × chaser` state space stays tractable.
- **Grid BFS is complete** (may return `UNSOLVABLE`), and it is **uniform-cost by real ticks** (a move = 1 tick, a mud step = 2, a free aim-nudge = 0), so the horizon is honored in ticks.
- **Every shipped env carries a witness that `certify` replays on a FRESH engine** (the `witness_replay` stage). If you change engine dynamics, existing witnesses must still replay to a win, or the env is (correctly) rejected. This is the safety net — a bad witness can never ship.
- **Determinism:** no wall-clock and no global RNG in `materialize`/`step`; use `random.Random(spec.seed)`. Same spec+seed ⇒ identical level and trajectory.
- **Reward isolation:** `StepResult.reward` is the canonical **sparse** goal reward (fires only when the goal predicate flips, then the episode ends). The dense progress signal lives in `info['dense']` and is **logged-only** — never read by the `oracle/`, never an optimization target (it's labelled data for a downstream reward model, not a training signal here).
- **Action space:** grid uses `{up,down,left,right,wait}` (all interactions auto-resolve on tile entry). The shared `Action` enum is **extended** for ranged levels — aim-launch `AIM_LEFT/RIGHT/UP/DOWN` (= mouse deltaX/deltaY) and `FIRE`; `.delta` returns `(0,0)` for these, and a non-ranged level's `action_space()` returns only the 5 grid verbs. `EnemyKind{PATROL,CHASE}` (`dsl/entities.py`) is the shared determinism-class vocabulary (string values `'patrol'`/`'chase'`).
- **Freeform generation is NOT schema-constrained — it is gate-constrained.** The model draws free ASCII within the `Level` glyph vocabulary (`FREEFORM_SYSTEM`); `parse_freeform` validates the drawing into a `Level` (malformed → parse reject) and the certify gate proves the rest. The one place a strict JSON schema still applies is the **requirement extractor** (`requirements/extract.py::_req_schema`), which forces the LLM answer-key onto the typed `RequirementKind` enum. The LLM client is provider-agnostic — OpenAI default, Grok via `OPENAI_BASE_URL`/`LLM_PROVIDER`.
- **Coherence ablation is sound only because grid BFS is complete.** `checks/coherence.py` returns SATISFIED-by-ablation only because the oracle can return UNSOLVABLE. And **keep the barrier, delete the affordance**: to test a door, ablate `keys=()` (door stays shut), never delete the door. Skip affordance-ablation when the key/button/shoot is itself a `COLLECT_KEY`/`PRESS_BUTTON`/`SHOOT_TARGET` sub-goal (its removal is trivially unsatisfiable) — use the witness-usage check instead.
- **Load-bearing-by-construction door placement must stay solvable.** `generators.py` carves a BFS-shell chokepoint to force a gate; it only walls FREE, UNOCCUPIED cells and **verifies agent/target/all occupied cells stay reachable through the gap** (else it skips that layer), committing atomically only when a key/button can be placed. certify's oracle is the backstop — a bad carve ⇒ UNSOLVABLE ⇒ rejected, never shipped.
- **Floor family (ice/mud) engine dynamics MUST stay pure + GUARDED.** `engine.py::_resolve_move`: landing on **ice** slides in the entry direction until non-ice floor OR a wall/box/closed-door/edge; a move onto **mud** costs an extra tick. Both are pure functions of terrain → the BFS oracle stays **complete** and witnesses replay. The behavior is gated by tile membership (`if tgt in self._ice`), so a level with no ice/mud is **byte-identical** to before. **Coherence tests the terrain's BEHAVIOUR, not its presence:** ablate the tile to a **normal floor** (kill the slide/slow, keep it walkable) and compare **ticks-to-win**. `GeneratorSpec.n_ice`/`n_mud` are **dropped from `to_dict` when 0** so pre-floor grid `spec_hash` is unchanged.
- **Grid aim-and-shoot (the mouse-delta channel) — aim is certified ANALYTICALLY, kept OUT of the search.** A ranged grid level (`Level.is_ranged()` = `switches` non-empty OR `shoot_enemies`) gives the agent a persistent integer aim `(dx,dy)∈[-K,K]²` nudged by `AIM_LEFT/RIGHT/UP/DOWN` (= mouse deltaX/deltaY) + `FIRE` (an instantaneous Bresenham ray via `engine.py::_raycast`, blocked ONLY by walls so a shot crosses a lava lane the agent can't walk). A hit **switch** opens its `switch_controlled` door; a hit **guard** (a stationary `Enemy`, shootable when `shoot_enemies`) is neutralised. The KEY invariant that keeps BFS complete without blowup: **`dedup_key()` DROPS the aim field** (keeps `neutralized`), and the oracle consumes `GridEngine.oracle_transitions()` = grid moves **+ shot MACROS** (concrete `[AIM…,FIRE]` sequences to hittable STATIC targets) — it NEVER enumerates raw `AIM_*/FIRE`, so aim is a search-time constant and adds zero state. Sound+complete because aim is freely re-dialable from any cell and only consumed at FIRE; **proven by a differential reference oracle** (`test_ranged.py`: keep aim IN dedup + raw enumeration → must AGREE). The witness carries real `AIM_*+FIRE`, so `witness_replay` exercises the channel. **Additive/guarded:** everything hangs off `self._has_ranged`; a non-ranged level's `snapshot()` is the classic 13-tuple, `action_space()` is the 5 grid verbs, and `GeneratorSpec.n_switches`/`shoot_enemies` are **dropped from `to_dict` when default** → grid `spec_hash` byte-identical. In freeform, the model draws the switch `S` sealed behind lava/walls (walk-unreachable) and the firing **turret is auto-placed** for it via `_place_turret`/`_find_firing`; the coherence gate then proves the shot load-bearing (ablate shooting → UNSOLVABLE). (`generators.py::_materialize_ranged`, the by-construction shooting gallery, remains for the materialize test path.)

## Testing

The suite is **399 tests, deterministic, and runs with NO API key** — tests build `Level`s directly (via `materialize` from a hand-authored `EnvSpec`, or `parse_freeform`/ASCII), load them from the committed corpus (`certgym/corpus/levels/*.txt`, re-read by the production `parse_freeform`), and never call the LLM. Two patterns make that work now that generation + requirement-extraction are LLM-only: (1) `certify(...)` is called **without a client**, so its coherence stage is recorded as *skipped*; (2) coherence *logic* is tested via `audit_coherence(..., dag=RequirementDAG(...))` with the requirements **injected directly**, and the certify→coherence *wiring* via a tiny fake extractor client (see `tests/test_coherence.py`).

- `tests/test_core.py` — load-bearing invariants (determinism incl. the real-`t` round-trip, oracle soundness + witness replay, degeneracy rejection, per-mechanic correctness, staged quests, chase enemies, OPEN_DOOR/BOX_ON_TARGET win-semantics, the sparse-reward contract).
- `tests/test_ranged.py` — grid aim-and-shoot (non-ranged byte-identity + 13-tuple snapshot, aim round-trip, oracle soundness + fresh-engine witness replay with real `AIM_*+FIRE`, unhittable⇒UNSOLVABLE, no-shoot⇒UNSOLVABLE + coherence SATISFIED via injected DAG, and the **DIFFERENTIAL ORACLE**).
- `tests/test_floors.py` — ice-slide + mud-slow. `tests/test_coherence.py` — ablation verdicts on hand-built ASCII levels (injected DAG). `tests/test_freeform.py` — `parse_freeform` + `structural_repair`. `tests/test_theme.py`, `tests/test_usage.py`, `tests/test_web.py` (backend contracts + human-play round trip + the agent socket, no LLM).
- `tests/test_corpus.py` — the 50 committed worlds: byte-equal round-trip, **witness replays on a fresh engine**, offline certify, `solution_len == len(witness)`. Note it **cannot** catch the packaging failure (an editable install resolves through the source tree; only a wheel build does — the test says so and carries the command).
- `tests/test_agent.py` — the policy contract via fake clients: a broken client must **not** solve the level (fallback is `WAIT`, counted), vision is shown pixels and never the ascii map, the aim vector reaches the symbolic policy but **not** the vision one, the call budget stops the episode rather than letting a planner finish it.
- `tests/test_shot_render.py` — the beam: `last_shot` never in `snapshot`/`dedup_key` (arity pins), clears on WAIT **and on a free aim tick**, non-ranged frames unchanged. `tests/test_metrics_table.py` — `agent_stats=None` must not crash `--batch`.
- `tests/test_rm_bridge.py` — the two consumer-facing surfaces, no key either way. **`_load_policy`** (throwaway modules in a `tmp_path` cwd): it imports the README's own `mypolicy.py` from the **invocation cwd** — a console script's `sys.path[0]` is the bin dir, so the documented example used to raise `ModuleNotFoundError` — and cwd is **appended, never prepended**, so a stray `PIL.py`/`json.py` cannot shadow an installed package. That ordering is asserted **on `sys.path` itself, deliberately**: the natural version (drop a `json.py`, `import json`, check it wasn't hijacked) is VACUOUS, because pytest has already cached `json` in `sys.modules` and the import never consults `sys.path` — it passes just as happily with `insert(0, cwd)`, the exact bug it appears to pin. The `isolated_import` fixture restores `sys.path`/`sys.modules`, since `_load_policy` mutates the process by design. **`save_rm_bridge`/`rm_bridge_dir`** (a corpus world + its witness): all five promised fields, `len(witness)+1` rows, a sparse reward that fires once, one directory per env even when `--seeds` makes them share a command, and — the regression that bit — **no orphan frames** when a shorter run reuses a longer run's directory.

(Archived with the knob path: `test_generation_coherence.py`, `test_requirements.py`, `test_library_sweep.py`, `test_report.py` — they tested the removed generators/pipelines.) Keep grids small in tests so search stays instant.

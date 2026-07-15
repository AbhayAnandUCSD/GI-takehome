# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

`certgym` is a harness that turns a text command into a **certified** 2D training environment: generate → verify → play → measure. The differentiator is the **certification gate**, not the generation. Read `README.md` for the pitch.

This repo is **grid-only** (the platformer and heading substrates were retired to the gitignored `/archive/` for a focused submission — see git history if you need them). Everything below describes the grid substrate.

## Commands

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                          # editable install (enables the `certgym` script)

# runs with NO API key (deterministic offline mock generator):
python -m certgym.cli --demo              # fast offline batch
python -m certgym.cli --repl --offline    # interactive: type a prompt -> built+certified+played env
python -m certgym.cli --command "shoot the switch across the lava, then reach the exit" --offline

# with OPENAI_API_KEY in .env (LLM designs the envs):
python -m certgym.cli --command "a maze with a locked door and a key"
python -m certgym.cli --batch commands.txt --seeds 5   # the ~100-env metrics run
python -m certgym.cli --sweep-budget      # oracle budget vs solvable-rate curve

# the browser frontend ("Book of Worlds") — client-side on Pages, LLM path locally:
python -m certgym.web                      # serves web/ (the static UI) + /api/generate (LLM) at :8000

# the curated 50+ world gold library + the coherence dashboard:
python scripts/build_gold.py library/gold 2                 # deterministic offline, ~64 worlds + GIFs
python scripts/build_artifact.py library/gold report.html   # demoable HTML dashboard from a sweep

pytest -q                                 # full suite (fast, deterministic)
pytest tests/test_ranged.py -q            # the aim-and-shoot (mouse-delta) tests
```

Use `.venv/bin/python` when invoking scripts outside an activated venv. Secrets load from `.env` via `config.py` (python-dotenv); with no key, `RunConfig.offline` is True and the whole pipeline still runs.

## Architecture: one certify gate, one substrate (grid)

The flow (see the ASCII diagram in `README.md`): `text -> EnvSpec (LLM) -> materialize -> certify -> repair-or-ship -> agent plays -> metrics`.

Two data levels: **`EnvSpec`** is high-level *intent* the LLM emits (objective + template + typed knobs); **`Level`** is the concrete, materialized grid world. `engine/compose.py::materialize` dispatches `EnvSpec -> Level`. This split is deliberate: the LLM owns intent, procedural code guarantees structural validity.

The gate is still written **substrate-agnostically** (it depends only on the `Engine` ABC in `engine/base.py` and the `Oracle` ABC in `oracle/base.py`, never on grid specifics), so a new substrate would touch only its own files plus the three registries (`engine/registry.py`, `oracle/registry.py`, `engine/compose.py`) — but today grid is the only registered substrate.

The certify gate (`checks/pipeline.py::certify`) runs cheapest-first, fail-fast: `static → instantiate → degeneracy_pre → oracle → witness_replay → degeneracy_naive → degeneracy_post → coherence` (8 stages; see `metrics/funnel.py::STAGE_ORDER`). Each stage is a metrics-funnel row; an env `ships` only if all pass.

Generation lives in `generation/`: `generator.py` (LLM path) + `mock.py` (offline keyword path) + `repair.py` (the generate→certify→feedback→retry loop) + `llm_client.py` (provider-agnostic). Metrics in `metrics/`, recording/GIFs in `recording/`, batch orchestration in `pipeline/`.

## The browser frontend (`web/`) — the same harness, ported to JS

`web/certgym.js` is a **faithful, dependency-free browser port** of the whole grid pipeline (`mockSpec → materialize → certify → GridBFSOracle → GreedyPolicy → renderFrame`, exposed as `window.CG.*`). This is why the "Book of Worlds" UI (`web/index.html`, a Claude-Design `.dc.html` mounted by `web/support.js` + vendored React) runs **100% client-side on GitHub Pages with no backend**. `certgym/web/server.py` serves the SAME `web/` bundle locally AND exposes `/api/generate` (the real LLM path) + `/api/health`, so `python -m certgym.web` hosts the UI and the backend at one origin. **Keep `web/certgym.js` in sync with the Python grid engine** — if you change grid dynamics/generation, mirror it there (its `web/selfcheck.mjs` node harness asserts every mechanic still certifies + replays).

## Coherence audit: is each requested mechanic *load-bearing*?

`certify` proves an env is **solvable** and **non-trivial**, but historically never asked whether a *requested* mechanic is **necessary**. A level for "find the key to unlock the door" could be solvable **without ever touching the key** — the key/door cosmetic. This layer closes that gap (the `coherence` stage is a default-on certify gate, `RunConfig.gate_coherence`):

- **`requirements/extract.py`** — deterministic `command -> RequirementDAG` (a stricter, auditable sibling of `generation/mock.py`'s keyword parser, but it emits *requirements*, not generator knobs). Each `Requirement` carries `load_bearing` and `unsatisfiable`. Ground-truth "what was asked", independent of the generator.
- **`checks/coherence.py::audit_coherence`** — the **ablation** test. For each requirement: mutate the `Level` and re-run the oracle. **Blocking** affordance (key/box/button/shoot): *keep the barrier, delete the affordance* → still SOLVABLE ⇒ **cosmetic** (proof), UNSOLVABLE ⇒ **load-bearing**. **Constraint** (hazard/enemy) / **shortcut** (teleporter) / **terrain** (ice/mud): remove/normalize it and compare the shortest length / ticks-to-win. Grid BFS is **complete** so verdicts are proofs. A free **witness-usage** check (read `StepResult.event` on the replayed witness) corroborates.
- **`pipeline/library_sweep.py`** — runs the full pipeline over a prompt corpus and writes a browsable `library/<slug>__seedN/` per env (`spec/witness/coherence.json` + `level.txt/png` + `play.gif` (oracle|agent) + a `README.md`). `scripts/build_gold.py` drives the curated 50+ world gold set offline.
- **`theme/skin.py`** — semantic skin vocabulary: prompt nouns → emoji/label. **Pure presentation** — provably cannot affect certification.
- **Enforced + load-bearing-by-construction (ALL grid mechanics):** grid **hard-rejects** a cosmetic/missing/mis-ordered mechanic. Every grid gadget is load-bearing by construction (`generators.py`): key/button (cut-or-carve chokepoint), box (shove-into-pocket sokoban gate), hazard (forced-detour layer, placed BEFORE the spine), teleporter (portal-only pocket), patrol (timed corridor), the **floor family** (ice=slide / mud=slow, a forced-crossing chokepoint), and the **ranged** target (walk-unreachable, oblique-shot-only). Result on a 458-env gated sweep: **100% of shipped grid envs coherent, 0 cosmetic** (was 63% / 129).

## Invariants that MUST be preserved (each caused or would cause a subtle bug)

- **Grid `snapshot()` keeps the REAL timestep, the monotonic `stage` index, and live chase-enemy positions; `dedup_key()` folds `t → t mod P` where `P = lcm` of PATROL periods only.** The oracle (`oracle/grid_bfs.py`) uses `snapshot()` to restore and `dedup_key()` for its visited-set. Never fold `t` into `snapshot` (corrupts `obs['t']` and horizon/truncation on replay); never use `snapshot` as the visited key (enemy-free levels never dedup → WAIT-loop state blow-up). **Patrol** enemies are a pure function of `t` (folded); **chase** enemies are genuine state carried in `snapshot` and NEVER folded (their position depends on the agent's trajectory, not `t`) — and they must be excluded from `P` (use `Level.patrol_period_lcm()`).
- **Grid win is a staged quest:** an ordered tuple of stages, each an `all_of` conjunction of typed sub-goal leaves (`reach_goal`/`collect_all`/`pick_and_place`/`collect_key`/`press_button`/`shoot_target`). The engine carries a monotonic `stage` int (in `snapshot`, so it flows into `dedup_key` and keeps BFS complete); win = all stages cleared in order. The 3 classic objectives are the degenerate single-stage/single-leaf case (`Level.resolved_stages()` returns `((objective,),)` when `stages` is empty) → zero migration. Non-triviality (`min_solution_len`) scales ×#stages.
- **Chase-enemy dynamics are memoryless + deterministic:** next cell is a pure function of `(agent_pos, enemy_pos, walls, doors, boxes)` with a fixed UP/DOWN/LEFT/RIGHT tie-break and Bresenham line-of-sight aggro — no per-enemy memory, so determinism and witness-replay hold and BFS stays complete. The agent/enemy **swap** (trading cells in one tick) is death for chase enemies only. Cap: ≤1 chaser and grid ≤12×12 (enforced in `generators.py`) so the `agent × chaser` state space stays tractable.
- **Grid BFS is complete** (may return `UNSOLVABLE`), and it is **uniform-cost by real ticks** (a move = 1 tick, a mud step = 2, a free aim-nudge = 0), so the horizon is honored in ticks.
- **Every shipped env carries a witness that `certify` replays on a FRESH engine** (the `witness_replay` stage). If you change engine dynamics, existing witnesses must still replay to a win, or the env is (correctly) rejected. This is the safety net — a bad witness can never ship.
- **Determinism:** no wall-clock and no global RNG in `materialize`/`step`; use `random.Random(spec.seed)`. Same spec+seed ⇒ identical level and trajectory.
- **Reward isolation:** `StepResult.reward` is the canonical **sparse** goal reward (fires only when the goal predicate flips, then the episode ends). The dense progress signal lives in `info['dense']` and is **logged-only** — never read by `agent/` or `oracle/`, never an optimization target.
- **Action space:** grid uses `{up,down,left,right,wait}` (all interactions auto-resolve on tile entry). The shared `Action` enum is **extended** for ranged levels — aim-launch `AIM_LEFT/RIGHT/UP/DOWN` (= mouse deltaX/deltaY) and `FIRE`; `.delta` returns `(0,0)` for these, and a non-ranged level's `action_space()` returns only the 5 grid verbs. `EnemyKind{PATROL,CHASE}` (`dsl/entities.py`) is the shared determinism-class vocabulary (string values `'patrol'`/`'chase'`).
- **LLM generation is schema-constrained:** `dsl/json_schema.py::build_env_schema()` returns the grid schema (`{stages, generator, reward, horizon}`, objectives filtered to the classic 5 so `shoot_target` is generator-only, never LLM-emitted). `substrate`/`seed`/`command` are injected by us. The LLM client is provider-agnostic — OpenAI default, Grok via `OPENAI_BASE_URL`/`LLM_PROVIDER`.
- **Coherence ablation is sound only because grid BFS is complete.** `checks/coherence.py` returns SATISFIED-by-ablation only because the oracle can return UNSOLVABLE. And **keep the barrier, delete the affordance**: to test a door, ablate `keys=()` (door stays shut), never delete the door. Skip affordance-ablation when the key/button/shoot is itself a `COLLECT_KEY`/`PRESS_BUTTON`/`SHOOT_TARGET` sub-goal (its removal is trivially unsatisfiable) — use the witness-usage check instead.
- **Load-bearing-by-construction door placement must stay solvable.** `generators.py` carves a BFS-shell chokepoint to force a gate; it only walls FREE, UNOCCUPIED cells and **verifies agent/target/all occupied cells stay reachable through the gap** (else it skips that layer), committing atomically only when a key/button can be placed. certify's oracle is the backstop — a bad carve ⇒ UNSOLVABLE ⇒ rejected, never shipped.
- **Floor family (ice/mud) engine dynamics MUST stay pure + GUARDED.** `engine.py::_resolve_move`: landing on **ice** slides in the entry direction until non-ice floor OR a wall/box/closed-door/edge; a move onto **mud** costs an extra tick. Both are pure functions of terrain → the BFS oracle stays **complete** and witnesses replay. The behavior is gated by tile membership (`if tgt in self._ice`), so a level with no ice/mud is **byte-identical** to before. **Coherence tests the terrain's BEHAVIOUR, not its presence:** ablate the tile to a **normal floor** (kill the slide/slow, keep it walkable) and compare **ticks-to-win**. `GeneratorSpec.n_ice`/`n_mud` are **dropped from `to_dict` when 0** so pre-floor grid `spec_hash` is unchanged.
- **Grid aim-and-shoot (the mouse-delta channel) — aim is certified ANALYTICALLY, kept OUT of the search.** A ranged grid level (`Level.is_ranged()` = `switches` non-empty OR `shoot_enemies`) gives the agent a persistent integer aim `(dx,dy)∈[-K,K]²` nudged by `AIM_LEFT/RIGHT/UP/DOWN` (= mouse deltaX/deltaY) + `FIRE` (an instantaneous Bresenham ray via `engine.py::_raycast`, blocked ONLY by walls so a shot crosses a lava lane the agent can't walk). A hit **switch** opens its `switch_controlled` door; a hit **guard** (a stationary `Enemy`, shootable when `shoot_enemies`) is neutralised. The KEY invariant that keeps BFS complete without blowup: **`dedup_key()` DROPS the aim field** (keeps `neutralized`), and the oracle consumes `GridEngine.oracle_transitions()` = grid moves **+ shot MACROS** (concrete `[AIM…,FIRE]` sequences to hittable STATIC targets) — it NEVER enumerates raw `AIM_*/FIRE`, so aim is a search-time constant and adds zero state. Sound+complete because aim is freely re-dialable from any cell and only consumed at FIRE; **proven by a differential reference oracle** (`test_ranged.py`: keep aim IN dedup + raw enumeration → must AGREE). The witness carries real `AIM_*+FIRE`, so `witness_replay` exercises the channel. **Additive/guarded:** everything hangs off `self._has_ranged`; a non-ranged level's `snapshot()` is the classic 13-tuple, `action_space()` is the 5 grid verbs, and `GeneratorSpec.n_switches`/`shoot_enemies` are **dropped from `to_dict` when default** → grid `spec_hash` byte-identical. The generator (`generators.py::_materialize_ranged`) is a **self-verifying** shooting gallery: the target is walk-unreachable/corridor-blocking, hittable only by an OBLIQUE aim, goal unreachable until neutralised.

## Testing

`tests/test_core.py` covers the load-bearing invariants (determinism incl. the real-`t` round-trip, oracle soundness + witness replay, degeneracy rejection, per-mechanic correctness, staged quests, chase enemies, the sparse-reward contract). `tests/test_ranged.py` covers grid aim-and-shoot (non-ranged byte-identity + 13-tuple snapshot + unchanged `spec_hash`, aim round-trip, oracle soundness + fresh-engine witness replay with real `AIM_*+FIRE`, complete-oracle honesty = unhittable⇒UNSOLVABLE, load-bearing = no-shoot⇒UNSOLVABLE + coherence SATISFIED, foot-only agent blocked, and the **DIFFERENTIAL ORACLE**). `tests/test_floors.py` covers ice-slide + mud-slow. The coherence layer: `tests/test_requirements.py` (prompt→DAG extraction), `tests/test_coherence.py` (ablation verdicts on hand-built ASCII levels), `tests/test_generation_coherence.py` (the generator materializes *load-bearing* gadgets), `tests/test_theme.py`, `tests/test_usage.py`, `tests/test_library_sweep.py` / `tests/test_report.py`, `tests/test_web.py` (the web endpoints). `tests/test_freeform.py` covers the freeform/structural-repair experiment. Keep grids small in tests so search stays instant.

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

`certgym` is a harness that turns a text command into a **certified** 2D training environment: generate → verify → play → measure. The differentiator is the certification gate, not the generation. Read `README.md` for the pitch.

## Commands

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                          # editable install (enables the `certgym` script)

# runs with NO API key (deterministic offline mock generator):
python -m certgym.cli --demo              # fast offline batch
python -m certgym.cli --repl --offline    # interactive: type a prompt -> built+certified+played env

# with OPENAI_API_KEY in .env (LLM designs the envs):
python -m certgym.cli --command "a maze with a locked door and a key"
python -m certgym.cli --batch commands.txt --seeds 5   # the ~100-env metrics run
python -m certgym.cli --platformer        # pymunk physics showcase (witness oracle)
python -m certgym.cli --heading           # aim-launch showcase (mouse-delta AIM channel); side-by-side GIFs
python -m certgym.cli --heading --command "hit the bullseye over the wall"  # one LLM-designed aim env (mock offline)
python -m certgym.cli --sweep-budget      # oracle budget vs solvable-rate curve

# coherence audit + environment library (which requested mechanics are LOAD-BEARING):
python scripts/llm_sweep.py outputs/lib gpt-4.1-mini 40 2   # LLM sweep over corpus/prompts.json -> library/ + findings
python scripts/build_artifact.py outputs/lib report.html    # demoable HTML dashboard from a sweep

pytest -q                                 # full suite (fast, deterministic)
pytest tests/test_core.py::test_shipped_witness_actually_solves -q   # a single test
```

Use `.venv/bin/python` when invoking scripts outside an activated venv. Secrets load from `.env` via `config.py` (python-dotenv); with no key, `RunConfig.offline` is True and the whole pipeline still runs.

## Architecture: one certify gate, pluggable substrates

The flow (see the ASCII diagram in `README.md`): `text -> EnvSpec (LLM) -> materialize -> certify -> repair-or-ship -> agent plays -> metrics`.

Two data levels: **`EnvSpec`** is high-level *intent* the LLM emits (objective + template + typed knobs); **`Level`** (grid) / **`PlatformerLevel`** / **`HeadingLevel`** is the concrete, materialized world. `engine/compose.py::materialize` dispatches `EnvSpec -> concrete level` by substrate. This split is deliberate: the LLM owns intent, procedural code guarantees structural validity.

Three substrates today: **grid** (complete BFS), **platformer** (pymunk, positive-only witness oracle), and **heading** (`engine/heading/`) — an *aim/steer/throw* substrate that exercises GI's controller's **mouse-delta (look/aim) channel** (nothing else does). It is **fully analytic** (no pymunk — so reused-vs-fresh replay is trivially bit-identical) with three families, all certified by the same gate:
- **Family 1 — aim-launch** (side-view, `HeadingEngine`): the agent nudges a 2D **integer** aim vector (`AIM_LEFT/RIGHT/UP/DOWN` = mouse deltaX/deltaY) and `FIRE`s a ballistic projectile at a `hit_target`. Phase 2a adds a **moving target** (time-deterministic, folded via `mover_period_lcm`; the oracle gains a `WAIT` timing macro).
- **Family 2 — lofted throw** (top-down + **fake-z**, still `HeadingEngine`, `world_plane="topdown_loft"`): the shared projectile primitive is a 6-tuple `(px,py,vx,vy,pz,vz)` branching ballistic vs lofted; wins on `land_in_zone` (beanbag/cornhole).
- **Family 3 — twin-stick arena** (top-down, `ArenaEngine`, `world_plane="topdown_arena"`): a **mobile** agent steers (`TURN_LEFT/RIGHT`) + `THRUST`s to navigate around cover, then `FIRE`s a straight bullet to destroy the target; optional reactive **chaser** (capped ≤1). `HeadingEngine.validate/instantiate` **dispatch** to `ArenaEngine` by `world_plane` (one substrate, one registry entry); `naive_policies()` returns launch+arena baselines combined (cross-family actions are inert no-ops in each engine).

The heading substrate is **quarantined** behind `--heading` / `pipeline/heading_demo.py` (mirrors `platformer_demo.py`) and MUST NOT route through `run_single`/`run_batch`/`--command` — those call `derive_mechanics()`/`coverage()`, which read grid-only `Level` fields and would `AttributeError` on a `HeadingLevel`. The projectile/arena physics live in `engine/heading/level.py` as **pure primitives shared by the engine, the oracle, and the generator** (`step_projectile`/`simulate_shot`/`heading_dir`/`circle_blocked`/`seg_blocked`) so prediction and replay cannot diverge.

The certify gate (`checks/pipeline.py::certify`) is **substrate-agnostic** and runs cheapest-first, fail-fast: `static → instantiate → degeneracy_pre → oracle → witness_replay → degeneracy_naive → degeneracy_post` (7 stages; see `metrics/funnel.py::STAGE_ORDER`). Each stage is a metrics-funnel row; an env `ships` only if all pass. It depends only on the `Engine` ABC (`engine/base.py`) and the `Oracle` ABC (`oracle/base.py`) — never on grid- or platformer-specifics.

**To add a substrate** you touch only its own files plus the three registries — nothing in `checks/`, `metrics/`, `recording/`, or the repair loop changes:
- `engine/<sub>/engine.py` — an `Engine` subclass (incl. a `validate()` classmethod for the static stage).
- `oracle/<sub>_*.py` — an `Oracle` subclass.
- `engine/<sub>/generators.py::materialize` — `EnvSpec -> concrete level`.
- register in `engine/registry.py`, `oracle/registry.py`, `engine/compose.py`.

Generation lives in `generation/`: `generator.py` (LLM path) + `mock.py` (offline keyword path) + `repair.py` (the generate→certify→feedback→retry loop) + `llm_client.py` (provider-agnostic). Metrics in `metrics/`, recording/GIFs in `recording/`, batch orchestration in `pipeline/`.

## Coherence audit: is each requested mechanic *load-bearing*?

`certify` proves an env is **solvable** and **non-trivial**, but historically never asked whether a *requested* mechanic is **necessary**. A level for "find the key to unlock the door" could be solvable **without ever touching the key** — the key/door cosmetic. This layer closes that gap (all additive; the certify gate itself is unchanged unless you opt in):

- **`requirements/extract.py`** — deterministic `command -> RequirementDAG` (a stricter, auditable sibling of `generation/mock.py`'s keyword parser, but it emits *requirements*, not generator knobs). Each `Requirement` carries `load_bearing` and `unsatisfiable` (e.g. "cross the lava" under lethal-hazard grid). This is the ground-truth "what was asked", independent of the generator.
- **`checks/coherence.py::audit_coherence`** — the **ablation** test. For each requirement: mutate the `Level` and re-run the oracle. **Blocking** affordance (key/box/button): *keep the barrier, delete the affordance* (`replace(level, keys=())` leaves the door shut) → still SOLVABLE ⇒ **cosmetic** (proof), UNSOLVABLE ⇒ **load-bearing**. **Constraint** (hazard/enemy) / **shortcut** (teleporter): remove it and compare the shortest length. Grid BFS is **complete** so verdicts are proofs; positive-only substrates (platformer/heading) can only *prove cosmetic* (ablated env still SOLVABLE) — necessity is reported **UNKNOWN**, never a false load-bearing claim. A free **witness-usage** check (read `StepResult.event` on the replayed witness) corroborates.
- **`pipeline/library_sweep.py`** — runs the full pipeline over a prompt corpus and writes a browsable `library/<slug>__seedN/` per env (`spec/witness/coherence.json` + `level.txt/png` + `play.gif` (oracle|agent) + a `README.md` carrying the test **hypothesis** + theme skin + verdict table). Offline mock or `use_llm`; spend-capped via `generation/usage.py` (a token/cost meter; `llm_client` omits `temperature` for gpt-5/o-series so the escalation runs).
- **`theme/skin.py`** — semantic skin vocabulary: prompt nouns → emoji/label (robber→🦹, lava→🌋, gun→🔫). **Pure presentation** — provably cannot affect certification; shares the extractor's noun front-end.
- **`pipeline/report.py`** + `scripts/build_artifact.py` — findings markdown + the demoable HTML dashboard.
- **Fix landed:** grid door/button placement is now **load-bearing by construction** (`generators.py`: prefer a natural graph cut on the spine, else CARVE a BFS-shell chokepoint, verified not to strand any entity; else fall back honestly). Result: key/door went 5/5 cosmetic → load-bearing on open templates. **Still cosmetic (documented, not yet fixed):** boxes (off-spine), hazards (off-spine + "cross" is unsatisfiable), patrol/chase enemies (rarely intersect the optimal path), teleporters (connected grid), and buttons open *all* button-doors at once.

## Invariants that MUST be preserved (each caused or would cause a subtle bug)

- **Grid `snapshot()` keeps the REAL timestep, the monotonic `stage` index, and live chase-enemy positions; `dedup_key()` folds `t → t mod P` where `P = lcm` of PATROL periods only.** The oracle (`oracle/grid_bfs.py`) uses `snapshot()` to restore and `dedup_key()` for its visited-set. Never fold `t` into `snapshot` (corrupts `obs['t']` and horizon/truncation on replay); never use `snapshot` as the visited key (enemy-free levels never dedup → WAIT-loop state blow-up). **Patrol** enemies are a pure function of `t` (folded); **chase** enemies are genuine state carried in `snapshot` and NEVER folded (their position depends on the agent's trajectory, not `t`) — and they must be excluded from `P` (a chase enemy's `period` is 0 and would zero the lcm; use `Level.patrol_period_lcm()`).
- **Grid win is a staged quest:** an ordered tuple of stages, each an `all_of` conjunction of typed sub-goal leaves (`reach_goal`/`collect_all`/`pick_and_place`/`collect_key`/`press_button`). The engine carries a monotonic `stage` int (in `snapshot`, so it flows into `dedup_key` and keeps BFS complete); win = all stages cleared in order. The 3 classic objectives are the degenerate single-stage/single-leaf case (`Level.resolved_stages()` returns `((objective,),)` when `stages` is empty) → zero migration. Non-triviality (`min_solution_len`) scales ×#stages.
- **Chase-enemy dynamics are memoryless + deterministic:** next cell is a pure function of `(agent_pos, enemy_pos, walls, doors, boxes)` with a fixed UP/DOWN/LEFT/RIGHT tie-break and Bresenham line-of-sight aggro — no per-enemy memory, so determinism and witness-replay hold and BFS stays complete. The agent/enemy **swap** (trading cells in one tick) is death for chase enemies only (patrol semantics are unchanged, so existing envs/witnesses replay identically). Cap: ≤1 chaser and grid ≤12×12 (enforced in `generators.py`) so the `agent × chaser` state space stays tractable.
- **The platformer oracle expands nodes by RE-SIMULATING the action prefix from `reset()`, never via `restore()`.** pymunk's solver state isn't captured by position+velocity, so a restored snapshot diverges from a clean replay. Prefix-replay makes search transitions byte-identical to witness replay, which is the only reason witnesses reproduce. Keep it.
- **Platformer certification is positive-only:** the oracle returns `SOLVABLE` (with a replayable witness) or `UNKNOWN`, **never `UNSOLVABLE`**. Reported platformer solvable-rate is an honest lower bound; a not-found is a reject, not a proof of unsolvability. Grid BFS is complete (may return `UNSOLVABLE`).
- **Every shipped env carries a witness that `certify` replays on a FRESH engine** (the `witness_replay` stage). If you change engine dynamics, existing witnesses must still replay to a win, or the env is (correctly) rejected. This is the safety net — a bad witness can never ship.
- **Determinism:** no wall-clock and no global RNG in `materialize`/`step`; use `random.Random(spec.seed)`. Same spec+seed ⇒ identical level and trajectory.
- **Reward isolation:** `StepResult.reward` is the canonical **sparse** goal reward (fires only when the goal predicate flips, then the episode ends). The dense progress signal lives in `info['dense']` and is **logged-only** — never read by `agent/` or `oracle/`, never an optimization target.
- **Heading substrate (aim-launch) invariants** — all mirror the platformer's discipline:
  - **Fully analytic, one shared primitive.** The projectile is integrated by `engine/heading/level.py::step_projectile` (fixed dt/substeps, swept collision) — used by BOTH the engine (tick-by-tick) AND the generator's hittable-by-construction check (`simulate_shot`/`any_aim_hits`), so generator prediction and engine replay can NEVER diverge. No pymunk for Family 1 (stationary launcher) → reused-vs-fresh is trivially bit-identical. The oracle still **prefix-replays from `reset()`, never `restore()`** (uniform with the platformer, forward-compat with future mobile families). `step()` draws **zero** randomness / no wall-clock.
  - **Integer aim units.** The aim vector `(ax_u, ay_u)` is stored as integers (`aim_unit` px/s each) → exact, drift-free `abstract_key` and a finite visited-set (just the small aim grid). `snapshot()` keeps the REAL `t`; `abstract_key` folds `t → t mod P` via `HeadingLevel.mover_period_lcm()` (excludes agent-reactive movers — Phase 2).
  - **FIRE-to-resolution.** The oracle's launch macro is `[FIRE] + [WAIT]*flight_cap`; the projectile resolves (hit→won / miss→spent, both terminal) WITHIN the macro, so `proj` is `None` at every macro boundary and never enters the frontier. A missed shot is a dead-end, not a search node.
  - **Positive-only + non-trivial.** Oracle returns `SOLVABLE`(+witness) or `UNKNOWN`, never `UNSOLVABLE` (a hit between representable aim units is `UNKNOWN`). The generator places the target hittable **on the discrete aim grid** (tolerance ≥ ½ aim resolution) yet NOT hittable by the naive aims (`fire-default-aim`, sweeps) so `degeneracy_naive` has teeth.
  - **`reset()` scrubs every mutable field** (`aim/fired/proj/won/spent/_flight`). The platformer's minimal reset never had consumables; a stale field silently corrupts the oracle's reused engine.
- **Action space:** grid/platformer use `{up,down,left,right,wait}` (all interactions auto-resolve on tile entry; platformer remaps `UP`=jump). The shared `Action` enum was **extended** (not replaced) with heading verbs — aim-launch `AIM_LEFT/RIGHT/UP/DOWN`, `FIRE`, and twin-stick `TURN_LEFT/RIGHT`, `THRUST`; every substrate's `action_space()` returns only its own subset, `.delta` returns `(0,0)` for all the new verbs, and each engine treats other-family actions as inert no-ops — so grid/platformer are unaffected and existing witnesses replay identically. `EnemyKind{PATROL,CHASE}` (`dsl/entities.py`) is now the shared determinism-class vocabulary drawn by BOTH grid (`Enemy.kind`) and heading — string values `'patrol'`/`'chase'` preserved so the grid fold is unchanged.
- **LLM generation is schema-constrained + substrate-dispatched:** `dsl/json_schema.py::build_env_schema(substrate)` returns the grid schema by default (`{stages, generator, reward, horizon}`, objectives filtered to the classic 5 via `_GRID_OBJECTIVES` so `hit_target` never leaks) and a small heading schema (`{heading, reward, horizon}`) for `Substrate.HEADING`. `GeneratorSpec.heading` is an optional nested block dropped from `to_dict` when `None`, so grid/platformer `spec_hash` is byte-identical. `substrate`/`seed`/`command` are injected by us. The LLM client is provider-agnostic — OpenAI default, Grok via `OPENAI_BASE_URL`/`LLM_PROVIDER`.
- **Coherence ablation is sound only because grid BFS is complete; NEVER claim load-bearing on a positive-only substrate.** `checks/coherence.py` may return SATISFIED-by-ablation *only* when the oracle can return UNSOLVABLE (grid). On platformer/heading, `_audit_positive_only` reports present mechanics as UNKNOWN_NECESSITY — an ablated env that fails to re-solve is a search failure, not a proof. And **keep the barrier, delete the affordance**: to test a door, ablate `keys=()` (door stays shut), never delete the door (deleting an obstacle only eases the level and can't prove necessity). Skip affordance-ablation when the key/button is itself a `COLLECT_KEY`/`PRESS_BUTTON` sub-goal (its removal is trivially unsatisfiable) — use the witness-usage check instead.
- **Load-bearing-by-construction door placement must stay solvable.** `generators.py` carves a BFS-shell chokepoint to force a gate; it only walls FREE, UNOCCUPIED cells and **verifies agent/target/all occupied cells stay reachable through the gap** (else it skips that layer), and commits atomically only when a key/button can be placed. certify's oracle is the backstop — a bad carve ⇒ UNSOLVABLE ⇒ rejected, never shipped. The reserved `spine` is extended through the carved gap so later hazards don't block the only route. Determinism preserved (no RNG in the carve; `random.Random(seed)` elsewhere).

## Testing

`tests/test_core.py` covers the load-bearing invariants (determinism incl. the real-`t` round-trip, oracle soundness + witness replay, degeneracy rejection, per-mechanic correctness, the sparse-reward contract, platformer certify+replay). `tests/test_heading.py` covers the aim-launch substrate (determinism + fire round-trip, `reset()` consumable-scrub, oracle soundness + fresh-engine witness replay, positive-only honesty, hittable-by-construction + naive rejection, generator↔engine `simulate_shot` byte-identity, grid `spec_hash` unchanged + no objective-leak into the grid LLM schema). The coherence layer: `tests/test_requirements.py` (prompt→DAG extraction), `tests/test_coherence.py` (ablation verdicts on hand-built ASCII levels + positive-only honesty), `tests/test_generation_coherence.py` (the generator materializes a *load-bearing* key, not a cosmetic one), `tests/test_theme.py`, `tests/test_usage.py` (cost meter), `tests/test_library_sweep.py` / `tests/test_report.py` (pure aggregation). Keep grids/worlds small in tests so search stays instant.

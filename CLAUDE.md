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
python -m certgym.cli --sweep-budget      # oracle budget vs solvable-rate curve

pytest -q                                 # full suite (fast, deterministic)
pytest tests/test_core.py::test_shipped_witness_actually_solves -q   # a single test
```

Use `.venv/bin/python` when invoking scripts outside an activated venv. Secrets load from `.env` via `config.py` (python-dotenv); with no key, `RunConfig.offline` is True and the whole pipeline still runs.

## Architecture: one certify gate, pluggable substrates

The flow (see the ASCII diagram in `README.md`): `text -> EnvSpec (LLM) -> materialize -> certify -> repair-or-ship -> agent plays -> metrics`.

Two data levels: **`EnvSpec`** is high-level *intent* the LLM emits (objective + template + typed knobs); **`Level`** (grid) / **`PlatformerLevel`** is the concrete, materialized world. `engine/compose.py::materialize` dispatches `EnvSpec -> concrete level` by substrate. This split is deliberate: the LLM owns intent, procedural code guarantees structural validity.

The certify gate (`checks/pipeline.py::certify`) is **substrate-agnostic** and runs cheapest-first, fail-fast: `static → instantiate → degeneracy_pre → oracle → witness_replay → degeneracy_post`. Each stage is a metrics-funnel row; an env `ships` only if all pass. It depends only on the `Engine` ABC (`engine/base.py`) and the `Oracle` ABC (`oracle/base.py`) — never on grid- or platformer-specifics.

**To add a substrate** you touch only its own files plus the three registries — nothing in `checks/`, `metrics/`, `recording/`, or the repair loop changes:
- `engine/<sub>/engine.py` — an `Engine` subclass (incl. a `validate()` classmethod for the static stage).
- `oracle/<sub>_*.py` — an `Oracle` subclass.
- `engine/<sub>/generators.py::materialize` — `EnvSpec -> concrete level`.
- register in `engine/registry.py`, `oracle/registry.py`, `engine/compose.py`.

Generation lives in `generation/`: `generator.py` (LLM path) + `mock.py` (offline keyword path) + `repair.py` (the generate→certify→feedback→retry loop) + `llm_client.py` (provider-agnostic). Metrics in `metrics/`, recording/GIFs in `recording/`, batch orchestration in `pipeline/`.

## Invariants that MUST be preserved (each caused or would cause a subtle bug)

- **Grid `snapshot()` keeps the REAL timestep, the monotonic `stage` index, and live chase-enemy positions; `dedup_key()` folds `t → t mod P` where `P = lcm` of PATROL periods only.** The oracle (`oracle/grid_bfs.py`) uses `snapshot()` to restore and `dedup_key()` for its visited-set. Never fold `t` into `snapshot` (corrupts `obs['t']` and horizon/truncation on replay); never use `snapshot` as the visited key (enemy-free levels never dedup → WAIT-loop state blow-up). **Patrol** enemies are a pure function of `t` (folded); **chase** enemies are genuine state carried in `snapshot` and NEVER folded (their position depends on the agent's trajectory, not `t`) — and they must be excluded from `P` (a chase enemy's `period` is 0 and would zero the lcm; use `Level.patrol_period_lcm()`).
- **Grid win is a staged quest:** an ordered tuple of stages, each an `all_of` conjunction of typed sub-goal leaves (`reach_goal`/`collect_all`/`pick_and_place`/`collect_key`/`press_button`). The engine carries a monotonic `stage` int (in `snapshot`, so it flows into `dedup_key` and keeps BFS complete); win = all stages cleared in order. The 3 classic objectives are the degenerate single-stage/single-leaf case (`Level.resolved_stages()` returns `((objective,),)` when `stages` is empty) → zero migration. Non-triviality (`min_solution_len`) scales ×#stages.
- **Chase-enemy dynamics are memoryless + deterministic:** next cell is a pure function of `(agent_pos, enemy_pos, walls, doors, boxes)` with a fixed UP/DOWN/LEFT/RIGHT tie-break and Bresenham line-of-sight aggro — no per-enemy memory, so determinism and witness-replay hold and BFS stays complete. The agent/enemy **swap** (trading cells in one tick) is death for chase enemies only (patrol semantics are unchanged, so existing envs/witnesses replay identically). Cap: ≤1 chaser and grid ≤12×12 (enforced in `generators.py`) so the `agent × chaser` state space stays tractable.
- **The platformer oracle expands nodes by RE-SIMULATING the action prefix from `reset()`, never via `restore()`.** pymunk's solver state isn't captured by position+velocity, so a restored snapshot diverges from a clean replay. Prefix-replay makes search transitions byte-identical to witness replay, which is the only reason witnesses reproduce. Keep it.
- **Platformer certification is positive-only:** the oracle returns `SOLVABLE` (with a replayable witness) or `UNKNOWN`, **never `UNSOLVABLE`**. Reported platformer solvable-rate is an honest lower bound; a not-found is a reject, not a proof of unsolvability. Grid BFS is complete (may return `UNSOLVABLE`).
- **Every shipped env carries a witness that `certify` replays on a FRESH engine** (the `witness_replay` stage). If you change engine dynamics, existing witnesses must still replay to a win, or the env is (correctly) rejected. This is the safety net — a bad witness can never ship.
- **Determinism:** no wall-clock and no global RNG in `materialize`/`step`; use `random.Random(spec.seed)`. Same spec+seed ⇒ identical level and trajectory.
- **Reward isolation:** `StepResult.reward` is the canonical **sparse** goal reward (fires only when the goal predicate flips, then the episode ends). The dense progress signal lives in `info['dense']` and is **logged-only** — never read by `agent/` or `oracle/`, never an optimization target.
- **Action space is 5** (`{up,down,left,right,wait}`); all interactions (collect/open/push/carry/place/die) auto-resolve on entering a tile. Platformer reuses the same enum with `UP` = jump.
- **LLM generation is schema-constrained:** the model emits only `{stages, generator, reward, horizon}` via strict `json_schema` (`dsl/json_schema.py`); `substrate`/`seed`/`command` are injected by us. `stages` is a FLAT array (stages → `all_of` → typed leaves) — no recursion — so structured outputs still guarantee schema conformance and the only failures reaching the repair loop are *semantic*. The LLM client is provider-agnostic — OpenAI default, Grok via `OPENAI_BASE_URL`/`LLM_PROVIDER`.

## Testing

`tests/test_core.py` covers the load-bearing invariants (determinism incl. the real-`t` round-trip, oracle soundness + witness replay, degeneracy rejection, per-mechanic correctness, the sparse-reward contract, platformer certify+replay). Keep grids small in tests so BFS stays instant.

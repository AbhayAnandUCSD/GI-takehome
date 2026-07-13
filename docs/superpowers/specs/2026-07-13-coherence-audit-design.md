# Coherence Audit + Requirement DAG + Environment Library — Design

**Date:** 2026-07-13
**Branch:** `feat/coherence-audit`
**Status:** design (for morning review) — implementation proceeding autonomously overnight per explicit authorization.

---

## 1. Problem (empirically proven, not hypothesized)

`certgym` certifies that an env is **solvable, non-trivial, and not naive-solvable**. It has **no notion of whether a requested mechanic is *load-bearing*** — i.e. whether the level actually *requires* the key / box / hazard / enemy / teleporter the prompt asked for. So a prompt like *"find the key to unlock the door"* ships a level that is solvable **without ever touching the key** — the key and door are cosmetic.

This was confirmed with a complete-BFS ablation probe over the offline generator (5 seeds each):

| Prompt | Mechanic | Verdict (5 seeds) |
|---|---|---|
| find the key to unlock the door | key/door | **COSMETIC 5/5** |
| push the boxes out of the way | boxes | **COSMETIC 5/5** |
| deadly lava you must cross | hazards | **COSMETIC 5/5** |
| avoiding the patrolling guards | enemies | **COSMETIC 5/5** |
| use the teleporter | teleporter | COSMETIC 4/5, load-bearing 1/5 |
| two keys, two doors | key/door (set) | **load-bearing 5/5** |

### Root cause (in `engine/grid/generators.py::materialize`)
- **Doors/keys/buttons** are placed on *a* shortest path ("the spine"), but nothing verifies the door is a **graph cut**. Alternate routes (from `_ensure_connected` tunnels, OPEN/ROOMS/CORRIDORS templates) bypass a single door → the key is never needed. Two+ gates happen to jointly cut the graph, which is why the multi-gate case is load-bearing *by luck, not construction*.
- **Boxes** are placed **off the spine** (`c not in spine`, line 413) → they never block the solution → sokoban pushing is never required (cosmetic **by construction, 100%**).
- **Hazards** are placed **off the spine** (line 405) → the optimal path always avoids them → "must cross the lava" is never enforced (and *cannot* be under lethal-hazard semantics).
- **Enemies** are placed on arbitrary free cells with no guarantee of intersecting the solution's space-time → "avoid the guards" almost never forces a wait/detour.
- **Teleporters** have spread endpoints but no necessity guarantee → usually an unused decoration.

### Why the existing gate misses it
- `degeneracy_naive` runs `engine_cls.naive_policies()`. **Grid exposes no naive policies** → the stage is a **no-op for grid**. It's the platformer's difficulty gate only.
- `degeneracy_post` only checks witness length ≥ a floor — length says nothing about *which mechanics were used*.

**The cosmetic-ness is a property of `materialize` (placement), independent of whether the spec came from the LLM or the mock** — both call the same generator. This scopes the fix cleanly: placement + a new certify stage, not prompt engineering.

---

## 2. What we're building

Three additive components + fixes, on `feat/coherence-audit`, **main untouched**:

1. **`certgym/requirements/extract.py`** — deterministic `command -> RequirementDAG`. The auditable "what did the user ask for," independent of the generator. Typed required-elements with dependency edges + counts + a `check(Level)` per node.
2. **`certgym/checks/coherence.py`** — ablation-based **load-bearing audit**. For each required mechanic: verify *present* AND *load-bearing* by mutating the `Level` and re-running the oracle. Classifies `satisfied / missing / cosmetic / degenerate / semantic-mismatch`. Wired as an **optional new certify stage** (`coherence`) that can reject → repair.
3. **`certgym/theme/` (semantic skin vocabulary)** — noun → visual identity (robber/guard/zombie → enemy skin; gun/cannon/bow → launcher; coin/gem/star → pickup; lava/spikes → hazard). **Pure presentation — provably cannot affect certification.** Shares the same noun-parse front-end as (1). Makes the library artifact beautiful.
4. **Environment library + dense sweep** — a feature×combo corpus run through materialize→certify→extract→coherence, catalogued into a report. Offline (free, exhaustive) + an LLM sweep (spec-quality signal, gpt-4.1-mini→gpt-4.1→gpt-5 escalation, hard **$100** cap).
5. **Fixes** — make mechanics **load-bearing by construction** in `materialize` so envs pass the new `coherence` stage, TDD, invariants preserved.

---

## 3. The load-bearing ablation framework (core algorithm)

Given a certified `Level` with shortest witness length `L0` (from the oracle), classify each mechanic by **mutate-then-re-run-the-oracle**:

| Mechanic class | Members | Ablation | Verdict rule (grid, complete oracle) |
|---|---|---|---|
| **Blocking** | key/door, button/door, box | make the gate **impassable** (door/box → wall; remove opener) | re-run: still `SOLVABLE` ⟹ **COSMETIC** (provably bypassable); `UNSOLVABLE` ⟹ **load-bearing** |
| **Constraint** | hazard, patrol/chase enemy | **remove** the element | re-run: `L_abl < L0` ⟹ **load-bearing** (forced detour/wait); `L_abl == L0` ⟹ **COSMETIC** |
| **Shortcut** | teleporter | **remove** the element | re-run: `L_abl > L0` or `UNSOLVABLE` ⟹ **load-bearing** (real shortcut); `== L0` ⟹ **COSMETIC** |
| **Objective-enforced** | collect_all pickups, carry item→target | n/a — the *win predicate* requires them | always load-bearing (presence-only check) |

Test **per-element** (is *this* door needed) and **as-a-set** (is the door-set needed) — the multi-gate case shows they differ.

### Soundness & honest limits
- **Grid**: BFS is complete → both directions are **proofs**. Cosmetic = proven bypassable; load-bearing = proven necessary.
- **Platformer / heading**: oracle is **positive-only** (`SOLVABLE`/`UNKNOWN`, never `UNSOLVABLE`). So we can prove **cosmetic** (ablated env still `SOLVABLE`) but **cannot prove load-bearing** (ablated `UNKNOWN` ≠ unsolvable). The audit reports `cosmetic` vs `unknown-necessity` there, never a false "load-bearing" claim. This mirrors the platformer's existing positive-only honesty invariant.
- Determinism: every ablation is a pure `dataclasses.replace` on the frozen `Level`; oracle re-run is seeded and side-effect-free. Same input ⟹ same verdict.

---

## 4. Requirement extractor (`requirements/extract.py`)

`extract(command) -> RequirementDAG`. Deterministic keyword/rule parse (a stricter, auditable sibling of `mock.py`'s parser — but it emits *requirements*, not generator knobs).

- **Requirement** = `{kind, count?, must_be_load_bearing: bool, check(Level)->Status, note}`. Kinds: `key_gates_door`, `button_gates_door`, `box_push_required`, `hazard_present`/`hazard_forces_detour`, `patrol_enemy`, `chase_enemy`, `teleporter_used`, `collect_n`, `carry_item`, `multi_room`, `reach_goal`.
- **DAG edges** = dependencies: `collect/press/pick THEN reach_goal` (staged order), `key -> door` (key enables door). Edges are checked against `Level.resolved_stages()` order.
- **Counts**: "two keys", "three coins" → exact-count requirements.
- **Semantic-mismatch flags**: "cross the lava" under lethal-hazard grid → emit a requirement marked `unsatisfiable_semantics` so the audit reports the intent gap rather than silently "passing."

The extractor is the **ground-truth spec-oracle**: it never trusts the generator. The env-library sweep diffs `extract(command)` (asked) vs `coherence(Level)` (delivered).

---

## 5. Coherence audit + new certify stage (`checks/coherence.py`)

- `audit(command, level, engine_cls, oracle, cfg) -> CoherenceReport` — runs the requirement extractor, then the ablation framework per required mechanic, returns per-requirement `Status` + an overall verdict.
- **New certify stage `coherence`** (inserted after `witness_replay`, before `degeneracy_post`): fails if any `must_be_load_bearing` requirement is `cosmetic`/`missing`. Reject reason feeds the existing repair loop (`generation/feedback.py`). **Off by default via a `cfg` flag** initially, so existing metrics/tests are unaffected until we flip it after the fixes land.
- Cost: one extra oracle run per required mechanic. Cheap for grid (BFS is fast on ≤24² grids). The stage records its cost in the funnel like every other stage.

---

## 6. Environment library + sweeps

**The library is a literal on-disk directory** (`library/`), one browsable subfolder per generated+tested env, so a human can open any entry and see the world, its proof, the agent playing it, and its coherence verdict:

```
library/<prompt-slug>__seed<N>/
  spec.json        # the EnvSpec (intent)
  level.txt        # ASCII layout of the materialized Level
  witness.json     # the oracle's proof solution (action list)
  play.gif         # side-by-side GIF: oracle proof | agent play (reuses recording/gif.py)
  coherence.json   # requirement DAG + per-requirement load-bearing verdicts
  README.md        # human summary: prompt, mechanics, coherence verdict, theme skin
```

- **Enemies** are `chase` (homing) or `patrol` (fixed set pattern) — modeled as distinct requirement kinds (`CHASE_ENEMY` / `PATROL_ENEMY`), each with its own load-bearing test.
- **Corpus** (`corpus/`): a structured matrix — each mechanic × each template × difficulty × a few phrasings, plus combos ("key + patrol + hazard", staged quests, multi-dungeon-ish). Deterministic offline generation, seeds 0..N.
- **Offline sweep** (free): materialize→certify→extract→coherence for every corpus entry, **emitting a `library/` entry per env**. Catalogue: ships? each requirement satisfied/cosmetic/missing? Aggregate the coherence matrix.
- **LLM sweep** (≤$100, live spend tracking): run curated + `commands*.txt` through the real generator; escalate `gpt-4.1-mini → gpt-4.1 → gpt-5` on rejected/incoherent specs. Measures **spec quality** (does the LLM pick the right knobs/objective/staging for a prompt) — orthogonal to the placement bug. Compare offline vs LLM coherence.
- **Report** (`docs/` + an HTML Artifact): coverage matrix, ship-rate, **coherence-rate before/after fixes**, top failure modes, themed thumbnails.

---

## 7. Fixes (make mechanics load-bearing by construction)

TDD, each preserving determinism / oracle-soundness / witness-replay:
- **Doors/keys/buttons**: place the gate at an **articulation point** (cut vertex) of the free-space graph between agent-region and goal-region, so the key is provably required. Fall back to current behavior if no cut exists (and let the `coherence` stage reject).
- **Boxes**: place a box on a **1-wide chokepoint on the spine** with a pushable free cell beyond → pushing required.
- **Hazards**: place to **force a detour** (chokepoint-adjacent) = load-bearing avoid-obstacle; and have the extractor flag "cross/through" phrasings as semantic-mismatch (can't cross lethal hazards).
- **Enemies**: place patrol so its space-time cycle **intersects the spine** (forces a wait/detour); start chase enemy to force a detour.
- **Teleporters**: place so the portal is the **shortest route** (or don't claim necessity for decorative ones).

**Fix philosophy = BOTH**: add the `coherence` gate (the certificate gains teeth — it now *proves* each requested mechanic is load-bearing) AND fix placement so envs actually pass it (otherwise ship-rate craters). The gate is the durable artifact; placement is what makes it pass.

---

## 8. Invariants to preserve (from CLAUDE.md)
- Determinism: no wall-clock / global RNG in materialize/step; `random.Random(seed)`.
- Oracle soundness + witness replay on a fresh engine.
- Grid snapshot/dedup_key semantics (real `t` in snapshot, folded `t mod P` in dedup; chase enemies never folded).
- Platformer/heading positive-only honesty.
- Reward isolation (sparse canonical; dense logged-only).
- `spec_hash` byte-stability for grid/platformer (theme + requirements are out-of-band; don't touch `to_dict`).

---

## 9. Deliverables (by morning)
1. `requirements/extract.py` + `checks/coherence.py` + `theme/` + tests (green).
2. Env-library corpus + offline sweep results + LLM sweep results (<$100, actual spend reported).
3. A findings report + HTML library artifact (themed).
4. Placement fixes on the branch, coherence-rate before/after.
5. Adversarially-reviewed findings; PR opened; CLAUDE.md + memory updated for any staleness found.

## 11. Map-workflow refinements (2026-07-13, 9-agent audit, 92 raw gaps)

The cross-substrate map confirmed the grid findings and added:

**Audit algorithm refinements**
- **Keep-the-barrier, delete-the-affordance.** Obstacles (closed doors, boxes, hazards, walls) only *ease* the level when removed, so removing them can never flip solvability. To prove a **door** load-bearing, ablate the **key** (`replace(level, keys=())` — door stays shut) and expect `UNSOLVABLE`; for a **button**-door, `replace(level, buttons=())`. **Caveat:** if the key/button is referenced by a `COLLECT_KEY`/`PRESS_BUTTON` objective leaf, removing it makes the quest trivially unsatisfiable → skip affordance-ablation, use the witness-usage check.
- **Witness-usage check (free, all substrates).** The winning witness is already replayed in certify (`pipeline.py:100-106`). Read `StepResult.event` (`COLLECT_KEY/OPEN_DOOR/PRESS_BUTTON/PUSH_BOX/TELEPORT`). If a materialized interactive mechanic's event never fires on the winning trajectory → not exercised → cosmetic. Highest-leverage necessity signal on platformer/heading (add spring-bounce/enemy-stomp events there).
- **Positive-only (platformer/heading) = honest-only.** Ablation can only *prove cosmetic* (remove → still `SOLVABLE`); it can never prove necessity (removal→`UNKNOWN` is a search failure, not a proof). So on these substrates: hard-reject on demonstrated-cosmetic, prefer witness-usage for necessity, at most **WARN** on necessity. Platformer exception: its naive policies are complete/deterministic → remove an enemy and re-run `naive_solvable`; a new hold-RIGHT win proves the enemy was the sole blocker (load-bearing).
- **Staged-order 'THEN' needs permute-and-re-solve, not ablation** (grid `engine.py:176` clears already-satisfied leading stages against cumulative state → latching-after-non-latching is winnable out of order).

**Integration blockers (must fix or the stage is invisible/unsteerable)**
- Thread `command` (or a prebuilt requirement set) into `certify()` — today `repair.py:52` calls it without the `command` it holds (`repair.py:40`), so a **missing** mechanic is structurally undetectable.
- Append `'coherence'` to `metrics/funnel.py::STAGE_ORDER` or `build_funnel` silently drops the row.
- Add a `'coherence'` key to `generation/feedback.py::_ADVICE` so the repair loop can steer on the reject.
- Give `GridEngine.naive_policies()` (greedy-to-subgoal, random-walk, hold-direction) — grid inherits `[]` so `degeneracy_naive` is a **proven no-op for grid** today; a dumb win also proves a door bypassable (cheap complement to ablation).

**Additional confirmed bugs (beyond the original 4)**
- **Buttons are degenerate**: one press opens **all** button-doors (`grid/engine.py:288-293`).
- **`derive_mechanics` never emits `MULTI_ROOM`** (enum member is dead) and **collapses patrol/chase** into one `ENEMIES` bucket → coverage can't see them. Fix both before diffing requested-vs-derived.
- **Platformer lava is inert**: placed only inside gaps, which already kill by fall-out — lava only re-kills an already-dead agent, yet 8 `lava`/`gaps` commands are **live in `--platformer`**.
- **Heading "hit the bullseye over the wall" produces no wall** (sideview/loft hardcode `obstacles=()`; `HeadingSpec` has no wall field) — the CLAUDE.md-advertised example is itself incoherent. Arena chaser is slower than the agent (120<200) and LOS-blocked by its own cover → toothless.
- **Metrics label mechanic *presence* as "usage"** (`table.py`), inflating the coherence story — add a `coverage_necessary%` beside it.

**Doc staleness** (delegated to a fix agent): CLAUDE.md says 6 certify stages (really 7 — `degeneracy_naive`); README says "5-part"/"6-stage" inconsistently, "19 prompts" (really 20), describes heading as one side-view family (really 3), and its repo-layout omits the whole heading substrate.

## 10. Open questions (defaulted; flag in AM if wrong)
- Hazard semantics: keep lethal + flag "cross" as mismatch (chosen) vs introduce crossable-at-cost hazards (bigger change, deferred).
- `coherence` stage default: **off** until fixes land, then propose flipping on in the PR.
- Theme depth: emoji/palette skin now; sprite art deferred unless time permits.

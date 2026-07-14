# Grid aim-and-shoot — design spec

**Status:** design, pre-implementation
**Date:** 2026-07-13
**Branch target:** a new branch off `feat/heading-substrate` (grid-only feature; does not touch the heading substrate's files)

## One line

Add a **ranged aim-and-shoot mechanic to the grid substrate** so the grid — the harness's strongest, *complete*-oracle substrate — exercises GI's controller **mouse-delta (deltaX/deltaY) aim channel**, while keeping the complete BFS oracle intact by certifying aim **analytically, out of the search**.

## Why (the submission thesis)

GI's vision policy outputs `move fwd/back/left/right` **+ `mouse deltaX/deltaY`** — locomotion *plus* a look/aim channel. The grid and platformer substrates only drive locomotion; nothing exercised the aim channel. This feature folds the aim channel **into the grid spine** (rather than a separate physics substrate) so the submission is one tight, digestible story: *type a command → a certified grid where the agent must **navigate AND aim**, proven solvable by a complete oracle.*

The headline intellectual move: **the control channel can be arbitrarily rich because certification treats aim analytically (finite enumeration), not by brute-force search.** We get the literal, persistent, component-wise deltaX/deltaY model *and* keep a complete oracle (proves SOLVABLE **and** UNSOLVABLE + shortest witness).

## Goals / non-goals

**Goals (v1)**
- A grid agent that carries a persistent integer aim vector `(dx, dy)`, nudged component-wise by `AIM_LEFT/RIGHT` (dx) and `AIM_UP/DOWN` (dy) — the literal mouse deltaX/deltaY mapping — and a `FIRE` action that casts an instantaneous ray.
- A **remote switch** entity that a shot triggers, opening a **keyless door** (reuses the existing door/`doors_open` machinery). Objective stays `reach_goal`; the shot is forced by geometry.
- **Hazard-lane geometry**: the switch is hittable across a lava lane the agent cannot walk, on an oblique slope so naive/default aim misses.
- The existing **complete grid BFS** certifies solvability with **zero aim dimensions added to the search state**, via a two-level scheme (analytic aim solver + aim-free BFS with a precomputed `SHOOT_k` abstract action).
- Fully **additive**: non-ranged grid levels are byte-identical (existing witnesses replay unchanged, `spec_hash` unchanged, determinism/round-trip tests untouched).

**Non-goals (v1 — explicitly deferred)**
- **No moving enemies on ranged levels** (patrol or chase). This removes any interaction between the shot's dwell time and `t`, so folding aim out of the search is trivially sound. Enemies + aim is a later extension.
- No projectile flight / physics — the shot is an instantaneous discrete raycast.
- No new "window/grate" tile — we reuse lava (the hazard lane). (A `grate` tile that blocks walk but passes shots is a possible later legibility upgrade.)
- Heading substrate is untouched; its files are not edited.

## The mechanic (concrete semantics)

- **Aim state.** `aim: (dx, dy)`, integers, each component clamped to a small envelope `[-K, K]` (K ≈ 4–6, a `GeneratorSpec` knob). Persists across all actions (true "option 3" persistence). Initialized to a fixed default `aim0` in `reset()`.
- **Aim nudges.** `AIM_LEFT`: dx−1, `AIM_RIGHT`: dx+1, `AIM_UP`: dy−1, `AIM_DOWN`: dy+1 (screen coords, y grows down), each clamped to `[-K, K]`. These map to mouse deltaX (left/right) and deltaY (up/down).
- **FIRE.** Casts an instantaneous ray from the agent cell along the *reduced* direction `(dx, dy) / gcd` using the shared Bresenham primitive. The ray stops at the first **wall**; hazards (lava) do **not** block the ray (this is the load-bearing trick — grid LOS already ignores hazards). If the ray reaches a **remote switch**, that switch fires: its linked door(s) open (`doors_open` updated). A `(0,0)` aim makes FIRE a no-op.
- **Remote switch → door.** A `RemoteSwitch(pos, ref)` is a button that can *only* be triggered by a shot (it is walk-unreachable across the lava lane). `ref` links it to a keyless `Door(ref)` exactly as key↔door matching works today. Objective = `reach_goal(exit)`; the door blocks the only path, so the shot is required.
- **Optional explicit leaf.** A `shoot_target` sub-goal leaf (satisfied ⟺ switch k triggered) is a cheap add for the "the shot itself is a checked objective" flavor and to scale non-triviality in staged quests. v1 leads with the instrumental switch→door; the leaf is included if it falls out cheaply.

## The two-level certification (the core design)

Aim is **not** part of the BFS state. Justification — two properties make folding it out **sound and complete**:
1. **Freely settable from any cell.** `AIM_*` nudges don't depend on position; from any cell you can dial any aim in `[-K,K]²` in a bounded number of steps.
2. **Consumed only instantaneously, at FIRE.** Aim never affects movement or any other transition.

Therefore two states differing *only* in aim are reachability-equivalent → dropping aim from the visited-set loses no solutions (complete) and admits no false positives (sound).

**Level 1 — aim solver (finite enumeration, no search).** Using the one shared raycast primitive, precompute per firing cell `c` the set `hittable[c] = { switch k : ∃ aim ∈ [-K,K]², raycast(c, aim, walls) reaches k }`, plus, for each hit, a concrete minimal `AIM…+FIRE` sequence and its length. Cost: O(cells × |aim grid| × ray length), done once. This is the grid analog of the heading substrate's `any_aim_hits` / hittable-by-construction.

**Level 2 — navigation oracle (existing complete BFS).** Runs over the **classic aim-free grid state** `(agent × inventory × doors_open × stage × triggered-switches × t)`. Crucially, **the search does not enumerate the primitive `AIM_*`/`FIRE` verbs at all** — its action set is the grid move/wait actions plus, on any cell `c`, one `SHOOT_k` **macro** per target `k ∈ hittable[c]`. The macro's effect flips `doors_open` for k's door (and marks switch k triggered). Because the search never dials aim, **aim is a search-time constant (`aim0`)** — it adds zero state dimensions and there is nothing to fold. Solvable ⟺ BFS reaches the goal (possibly via `SHOOT_k` macros). Because `SHOOT_k` availability exactly captures what is concretely achievable from `c` (aim is freely dialable *in the concrete world*, enumerated in Level 1), the abstract search is *exact*, so UNSOLVABLE remains a real proof.

**Witness expansion.** The oracle's abstract plan contains `SHOOT_k @ c` steps. To emit a *replayable* concrete witness, expand each `SHOOT_k` into concrete actions: (canonically re-zero aim to `aim0`, then) minimal `AIM_*` nudges to a hitting aim for k from `c`, then `FIRE`. The concrete witness is a plain list of grid `Action`s; the `witness_replay` gate replays it on a **fresh** engine and confirms the win. Solvability/unsolvability are exact and independent of aim-nudge accounting; the witness is optimal up to the per-shot nudge count.

## Data-model / DSL changes (`certgym/dsl/`)

- `schema.py`:
  - `RemoteSwitch` frozen dataclass (`pos`, `ref`), beside `Key`/`Door`.
  - `Level.remote_switches: Tuple[RemoteSwitch, ...] = ()` (defaulted → existing Levels + hashes unchanged).
  - `ObjectiveType.SHOOT_TARGET` (optional explicit leaf).
  - `Mechanic.RANGED` + a branch in `derive_mechanics`.
  - Optional nested `RangedSpec` on `GeneratorSpec` (knobs: `aim_max_u = K`, `n_switches`), modeled byte-for-byte on `HeadingSpec` — **dropped from `to_dict` when `None`** so non-ranged grid `spec_hash` is byte-identical.
- `json_schema.py`:
  - Add `SHOOT_TARGET` to `_GRID_OBJECTIVES` (the intended *inverse* of the leak-guard: `shoot_target` is a genuine grid leaf; it must not leak into the heading schema, which fixes its objective and never reads the enum).
  - Add the `ranged` block to the grid `generator` schema + parse in `spec_from_llm`.
- `validators.py`: `SHOOT_TARGET` requires ≥1 remote switch; validate `remote_switches` in-bounds; a ranged-aware branch so a pocket-sealed (walk-unreachable) switch is **not** rejected as "unreachable/in-wall".

## Engine changes (`certgym/engine/grid/engine.py`, `types.py`)

- Action verbs already exist in `types.py` (`AIM_*`, `FIRE`, inert `.delta == (0,0)`); no enum change. Add `Event.SHOOT`.
- `__init__`: `self._has_ranged = bool(level.remote_switches)`; build a `pos → switch` lookup; cache aim bounds.
- `reset()`: initialize `self.aim = aim0` and `self.triggered = frozenset()` — scrub every mutable field.
- `action_space()`: return `list(GRID_ACTIONS) + [AIM_LEFT, AIM_RIGHT, AIM_UP, AIM_DOWN, FIRE]` **only when `_has_ranged`**, else exactly `list(GRID_ACTIONS)` (preserves the invariant that grid never advertises heading verbs on existing levels). Note: `action_space()` exposes the primitive aim verbs to *agents/policies and concrete witness replay*; the **oracle deliberately ignores them** and searches over `SHOOT_k` macros instead (see Oracle changes).
- `step()`: handle `AIM_*` (nudge + clamp) and `FIRE` (raycast + trigger) **at the top, returning before `_resolve_move`**, so they never touch `_enter_effects`/teleport (avoids the delta-`(0,0)` re-fire bug the current `action_space()` comment warns about).
- Shared module-level `_raycast(cell, aim, walls, switches)` (factor the Bresenham loop out of `_los_clear`), used by **both** the FIRE handler and the generator/oracle hittability check — the "generator prediction can never diverge from engine replay" discipline (mirrors heading's `step_projectile`).
- `snapshot()`/`restore()`: append/unpack `aim` and `triggered` **only when `_has_ranged`** → non-ranged snapshots byte-identical. `aim` is kept in `snapshot` for faithful `restore` during concrete witness replay; during the oracle search it never varies (the search issues no `AIM_*`), so it does not expand the visited-set.
- `dedup_key()`: add `triggered` (it already carries `doors_open`). `aim` is present in `snapshot` but constant (`aim0`) across all searched states, so it contributes no branching — no special-casing needed beyond keeping the search's action set free of `AIM_*`/`FIRE`.
- `naive_policies()` (new classmethod): `fire-default-aim` + a nudge-then-fire ladder (mirror heading) so `degeneracy_naive` has teeth.
- `state()`/ascii render: expose `aim`, `heading_vec`, switch/door/target obs and glyphs.

## Oracle changes (`certgym/oracle/grid_bfs.py`)

- Core `solve()` stays complete-BFS. For ranged levels the search action set is **grid move/wait actions + `SHOOT_k` macros** — it **excludes** the primitive `AIM_*`/`FIRE` verbs that `engine.action_space()` returns (so aim never enters the search). This is the one place the oracle diverges from "just enumerate `action_space()`": it substitutes macros for the aim primitives.
- Add the Level-1 precompute (`hittable[cell]`, via the shared `_raycast`) and resolve each `SHOOT_k` macro *inside* the transition (instantaneous — no in-flight node, strictly simpler than heading's FIRE-macro). Expand each macro to concrete `AIM…+FIRE` only when materializing the witness.
- `max_expansions` unchanged (aim adds no state); keep it as a lever only.

## Generator (`certgym/engine/grid/generators.py`)

- `_carve_ranged_lane(...)` helper (near `_carve_teleporter_pocket`): seal switch `T` so its only open side faces a **lava lane** to a reachable firing cell `F` with clear wall-LOS down the lane. Place `T` at an **oblique slope** from `F` (e.g. `(3,1)`) so `aim0` and cardinal nudges miss.
- Guarantees, all via the shared `_raycast`:
  - **hittable-by-construction:** ∃ reachable-alive `F` + aim with `_raycast(F, aim, walls) == T`.
  - **not walk-reachable:** `T ∉ reach(agent, blocked = walls ∪ hazards)`.
  - **not naive-aim-hittable:** a grid analog of heading's `_naive_wins` rejects any placement a brain-dead fire/nudge ladder already wins.
- Link `T`'s `ref` to a keyless `Door(ref)` that blocks the only path to the exit.
- **Caps when ranged present:** grid ≤ 12×12, small `K`, and **no moving enemies** (patrol or chase).

## Certify-gate integration (`certgym/checks/`)

- `degeneracy_pre`, `degeneracy_naive`, `degeneracy_post`/`is_trivial`, `witness_replay` — all substrate-agnostic; no gate code changes. `degeneracy_naive` gains teeth from the new grid `naive_policies()`.
- `coherence.py`: add `SHOOT_TARGET`/`RANGED` to `_present` (present ⟺ `level.remote_switches`), classify as objective in `_mech_class`, map `Event.SHOOT` in `_EVENT_OF`. The coherence **ablation** (disable shooting → the level becomes unsolvable) is the machine-checked proof that aim is load-bearing — a submission highlight.

## Determinism & invariants preserved

- No wall-clock, no global RNG; `random.Random(spec.seed)`. The `_raycast` is a pure function of `(cell, aim, walls, switches)`.
- Additive: `remote_switches` defaults to `()`; `_has_ranged` gates the aim fields in `snapshot`/`restore`/`action_space`; the `RangedSpec` is dropped from `to_dict` when `None`. ⇒ every existing grid Level, `spec_hash`, snapshot tuple, action set, and witness is byte-identical.
- Positive **and** negative: the grid oracle stays a *complete* BFS (SOLVABLE/UNSOLVABLE + shortest witness), now with a proven-analytic aim channel.

## Rendering

- Draw a **real aim indicator** from the stored `(dx,dy)` (a barrel/arrow from the agent), a dotted predicted ray to the first wall, the remote switch, its linked door (color-matched by `ref`), and the lava lane. Reuse the grid's semantic-icon renderer; borrow heading's "draw the actual aim vector, not `sign(vx)`" idea so the mouse-delta channel is *visible* in the GIF.

## Testing plan (TDD — write tests first)

In `tests/test_core.py` (grid) — mirror the existing grid invariant tests:
1. **Determinism incl. aim round-trip:** same spec+seed → identical level + trajectory; `snapshot()`/`restore()` round-trips `aim` + `triggered`.
2. **Additive byte-identity:** a non-ranged grid level's snapshot tuple, `action_space()`, `spec_hash`, and a pre-existing witness replay **identically** on the new engine.
3. **Shared-primitive byte-identity:** the generator's `_raycast` hittability prediction equals the engine's FIRE outcome for the same `(cell, aim)`.
4. **Oracle soundness + fresh-engine witness replay:** the expanded `AIM…+FIRE` witness wins on a fresh engine; `SHOOT_k` opens the linked door.
5. **Complete-oracle honesty:** a switch placed so *no* reachable cell can hit it → oracle returns UNSOLVABLE (not UNKNOWN).
6. **Load-bearing / degeneracy:** a level where the target is walk-reachable or naive-aim-hittable is rejected by `degeneracy_naive`; the coherence ablation flags a cosmetic ranged mechanic.
7. **No-leak / schema guards:** `shoot_target` never appears in the heading schema; the grid schema exposes it; `hit_target` never leaks into grid.

Keep grids small so the complete BFS stays instant.

## Risks & mitigations

1. **State blowup** — *eliminated by design* (aim is not in the search). Residual: `SHOOT_k` slightly widens branching on ranged cells; bounded by small grids + `K`. Re-validate with `--sweep-budget`.
2. **"Walk-blocked but ray-transparent" is an emergent coupling** (relies on grid LOS ignoring hazards). Mitigate with the single shared `_raycast` used by generator + engine, reuse of the proven pocket-carve, and ranged-aware `validate_level`. A dedicated `grate` tile is the later, more-explicit alternative.
3. **Witness horizon** — the emitted witness re-zeros aim before each shot, giving an exact, bounded shot cost; set horizon generously so shot-nudge cost never gates solvability.

## Open questions (for the user)

- Aim-envelope size `K` (recommend 4–6) — larger = richer deltaX/deltaY range but more nudges per shot.
- Whether to also ship the explicit `shoot_target` staged-quest leaf in v1, or keep v1 purely instrumental (switch→door→reach_goal).

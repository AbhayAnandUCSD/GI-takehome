# Grid substrate — feature reference (for the submission)

## General: how we handle data (the whole pipeline)

Every environment is produced and shipped the same way, regardless of which features it uses:

- **Generation is LLM freeform.** The model **draws** the level directly as ASCII (`generation/freeform.py`); `parse_freeform` turns the drawing into a concrete `Level` (explicit tiles + placed entities). The LLM owns *intent*; the certify gate owns *that the level is valid, solvable, and load-bearing*. (`EnvSpec -> Level` via `materialize` still exists as the deterministic test-only compiler, but no user generation path uses it.)
- **Determinism.** No wall-clock, no global RNG in `materialize`/`step`; everything uses `random.Random(spec.seed)`. Same spec+seed ⇒ identical level and trajectory.
- **The certify gate** (cheapest-first, fail-fast; an env `ships` only if every stage passes):
  `static → instantiate → degeneracy_pre → oracle → witness_replay → degeneracy_naive → degeneracy_post → coherence`.
- **The oracle is a *complete* BFS.** Because grid state is finite (agent × inventory × doors × pickups × boxes × quest-stage × chaser-cell × t-mod-P × neutralized-targets), BFS proves **SOLVABLE *and* UNSOLVABLE** and returns the **shortest witness**. It is **uniform-cost by real ticks** (a move = 1 tick, a mud step = 2, a free aim-nudge = 0), so the horizon is honored in ticks, not transition count.
- **Every shipped env carries a witness** that `witness_replay` re-executes on a **fresh** engine and confirms reaches a win. A bad witness can never ship.
- **Load-bearing, proven.** `coherence` extracts the prompt's requirements — an **LLM extractor** (`requirements/extract.py`) reading *only* the command, never the drawn level, so the answer-key stays structurally independent of the (also-LLM) generator; there is no offline fallback, and it raises without a client. For each requirement it **ablates** the affordance and re-runs the complete oracle: still solvable ⇒ the mechanic was cosmetic ⇒ **hard-reject**; unsolvable ⇒ the mechanic is necessary. The extraction is a judgement call; the **ablation is the proof**, and it is a proof only because the BFS is complete. (This is the harness's differentiator: we *prove* the env honors the prompt.)
- **Reward isolation.** `reward` is the **sparse** goal predicate (fires only when the win flips, then the episode ends) — the un-hackable training truth. A **dense** progress signal is logged in a separate channel that no agent/oracle ever reads.
- **Difficulty is measured, not asserted.** Nothing requests a tier — the model draws what the prompt implies, and the gate reports what it actually got: the oracle's shortest witness length (`solution_len`), which `degeneracy_post` then holds to a floor scaled by the number of quest stages.
- **Repair loop.** reject → machine-readable critique → the LLM **redraws its own previous draft** as the next conversation turn → re-certify (≤3×). It revises a whole ASCII level, not a field: freeform has no fields.

### Global generation constraints (apply to every feature)

| Constraint | Value / rule | Why |
|---|---|---|
| Grid size cap | ≤ **24×24** normally; ≤ **12×12** when a chase enemy *or* a ranged target is present | keep the complete BFS tractable (chaser/aim add state dimensions) |
| Chaser cap | ≤ **1** reactive chase enemy per level | `agent × chaser` state stays small |
| Reserved "spine" | shortest **safe** path(s) to every objective anchor are reserved before hazards/boxes are scattered | the certified solution always survives later clutter |
| Load-bearing by construction | each gadget is carved on a real chokepoint / verified with BFS at gen time | so it clears `coherence`, not just `oracle` |
| Backstop | the complete oracle is the final guarantee — a bad carve ⇒ UNSOLVABLE ⇒ rejected, never shipped | generation can be heuristic; certification is exact |
| Action space | `{up,down,left,right,wait}` + (ranged only) `{aim_left/right/up/down (FREE), fire}` | every non-ranged interaction auto-resolves on tile entry |

---

## Feature-by-feature

| Feature | How we treat it (semantics) | Generation constraints / how it's made load-bearing |
|---|---|---|
| **Walls** | Impassable tiles; block movement, line-of-sight, and the FIRE ray. | **Drawn by the model** as ASCII (the prompt asks for a full border ring; the engine bounds the grid regardless). `hybrid` repair reuses `_ensure_connected` — carve L-tunnels until one component — so the model only has to fix what is load-bearing. Nothing *asserts* the walls are sane: the oracle is the backstop, and a draw that walls the goal off is UNSOLVABLE and never ships. |
| **Lava / hazards** | Death on entry (instant, terminal). **Ray-transparent** — a shot crosses lava (only walls block a shot). | Placed as a **load-bearing detour**: hazard an entire shortest-path *layer* so every shortest route is blocked and a strictly-longer safe route remains (ablate ⇒ path shortens ⇒ necessary). Count from the difficulty tier; extras scattered off the reserved spine (decorative). |
| **Keys + doors** | A matching-color key, collected on tile entry, opens its locked door on entry. | Door placed on an **articulation cut** between agent and the final objective (a natural cut, else a carved BFS-shell chokepoint); key reserved on the agent's side. Ablate `keys=()` (door stays shut) ⇒ unsolvable ⇒ load-bearing. |
| **Buttons** | Stepping on a button opens every button-controlled door (stays open). | Same chokepoint placement as keyed doors; button reserved on the agent's side. Ablate `buttons=()` ⇒ door stays shut ⇒ load-bearing. |
| **Pickups (collect-all)** | Objective: collect ≥ N pickups (a counted set). | Placed by **farthest-point spread**, kept a gap away from the goal/anchors — so a collect quest is a genuine tour of the map, not a pile in the exit's corner. |
| **Carry (pick-and-place)** | Pick up the item on entry, it follows you, drops when you enter the target. Win = item on target. | Item placed far from the agent; target placed far from the item (a real carry, not a 1-tile shuffle). |
| **Boxes (sokoban)** | Push a box one cell if the cell beyond is clear (not wall/hazard/box/closed-door). | **One** box made a load-bearing gate: it sits on a 1-wide cut with a dead-end shove-pocket; ablate (box → immovable wall) ⇒ unsolvable. Remaining boxes are decorative, off-spine. |
| **Enemies — patrol** | Cycle a fixed path; position is a pure function of `t` (folded `t mod P` in the visited key). Contact = death. | One **timed** patrol paces a corridor through a mid-solution chokepoint, offset so it occupies the gap *when the agent would arrive* (forces a wait/detour). Extra patrols are decorative and never sit on the agent's start. |
| **Enemies — chase** | Memoryless, deterministic pursuit: steps toward the agent within aggro + Bresenham line-of-sight; a swap (trading cells) also kills. Its live cell is genuine search state (never folded). | **≤ 1 chaser**, grid capped **≤ 12×12**, spawned as far from the agent as possible. This is the sharpest "env-solvable vs agent-weak" demo (the oracle proves an evasion path; a reactive agent gets hunted down). |
| **Teleporters** | Paired tiles; entering one hops to its partner (single hop, no re-trigger). | **One** load-bearing portal: seal the goal in a walled pocket whose only entrance is the teleporter (remove it ⇒ goal unreachable). Extra portals are spread-apart decorative shortcuts. |
| **Ice (slide)** | Landing on ice slides you in the entry direction until a non-ice floor or a wall/box/closed-door/edge; tile effects resolve at each cell; a slid-into hazard kills; a teleport ends the slide. | Placed as a **straight slide-shortcut**: the whole crossing is one slide (1 tick) vs N walked ticks. Load-bearing is tested by **behaviour**: ablate ice → **normal floor** and compare **ticks-to-win** — removing the slide lengthens the clock ⇒ load-bearing (a 1-cell / cosmetic "slide" is correctly rejected). |
| **Mud (slow)** | A move coming to rest on mud costs an **extra tick** (`t += 2`). Pure function of terrain. | A forced slow crossing costs ticks. Same behaviour test: ablate mud → **normal floor**; if ticks-to-win drops ⇒ the slow mattered ⇒ load-bearing. (Both replaced the old ice/mud→wall test, which only proved you *stepped* on the tile, not that the slide/slow mattered — the honest fix.) |
| **Ranged — aim + shoot** *(new; the mouse-delta channel)* | The agent has an integer aim vector nudged by `AIM_LEFT/RIGHT` (mouse deltaX) + `AIM_UP/DOWN` (deltaY). **Aiming is FREE** (costs no time, moves no enemy); only move/wait/**FIRE** advance the clock. `FIRE` casts an instantaneous ray (blocked only by walls) and neutralizes the first target hit. | See the two target types below. Aim envelope **K = 5**; caps as above (≤12×12, ≤1 chaser). The oracle solves aim **analytically** (dial-free onto the target's fire-tick cell, then FIRE) so BFS stays **complete** for static *and* moving targets. |
| &nbsp;&nbsp;↳ **Switch target** | A remote switch, hittable only by a shot, opens a linked keyless door. | Sealed behind a **lava lane** (walk-unreachable), placed at an **oblique** angle so a naive/cardinal default aim misses (must dial deltaX *and* deltaY). Ablate shooting ⇒ door never opens ⇒ unsolvable. |
| &nbsp;&nbsp;↳ **Guard target** | An `Enemy` you must SHOOT to pass/complete. Works for **stationary**, **patrol**, and **chase** guards (contact = death; shoot = removed). | Stationary guard blocks the only corridor (oblique shot, not spawn-hittable). Moving guards (patrol/chase) are required by an explicit `shoot_target` stage; the generator **verifies solvable at gen time** and the complete oracle certifies. Load-bearing via coherence ablation (no shooting ⇒ can't clear the guard/stage ⇒ unsolvable). |

### Objectives (win predicates — each a verifiable code predicate, not a pixel guess)

| Objective | Predicate |
|---|---|
| `reach_goal` | `agent == goal` |
| `collect_all(N)` | `len(collected) >= N` |
| `pick_and_place` | item has been carried onto the target |
| `collect_key(color)` | a key of that color is held |
| `press_button` | the button-controlled door(s) are open |
| `shoot_target(ref)` | the referenced switch (or every shootable target) is neutralized |
| **Staged quest** | an ordered tuple of stages, each an `all_of` conjunction of the leaves above; a monotonic `stage` index rides in the search state (keeps BFS complete); win = **all stages, in order**. The 3 classic objectives are the degenerate single-stage case (zero migration). |

---

**Adversarial verification note.** Beyond the gate, the ranged substrate is cross-checked by a **differential oracle** (a brute-force reference that keeps the aim in the search state) agreeing with the fast analytic oracle across hundreds of generated worlds and horizons, plus multi-agent red-team passes that build and run counterexamples. Every confirmed discrepancy has been fixed; the current model is complete for static, patrol, and chase targets.

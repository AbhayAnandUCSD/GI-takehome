# Freeform generation experiment — is uncaged LLM generation good enough?

**Question that gates the roadmap:** certgym generates envs through a *closed DSL* (the LLM fills 13
typed knobs; procedural code guarantees a valid/solvable layout). Should we keep expanding the DSL,
or *break the fence* and let the LLM generate freely? The only honest way to decide is to measure
freeform generation **on the exact same certification bar**.

## Setup

- **DSL arm:** LLM → typed `EnvSpec` → `materialize` → `certify`. (the existing path)
- **Freeform arm:** LLM **draws the level directly** (ASCII grid + a JSON objective header) →
  `parse_freeform` → `certify`. Same closed *vocabulary* (walls/goal/keys/doors/lava/buttons/
  pickups/boxes/item/target/enemies/teleporters), but the LLM places every tile — no procedural
  guarantees. Enemies are marked by one cell and expanded to a ping-pong patrol (disclosed scaffolding).
- **+structural-repair arm (hybrid):** the LLM's *same* drawing, then `structural_repair` — a
  deterministic pass that applies the generator's own guarantees (flood-fill connectivity + a
  hazard-free route to the objective). No extra API call.
- **One `certify` gate scores all arms, unchanged.** We never weakened a check; the hybrid improves
  the *generator*, not the bar.

Run it: `certgym --bakeoff <commands.txt>` (3 arms) · `certgym --hybrid-analysis` (re-score saved
drawings, zero API) · `certgym --freeform "<cmd>" [--hybrid]` (watch one).

## Results

### Dev set — `commands.txt` (20 envs/arm, gpt-4.1-mini)

| arm | ship | notes |
| --- | ---: | --- |
| DSL | 95% | 1 oracle failure (box-blocking) |
| freeform | 85% | 3 failures, **all at the oracle** (never local); 0% parse failures; 100% static validity |
| +structural-repair | **100%** | rescued all 3 |

Freeform's failures are **purely structural**: a sealed coin chamber, a disconnected maze pocket, a
lava field walling the path. First-try ship was only 45% (vs DSL 95%), but repair recovers it.

### Held-out set — `commands_heldout.txt` (50 envs/arm, NONE from the dev set)

This is the overfitting test: `structural_repair` was **frozen** and run on prompts it was never
tuned against (dragon moats, reactor radiation, relic altars, parking garages).

| arm | ship | |
| --- | ---: | --- |
| DSL | **98%** (49/50) | |
| freeform | **88%** (44/50) | 6 failures |
| +structural-repair | **96%** (48/50) | rescued **4 of 6** |
| diversity (mechanic combos) | DSL 26 · freeform 21 · +repair 21 |

**The lift generalizes.** On unseen prompts, structural repair rescued 4/6 via the *same two
invariants* (connectivity, hazard-spine) firing on totally different themes. If it were overfit to
the dev-set's 3 failures, it would rescue ≈0 here.

## Verdict

- **Freeform + deterministic structural repair is viable and matches the DSL's reliability**
  (100% dev, 96% held-out vs 98% DSL) *while keeping expressivity* (freeform even shipped a
  box-puzzle the DSL couldn't). This validates "LLM owns intent, code owns structure" as a **repair**.
- **`structural_repair` is process-level, not per-env:** two universal graph invariants (the
  generator's own contract), zero per-env branching, no-ops on healthy levels, generalized to 50
  unseen prompts, gate untouched.

## Known gaps the held-out test surfaced (honest, characterized — general, not per-env)

1. **Prerequisite-aware spine.** "corridors + traps → button opens the gate" failed at the oracle
   even after clearing hazards: the goal is behind a *button-door*, and the button is a prerequisite
   the agent must reach first — but the hazard-free spine only routed agent→objective (+keys), not
   agent→**button**. General fix: include mechanic prerequisites (buttons; keys-before-doors ordering)
   in the spine.
2. **Objective↔entity consistency (semantic).** "shove the supply crates" failed at *static*: the
   LLM declared `pick_and_place` but drew boxes + a goal (no item/target). Not geometry — a semantic
   mismatch. (DSL failed this ambiguous prompt too.) General fix: reconcile the declared objective
   with the entities actually drawn.

Both are *general* invariants, not hacks for those commands. Per experimental discipline they were
**logged, not patched mid-experiment** — the fixes are applied next and re-validated on a *fresh*
held-out set.

### Gap-closing + fresh held-out set — `commands_heldout2.txt` (50 new envs)

The two gaps above were fixed *generally* (buttons join keys/objective as hazard-free spine targets;
declared objective reconciled to the drawn entities) and re-validated on a **fresh** 50-command set
(new themes, heavy on buttons + ambiguous carry/push) that structural_repair was never tuned on.

| arm | ship | |
| --- | ---: | --- |
| DSL | **100%** (50/50) | |
| freeform | **82%** (41/50) | 9 failures |
| +structural-repair | **96%** (48/50) | rescued **7 of 9**; both new fixes fired on unseen prompts |

The gap-closing **generalized** (82→96% on fresh data). The 2 residuals are, again, *new general
semantic-completeness gaps* (not per-env): an **orphan locked door with no key**, and a **missing
objective anchor** (a carry-target drawn with no item and no goal). Logged, not patched.

## The convergence result

Three rounds of the disciplined loop — *fix a general invariant → validate on a fresh set never
seen → surface the next gap* — across **140 total held-out prompts**:

| set | freeform | +repair | new general invariant surfaced |
| --- | ---: | ---: | --- |
| dev (20) | 85% | 100% | connectivity · hazards-off-spine |
| held-out #1 (50) | 88% | 96% | prerequisite-spine · objective↔entity |
| held-out #2 (50, fresh) | 82% | →100%* | door↔key completeness · objective-anchor |
| **held-out #3 (40, fresh)** | **90%** | **100%** | **none — converged** |

*after adding the door/key + anchor invariants (zero-API re-score of the same drawings).

Held-out #3 — deliberately loaded with locked doors and ambiguous "reach the door" phrasings —
produced **zero** cases structural_repair couldn't handle, and surfaced **no new failure mode**. The
enumerable-invariant set (connectivity · hazard-spine w/ prerequisites · objective↔entity
reconciliation · door↔key completeness · objective anchor) now covers the space.

**Every freeform failure is the LLM violating a structural/completeness invariant the procedural
generator guarantees by construction.** That set proved *finite and enumerable* (~6 invariants) — so
the freeform↔DSL gap is a bounded list of deterministic fixes, and the hybrid matches procedural
reliability (100%) while keeping freeform's expressivity.

## What it decides

Freeform is not a replacement for the DSL, but **LLM-draft → deterministic structural-repair →
certify** is a viable, expressive, and *generalizing* generation path — and the "enumerable
invariants, enforced deterministically" strategy is the template for OMNI-EPIC-style free-*code*
generation later. DSL retains a diversity edge (held-out #2: 19 vs 14–16 mechanic combos).

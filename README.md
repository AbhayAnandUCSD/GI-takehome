# certgym — a harness that *certifies* infinite 2D environments

**Text command → a playable 2D environment that is provably reliable-to-train-on, plus an agent that plays it — and a number for every claim.**

> The hard part of "infinite environment generation" isn't generation. Any LLM emits a Pygame scene. Most are broken, unsolvable, or degenerate — and a broken env is *worse than useless* to an RL pipeline: a dead env gives no reward ever, a hacked env gives reward without the task. You can't hand-inspect a million envs. So the product isn't "generate envs" — it's **generate → verify → play → measure**, and ship only what a machine can *prove* is trainable.

Every environment `certgym` emits is a triple — **(env, goal predicate, reward function)** — and it only ships if it clears a seven-stage gate whose centrepiece is an **oracle that proves solvability independently of the agent**.

```
text command
  → LLM  → structured DSL spec        (OpenAI structured outputs: schema-valid by construction)
  → procedural materialize            (code guarantees connectivity / no overlaps / reachable keys)
  → CERTIFY  ── static → instantiate → degeneracy-pre → ORACLE (proof) → witness-replay → naive-rejection → non-triviality
       │ reject → machine feedback → LLM repair → re-certify  (≤3×)
  → agent plays (observation → action)
  → log (frame, state, event, reward, action) tuples
  → metrics: validity · solvability · repair-lift · agent-success · diversity
```

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .

# no API key needed — deterministic offline generator runs the whole pipeline:
python -m certgym.cli --demo

# interactive: type a prompt, watch the env get built + certified + played (GIF per prompt)
python -m certgym.cli --repl --offline
```

With an OpenAI key (put `OPENAI_API_KEY=...` in `.env`), the LLM designs the envs:

```bash
python -m certgym.cli --command "a maze where I grab a key, unlock the door, and dodge lava to the exit"
python -m certgym.cli --batch commands.txt --seeds 5      # the 100-env metrics run
python -m certgym.cli --platformer                        # physics-platformer showcase
python -m certgym.cli --heading                           # aim-launch showcase (GI's mouse-delta channel)
python -m certgym.cli --sweep-budget                      # oracle budget vs solvable-rate curve
```

Every run prints the ASCII layout + the 7-stage certify funnel and writes a **side-by-side GIF** to `outputs/` — left = the oracle's *proof* solution, right = the agent playing.

---

## Also here: freeform generation, the hybrid, and a vision agent

Three experiments extend the harness beyond the DSL (full writeups in `docs/`):

```bash
python -m certgym.cli --freeform "a maze with a key and a locked door"   # LLM DRAWS the level directly
python -m certgym.cli --bakeoff commands.txt                              # DSL vs freeform vs +structural-repair
python -m certgym.cli --command "a small maze" --vision-agent             # a policy that plays from PIXELS
python -m certgym.cli --vision-eval                                       # measure the code-truth<->pixel gap
```

- **Freeform generation** (`docs/freeform_experiment.md`) — the LLM authors the concrete level as
  ASCII, scored by the *same* certify gate. It ships 82–90%; every failure is *structural*.
- **The hybrid** — `structural_repair` applies the generator's own invariants (connectivity,
  hazard-free spine, door↔key, objective anchor) as a deterministic repair on the LLM's drawing.
  Validated across **140 held-out prompts** and **converged to 100%** — the freeform↔DSL gap is a
  bounded, enumerable set of ~6 invariants. The template for OMNI-EPIC-style free-*code* generation.
- **Vision agent** (`docs/vision_experiment.md`) — `VisionPolicy` plays certified levels from
  rendered frames (pixels in, action out — GI's modality), and `--vision-eval` reports the
  **oracle(100%) → vision** gap: the code-truth↔pixel training signal, scored with code-certainty.
  The renderer draws **semantic icons** (lava looks like lava) so a policy can use pretrained priors.

---

## What ships (results on 100 LLM-generated envs)

Command: `python -m certgym.cli --batch commands.txt --seeds 5` (20 prompts × 5 seeds, `gpt-4.1-mini`).

| stage | passed | | metric | value |
| --- | ---: | --- | --- | ---: |
| static invariants | 100/100 | | **validity (shipped)** | **100%** |
| instantiate | 100/100 | | **solvable (oracle proof)** | **100%** |
| non-degenerate (start) | 100/100 | | **repair lift** | **+5%** (95%→100% first-try→final) |
| **oracle (solvable + witness)** | 100/100 | | **agent success** (greedy planner) | **83%** |
| witness-replay verified | 100/100 | | distinct mechanic combos | **20** |
| naive-rejection (baseline loses) | 100/100 | | mechanic evenness (norm. entropy) | **0.79** |
| non-trivial (≥3 steps) | 100/100 | | | |

Two things worth pausing on:

- **Repair lift is real.** 5 of 100 specs failed the gate on the first try (unsolvable / semantically inconsistent) and were *repaired* from the specific failure and shipped. Generation is reliable; the loop makes it *certifiable*.
- **Agent success (83%) < solvable (100%) — on purpose.** The oracle proves all 100 are beatable; the agent (an independent policy) only solves 83. That 17-point gap is exactly the "**env broken vs agent bad**" disambiguation — and it's the training signal you'd optimise against. It is only meaningful *because* the oracle is independent of the agent.

<p align="center"><img src="assets/grid_fetch.gif" width="46%"/> &nbsp; <img src="assets/grid_hazard.gif" width="46%"/></p>
<p align="center"><em>Left of each pair = oracle's proof witness · right = agent playing. Fetch-a-key (left) and cross-the-lava (right).</em></p>

**One DSL, composed into distinct environment families** (all from text commands, all certified):

<p align="center">
<img src="assets/grid_collect.gif" width="31%"/>
<img src="assets/grid_pickplace.gif" width="31%"/>
<img src="assets/grid_boxes.gif" width="31%"/>
</p>
<p align="center"><em>collect-all pickups · carry-and-place an item · sokoban box-pushing — plus doors/keys, buttons, patrolling enemies, and teleporters.</em></p>

---

## Why a DSL (and not freeform code)

The generator emits a **structured spec** in a fixed vocabulary — not per-env Python. This is the whole reliability trick:

| | freeform code gen | **DSL / schema (this)** |
| --- | --- | --- |
| generation space | unbounded → infinitely many ways to be subtly broken | **closed & typed → every field checkable** |
| solvability | no clean state to search | **oracle enumerates the state space → provable** |
| diversity | diff source text (meaningless) | **spec-space distance + primitive coverage → a number** |
| repair | reroll arbitrary code | **edit fields; re-certify** |

Freeform maximises what's *expressible*; a DSL maximises what's *certifiable* — and an RL data pipeline is buying certifiable. Diversity then comes from **composition inside the fence** (objectives × templates × mechanics × params), not from unbounded code. The LLM owns *intent*; deterministic code owns *that the layout is valid*.

An `EnvSpec` (LLM intent) → `materialize()` → a concrete `Level` (tiles + entities the engine runs). On the grid and platformer substrates the agent's action space is just `{up,down,left,right,wait}` because **every interaction auto-resolves on entering a tile** (collect a key, open a matching door, push a box, carry/place an item, die on lava) — which keeps both the oracle's branching factor and the agent's controller tiny. The shared `Action` enum was later *extended* (not replaced) for the heading substrate — aim-launch adds `AIM_LEFT/RIGHT/UP/DOWN` + `FIRE`, and the twin-stick arena adds `TURN_LEFT/RIGHT` + `THRUST` — and each substrate's `action_space()` returns only its own subset, so grid/platformer are unaffected.

### Depth: staged quests + reactive chasers

Two additions push past "toy maze" while keeping the gate's completeness — the goal is *harder targets the oracle still proves*, not more surface area.

**Staged quests.** The objective is no longer one enum — it's an ordered list of **stages**, each a conjunction (`all_of`) of typed sub-goals (`reach_goal`, `collect_all`, `pick_and_place`, `collect_key`, `press_button`). *"Collect the keys **then** reach the exit"* is a two-stage quest the agent wins only after finishing both, **in order**. This is the challenge's "code-level objective" made literal — a verifiable *program*, not a single predicate. The engine carries one monotonic `stage` index in its snapshot, so the complete BFS stays complete (it just distinguishes "same cell, different quest progress"), and the non-triviality floor scales with the chain. The 3 classic objectives are the degenerate single-stage case — zero migration.

**Reactive chasers.** Enemies can *hunt the agent* — memoryless, deterministic, line-of-sight pursuit — instead of walking a fixed cycle. This is the load-bearing case for the whole thesis: a **complete BFS proving solvability against a pursuer**. It required moving the chaser's live position *into* the search state (a chasing enemy isn't a function of `t`, so it can't be folded into `t mod P`), bounded by capping at one chaser on ≤12×12 grids so the `agent × chaser` state stays tractable.

The chaser is also the sharpest demo of the **"env-solvable vs agent-weak"** signal:

```
$ certgym --command "escape the room while a monster hunts you"
  [PASS] oracle           oracle proof: 59 steps      # a 59-step evasion path EXISTS
  SHIPPED. mechanics: walls, enemies.
  agent (greedy planner): dead in 21 steps            # the reactive policy gets hunted down
```

The oracle *proves* the env beatable; the weak stand-in policy gets caught. That 100%-vs-caught gap — now against a **reactive** adversary — is exactly the training signal, and it is only meaningful because the oracle is independent of the agent.

**Spread, not clustered.** Collectibles are placed by *farthest-point spread* and kept clear of the goal, so a collect quest is a genuine tour of the map instead of a pile in the exit's corner (which farthest-first placement used to produce). Measurably: the same "collect the coins then reach the exit" went from a 21-step to a **49-step** certified solution once the coins were spread.

**Difficulty is a curriculum lever — and it's *measured*.** A requested tier (`easy`/`medium`/`hard`/`brutal`) scales grid size + hazard clutter; the certify gate then reports the **achieved** difficulty (oracle nodes expanded, witness length), so every env carries a `(requested, achieved)` pair — the label a post-training curriculum wants. Same task, four tiers:

| requested | grid | hazards | witness (achieved) |
| --- | ---: | ---: | ---: |
| easy | 11×9 | 0 | 40 |
| medium | 14×14 | 0 | 87 |
| hard | 16×14 | 3 | 124 |
| brutal | 23×19 | 6 | **175** |

---

## The gate is oracle-agnostic — one interface, three substrates

The certify pipeline never mentions a substrate. Swap the solver; everything else is unchanged.

**Grid (nav + pick-and-place) — the spine.** State is discrete (`agent × inventory × doors × pickups × boxes × quest-stage × chaser-cell × t`), so the oracle is a **complete BFS**: it proves SOLVABLE *and* UNSOLVABLE, and returns the shortest witness. Mechanics: walls, lava, keys+doors, buttons, pickups (collect-all), carry (pick-and-place), sokoban boxes, patrolling **or chasing** enemies, teleporters — composed into **staged quests** (ordered multi-step objectives).

**Platformer (continuous physics, pymunk) — the layer.** State is continuous, so the oracle **forward-simulates**: A\* over macro-actions (`hold-left-k`, `jump`, …) where the *transition is literally stepping the physics engine*. It is **witness-based and positive-only** — finding a plan proves SOLVABLE (with a replayable trajectory); *not* finding one is a reject, **never** a claim of "unsolvable". So the reported platformer solvable-rate is an **honest lower bound** — we never ship a false positive.

**Heading (aim/steer/throw physics) — GI's mouse-delta channel.** GI's vision policy outputs `move fwd/back/left/right` **+ `mouse deltaX/deltaY`** — locomotion *plus a look/aim channel*. Grid and platformer only drive locomotion; nothing exercised the aim channel. The `heading` substrate (`certgym --heading`) closes that with **three families**, all certified by the same gate and all **fully analytic** (no pymunk — so reused-vs-fresh replay is trivially bit-identical):

- **Family 1 — aim-launch** (side-view): a stationary launcher whose agent nudges a 2D **integer aim vector** (`AIM_LEFT/RIGHT/UP/DOWN` = mouse deltaX/deltaY) and `FIRE`s a ballistic projectile at a code-defined target (archery / cannon / Angry-Birds); an optional **moving target** adds a timing dimension (the oracle gains a `WAIT` timing macro).
- **Family 2 — lofted throw** (top-down + **fake-z**): the same projectile primitive branches to a lofted arc that wins on landing in a target zone (`land_in_zone` — beanbag / cornhole).
- **Family 3 — twin-stick arena** (top-down): a **mobile** agent steers (`TURN_LEFT/RIGHT`) and `THRUST`s to navigate around cover, then `FIRE`s a straight bullet to destroy the target — with an optional reactive **chaser** (capped ≤1) hunting it.

Same certify gate, same positive-only witness oracle — but a genuinely different *interaction model* (aim and steer, not tile-walk), which is the sharper proof the gate is substrate-agnostic. The projectile is **fully analytic** and integrated by a single primitive shared by the engine *and* the generator's hittable-by-construction check, so generator prediction and witness replay are byte-identical. The side-by-side GIF is the oracle's clean parabolic arc onto the bullseye vs a reactive agent that aims straight-line-with-loft (no wind/obstacle model) and so misses the arcs the oracle proves hittable — the same oracle→agent training signal, now on the aim channel.

<p align="center"><img src="assets/platformer.gif" width="70%"/></p>
<p align="center"><em>The oracle's own witness trajectory — proof this physics level is beatable — running the pymunk dynamics the agent would face.</em></p>

> Determinism detail that matters: pymunk's solver state isn't captured by position+velocity, so the search expands a node by **re-simulating its action prefix from reset** (never by restoring a snapshot). That makes the search transition byte-identical to replay, so every witness is guaranteed reproducible — and the `witness_replay` gate stage double-checks it on a fresh engine before shipping.

### The budget knee (we measured it, didn't guess it)

`--sweep-budget` holds a fixed set of hard levels — now including a **staged quest** and a **reactive chaser**, which add whole state dimensions — and varies only the oracle's expansion budget:

| max_expansions | 200 | 800 | 3 000 | 12 000 | 50 000 | 200 000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| solvable-rate | 8% | 50% | 67% | 79% | **83%** | 83% |
| mean expanded | 191 | 511 | 1 177 | 2 678 | 6 814 | 19 314 |

<p align="center"><img src="assets/sweep.png" width="60%"/></p>

The knee (~12k–50k) is where extra compute stops buying coverage — the principled place to set the "how hard should the oracle try before rejecting?" constant. The remaining ~17% are correctly *rejected* within budget, not shipped broken.

---

## How this plugs into GI's three downstream uses

1. **Post-training environments.** An unbounded, *pre-certified* supply — each env comes with a machine-checkable goal predicate and a bounded horizon, and is guaranteed solvable-but-non-trivial. Diversity is measured (coverage + spec-distance), not assumed.
2. **Code-level objectives.** The objective *is* code: `goal_reached(state)` is `agent_pos == goal` / `collected == all` / `item_placed` — a verifiable predicate, not a VLM guess on pixels. That predicate is what the oracle certifies and the reward fires on.
3. **Reward-model bridge.** Every play logs `(frame, state, event, reward_sparse, reward_dense, action)` tuples — `outputs/rm_bridge/` contains the rendered PNG frames beside the code-truth reward for each. That is exactly the labelled **code-truth → pixel** data to train a reward model that you then apply to pixel observations. The canonical reward is the **sparse goal predicate** (un-hackable — it *is* the objective); a dense progress signal is logged as a **separate channel that never enters any optimisation target**, so the truth can't be corrupted.

---

## The agent (2D policy stand-in)

Two policies, both playing off the **structured observation** (frames are always logged, but v1 plays off state so the agent-success metric measures env difficulty, not pixel-misreading):

- **`GreedyPolicy`** — a deterministic reactive planner (the 83% reference number). Oracle-independent: it never sees the witness.
- **`LLMPolicy`** — the LLM as policy stand-in (`--llm-agent`). It reads the ASCII map and picks a move per step. It solves open/fetch levels and *times out* on tight mazes — which is the honest, interesting result: the env is provably solvable, the reactive agent isn't good enough. That gap is the point.

---

## Repo layout

```
certgym/
  dsl/          schema.py (the DSL) · json_schema.py (strict LLM schema) · validators.py · entities.py (shared EnemyKind)
  engine/       base.py (Engine ABC) · registry · compose (substrate dispatch)
                grid/{engine,generators,render}      platformer/{engine,generators,render,level}
                heading/{engine,arena,generators,level,render}   (aim/steer/throw substrate)
  oracle/       base · result · grid_bfs (complete) · platformer_search (witness) · heading_search (witness) · registry
  checks/       pipeline.py (the 7-stage certify gate) · degeneracy
  generation/   llm_client (provider-agnostic) · generator · mock (offline) · repair · feedback
  agent/        policy (Greedy + LLM) · loop
  recording/    recorder (RM-bridge tuples) · gif (side-by-side)
  metrics/      funnel · diversity (coverage + spec-distance) · table
  pipeline/     run_batch · platformer_demo · heading_demo · freeform_bakeoff · vision_eval · sweep
  cli.py
tests/          determinism, oracle-soundness, mechanic-invariant, reward-hacking checks
```

Provider-agnostic by design: OpenAI by default (strict structured outputs), Grok via one env-var swap (`OPENAI_BASE_URL` / `LLM_PROVIDER`) — GI is buying the *certify pipeline*, not a particular model.

---

## Honest limitations

- Platformer generation currently runs the deterministic offline generator (the LLM-generation path is proven on the grid substrate); platformer *reach-goal* certifies robustly, *collect-all* is harder and often (correctly) rejected when coins land on marginal ledges.
- `min pairwise spec-distance` can hit 0 when two prompt/seed pairs choose identical knobs — their *layouts* still differ by seed; the metric is spec-level.
- The LLM agent is a reactive per-step policy; it is not meant to be strong, only to expose the agent≠oracle gap.

---

## Run everything

```bash
python -m certgym.cli --demo            # fast offline batch (no key)
python -m certgym.cli --repl            # interactive prompt → env
python -m certgym.cli --command "..."   # one env, full funnel + GIF
python -m certgym.cli --batch commands.txt --seeds 5   # the 100-env metrics table
python -m certgym.cli --platformer      # physics showcase + witness GIFs
python -m certgym.cli --heading         # aim-launch showcase (mouse-delta channel) + side-by-side GIFs
python -m certgym.cli --sweep-budget    # budget knee
pytest -q                               # determinism / oracle-soundness / invariants
```

# certgym — a harness that *certifies* infinite 2D environments

**Text command → a playable 2D environment that is provably reliable-to-train-on, plus an agent that plays it — and a number for every claim.**

> The hard part of "infinite environment generation" isn't generation. Any LLM emits a Pygame scene. Most are broken, unsolvable, or degenerate — and a broken env is *worse than useless* to an RL pipeline: a dead env gives no reward ever, a hacked env gives reward without the task. You can't hand-inspect a million envs. So the product isn't "generate envs" — it's **generate → verify → play → measure**, and ship only what a machine can *prove* is trainable.

Every environment `certgym` emits is a triple — **(env, goal predicate, reward function)** — and it only ships if it clears a five-part gate whose centrepiece is an **oracle that proves solvability independently of the agent**.

```
text command
  → LLM  → structured DSL spec        (OpenAI structured outputs: schema-valid by construction)
  → procedural materialize            (code guarantees connectivity / no overlaps / reachable keys)
  → CERTIFY  ── static → instantiate → degeneracy → ORACLE (proof) → witness-replay → non-triviality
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
python -m certgym.cli --sweep-budget                      # oracle budget vs solvable-rate curve
```

Every run prints the ASCII layout + the 6-stage certify funnel and writes a **side-by-side GIF** to `outputs/` — left = the oracle's *proof* solution, right = the agent playing.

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

Command: `python -m certgym.cli --batch commands.txt --seeds 5` (19 prompts × 5 seeds, `gpt-4.1-mini`).

| stage | passed | | metric | value |
| --- | ---: | --- | --- | ---: |
| static invariants | 100/100 | | **validity (shipped)** | **100%** |
| instantiate | 100/100 | | **solvable (oracle proof)** | **100%** |
| non-degenerate (start) | 100/100 | | **repair lift** | **+5%** (95%→100% first-try→final) |
| **oracle (solvable + witness)** | 100/100 | | **agent success** (greedy planner) | **83%** |
| witness-replay verified | 100/100 | | distinct mechanic combos | **20** |
| non-trivial (≥3 steps) | 100/100 | | mechanic evenness (norm. entropy) | **0.79** |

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

An `EnvSpec` (LLM intent) → `materialize()` → a concrete `Level` (tiles + entities the engine runs). The agent's action space is just `{up,down,left,right,wait}` because **every interaction auto-resolves on entering a tile** (collect a key, open a matching door, push a box, carry/place an item, die on lava) — which keeps both the oracle's branching factor and the agent's controller tiny.

---

## The gate is oracle-agnostic — one interface, two substrates

The certify pipeline never mentions a substrate. Swap the solver; everything else is unchanged.

**Grid (nav + pick-and-place) — the spine.** State is discrete (`agent × inventory × doors × pickups × boxes × t`), so the oracle is a **complete BFS**: it proves SOLVABLE *and* UNSOLVABLE, and returns the shortest witness. Mechanics: walls, lava, keys+doors, buttons, pickups (collect-all), carry (pick-and-place), sokoban boxes, patrolling enemies, teleporters.

**Platformer (continuous physics, pymunk) — the layer.** State is continuous, so the oracle **forward-simulates**: A\* over macro-actions (`hold-left-k`, `jump`, …) where the *transition is literally stepping the physics engine*. It is **witness-based and positive-only** — finding a plan proves SOLVABLE (with a replayable trajectory); *not* finding one is a reject, **never** a claim of "unsolvable". So the reported platformer solvable-rate is an **honest lower bound** — we never ship a false positive.

<p align="center"><img src="assets/platformer.gif" width="70%"/></p>
<p align="center"><em>The oracle's own witness trajectory — proof this physics level is beatable — running the pymunk dynamics the agent would face.</em></p>

> Determinism detail that matters: pymunk's solver state isn't captured by position+velocity, so the search expands a node by **re-simulating its action prefix from reset** (never by restoring a snapshot). That makes the search transition byte-identical to replay, so every witness is guaranteed reproducible — and the `witness_replay` gate stage double-checks it on a fresh engine before shipping.

### The budget knee (we measured it, didn't guess it)

`--sweep-budget` holds a fixed set of hard levels and varies only the oracle's expansion budget:

| max_expansions | 200 | 800 | 3 000 | 12 000 | 50 000 | 200 000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| solvable-rate | 0% | 44% | 67% | 83% | **89%** | 89% |

<p align="center"><img src="assets/sweep.png" width="60%"/></p>

The knee (~12k–50k) is where extra compute stops buying coverage — the principled place to set the "how hard should the oracle try before rejecting?" constant.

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
  dsl/          schema.py (the DSL) · json_schema.py (strict LLM schema) · validators.py
  engine/       base.py (Engine ABC) · registry · compose (substrate dispatch)
                grid/{engine,generators,render}      platformer/{engine,generators,render,level}
  oracle/       base · grid_bfs (complete) · platformer_search (witness) · registry
  checks/       pipeline.py (the 5-part certify gate) · degeneracy
  generation/   llm_client (provider-agnostic) · generator · mock (offline) · repair · feedback
  agent/        policy (Greedy + LLM) · loop
  recording/    recorder (RM-bridge tuples) · gif (side-by-side)
  metrics/      funnel · diversity (coverage + spec-distance) · table
  pipeline/     run_batch · platformer_demo · sweep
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
python -m certgym.cli --sweep-budget    # budget knee
pytest -q                               # determinism / oracle-soundness / invariants
```

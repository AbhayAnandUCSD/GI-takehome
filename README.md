<h1 align="center">certgym</h1>
<p align="center"><b>Turn a text command into a <i>certified</i> 2D training environment.</b><br>
generate → <b>verify</b> → play → measure — and ship only what a machine can <i>prove</i> is trainable.</p>

<p align="center">
  <img alt="python" src="https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img alt="offline" src="https://img.shields.io/badge/runs%20offline-no%20API%20key%20needed-2ea44f">
  <img alt="tests" src="https://img.shields.io/badge/tests-142%20passing-2ea44f">
  <img alt="oracle" src="https://img.shields.io/badge/grid%20oracle-complete%20BFS-8a5cf6">
  <img alt="demo" src="https://img.shields.io/badge/live%20demo-Book%20of%20Worlds-c9a24a">
</p>

<p align="center"><img src="assets/grid_aim_shoot.gif" width="72%"/></p>
<p align="center"><em>One text command → a certified world. <b>Left = the oracle's proof solution · right = an agent playing.</b><br>
Here: <code>"shoot the switch across the lava, then reach the exit"</code> — the agent dials a 2-axis <b>mouse-aim</b> and fires.</em></p>

> **Built for the General Intuition challenge — *Infinite Environment Generation via an Agent Harness*.** A harness that turns text into playable 2D environments an agent can also progress through, to post-train a vision policy whose controller is `move fwd/back/left/right` **+ `mouse deltaX/deltaY`**. certgym drives **both** channels: tile locomotion **and** the look/aim channel (aim-and-shoot on the grid).

---

## Why this exists

The hard part of "infinite environment generation" **isn't generation** — any LLM emits a scene. The hard part is that most generated envs are **broken, unsolvable, or degenerate**, and a broken env is *worse than useless* to an RL pipeline: a dead env gives no reward ever; a hacked env gives reward without the task. You can't hand-inspect a million envs.

So the product isn't "generate envs." It's **generate → verify → play → measure**, where every environment is a triple — **(env, goal predicate, reward function)** — that ships only if it clears a gate whose centrepiece is **an oracle that proves solvability independently of the agent**, and which further **proves every requested mechanic is load-bearing** (not cosmetic).

```
text command
  → LLM  → structured DSL spec        (OpenAI structured outputs: schema-valid by construction)
  → procedural materialize            (code guarantees connectivity / no overlaps / reachable keys)
  → CERTIFY (8 stages, fail-fast):
      static → instantiate → degeneracy-pre → ORACLE (proof) → witness-replay
             → naive-rejection → non-triviality → COHERENCE (every requested mechanic is load-bearing)
      │ reject → machine feedback → LLM repair → re-certify  (≤3×)
  → agent plays (observation → action)
  → log (frame, state, event, reward, action) tuples
  → metrics: validity · solvability · repair-lift · agent-success · diversity
```

The LLM owns **intent**; deterministic code owns **that the layout is valid**; the oracle owns **that it's solvable**; the coherence audit owns **that it honors the prompt**.

---

## Quickstart (no API key required)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .

# the whole pipeline runs offline on a deterministic mock generator:
python -m certgym.cli --demo                # fast offline batch
python -m certgym.cli --repl --offline      # type a prompt → built + certified + played (GIF per prompt)
python -m certgym.cli --command "shoot the switch across the lava, then reach the exit" --offline
```

Every run prints the ASCII layout + the 8-stage certify funnel and writes a **side-by-side GIF** to `outputs/` (left = the oracle's *proof* solution, right = the agent playing).

With an OpenAI key (`OPENAI_API_KEY=...` in `.env`), the LLM designs the envs:

```bash
python -m certgym.cli --command "a maze where I grab a key, unlock the door, and dodge lava to the exit"
python -m certgym.cli --batch commands.txt --seeds 5      # the 100-env metrics run
```

---

## ▶ Play it in your browser — *The Book of Worlds*

The whole grid harness is **ported to the browser** (`web/certgym.js`), so a full **generate → certify → play** loop runs client-side with **zero backend**. Open the tome, type a world, watch it get conjured, certified, and solved — then scroll the archive of fifty living, certified realms.

- **Live (GitHub Pages):** `https://<your-user>.github.io/<repo>/` — 100% client-side, no key.
- **Locally, with the real LLM path:**
  ```bash
  python -m certgym.web           # serves the same UI at http://127.0.0.1:8000
  ```
  The same server hosts the frontend **and** the LLM backend — flip the composer's **engine toggle** to *LLM* (lit only when `OPENAI_API_KEY` is set) and the real model designs, certifies, and plays your world.

<p align="center"><img src="assets/web_book.png" width="82%"/></p>
<p align="center"><em>Type a prompt → a world is conjured, <b>certified</b> ("✓ certified · solved in 15"), and solved. The red ray is the agent's <b>mouse-aim</b> firing at the switch.</em></p>

<p align="center"><img src="assets/web_archive.png" width="82%"/></p>
<p align="center"><em>The archive — fifty live worlds, each generated from its prompt and <b>proven solvable by a complete search oracle</b> right in the browser. Hover any card to watch the certified solution play.</em></p>

---

## The headline: the mouse-delta channel, *on the complete-oracle grid*

GI's vision policy has a **look/aim channel** (`mouse deltaX/deltaY`). Tile-walking alone never exercises it — so the grid gained a **ranged aim-and-shoot** mechanic that does, **without giving up the grid's complete BFS oracle**:

- The agent carries a persistent integer **aim vector** `(dx, dy) ∈ [-5, 5]²`, nudged by `AIM_LEFT/RIGHT` (= mouse deltaX) and `AIM_UP/DOWN` (= mouse deltaY). **Aiming is free** (no time passes, nothing moves); only move/wait/`FIRE` advance the clock.
- `FIRE` casts an instantaneous ray (blocked *only* by walls, so a shot crosses a lava lane the agent can't walk). A hit **switch** opens its keyless door; a hit **guard** is neutralised.
- **The trick that keeps BFS complete + fast:** aim is dropped from the search's dedup key, and the oracle consumes concrete **shot macros** (`[AIM…, FIRE]` sequences to hittable targets) instead of enumerating raw aim verbs — so aim is a *search-time constant* that adds zero state. This is proven by a **differential reference oracle** (keep aim *in* the search → both agree on SOLVABLE/UNSOLVABLE).

The generator makes the target **walk-unreachable** and hittable only by an **oblique** aim (a naive cardinal aim misses), and the goal stays unreachable until you shoot — so the aim channel is **load-bearing by construction**, and the coherence gate proves it (ablate all shooting → unsolvable). The witness carries real `AIM_*`+`FIRE`, so `witness_replay` exercises the channel on a fresh engine.

---

## What ships — results on 100 LLM-generated grid envs

`python -m certgym.cli --batch commands.txt --seeds 5` (20 prompts × 5 seeds, `gpt-4.1-mini`):

| stage | passed | | metric | value |
| --- | ---: | --- | --- | ---: |
| static invariants | 100/100 | | **validity (shipped)** | **100%** |
| instantiate | 100/100 | | **solvable (oracle proof)** | **100%** |
| non-degenerate | 100/100 | | **repair lift** | **+5%** (95%→100%) |
| **oracle (solvable + witness)** | 100/100 | | **agent success** (greedy planner) | **83%** |
| witness-replay verified | 100/100 | | **coherence (mechanic load-bearing)** | **100% · 0 cosmetic** |
| naive-rejection | 100/100 | | distinct mechanic combos | **20** |
| non-trivial (≥3 steps) | 100/100 | | mechanic evenness (norm. entropy) | **0.79** |

Two things worth pausing on:

- **Coherence has teeth.** On a 458-env gated sweep, the coherence gate lifted "shipped envs whose requested mechanics are actually load-bearing" from **63% → 100%** (129 → 0 cosmetic). A level for *"find the key to unlock the door"* used to be solvable *without ever touching the key*; now it hard-rejects unless the key genuinely gates the goal.
- **Agent success (83%) < solvable (100%) — on purpose.** The oracle proves all 100 beatable; the independent agent solves 83. That 17-point gap is exactly the **"env broken vs agent bad"** disambiguation — the training signal you'd optimise against — and it's meaningful *only because the oracle is independent of the agent*.

**One DSL, composed into distinct environment families** (all from text, all certified):

<p align="center">
<img src="assets/grid_fetch.gif" width="31%"/>
<img src="assets/grid_hazard.gif" width="31%"/>
<img src="assets/grid_enemies.gif" width="31%"/>
</p>
<p align="center">
<img src="assets/grid_collect.gif" width="31%"/>
<img src="assets/grid_pickplace.gif" width="31%"/>
<img src="assets/grid_boxes.gif" width="31%"/>
</p>
<p align="center"><em>fetch-a-key · cross-the-lava · flee-the-chaser · collect-all · carry-and-place · sokoban — plus buttons, teleporters, ice/mud floors, and aim-and-shoot.</em></p>

---

## Why a DSL (not freeform code)

The generator emits a **structured spec** in a fixed vocabulary — not per-env Python. That's the whole reliability trick:

| | freeform code gen | **DSL / schema (this)** |
| --- | --- | --- |
| generation space | unbounded → infinitely many ways to be subtly broken | **closed & typed → every field checkable** |
| solvability | no clean state to search | **oracle enumerates the state space → provable** |
| diversity | diff source text (meaningless) | **spec-space distance + primitive coverage → a number** |
| repair | reroll arbitrary code | **edit fields; re-certify** |

Diversity then comes from **composition inside the fence** (objectives × templates × mechanics × params), not unbounded code. The agent's base action space is just `{up,down,left,right,wait}` — every interaction (collect, open, push, carry, place, die) **auto-resolves on entering a tile** — which keeps the oracle's branching factor and the agent's controller tiny. A *ranged* level additively extends that with the `AIM_*`+`FIRE` mouse-delta verbs.

### Depth: staged quests, reactive chasers, measured difficulty

- **Staged quests.** The objective is an ordered list of **stages**, each a conjunction (`all_of`) of typed sub-goals (`reach_goal`, `collect_all`, `pick_and_place`, `collect_key`, `press_button`, `shoot_target`). *"Shoot the switch **then** grab the key **then** reach the exit"* is a 3-stage quest won only after all stages **in order** — the challenge's "code-level objective" as a verifiable *program*. A monotonic `stage` index rides in the search state, so the complete BFS stays complete.
- **Reactive chasers.** Enemies can *hunt the agent* — memoryless, deterministic, line-of-sight pursuit — and the **complete BFS still proves solvability against a pursuer** (the chaser's live cell moves *into* the search state; capped at 1 chaser on ≤12×12 so `agent × chaser` stays tractable). This is the sharpest env-solvable-vs-agent-weak demo: the oracle proves a 59-step evasion exists; the greedy agent gets caught in 21.
- **Difficulty is measured, not asserted.** A requested tier (`easy/medium/hard/brutal`) scales size + clutter; the gate reports the **achieved** difficulty (nodes expanded, witness length), so every env carries a `(requested, achieved)` pair — exactly the label a curriculum wants.

---

## The gate (the part that matters)

- **The grid oracle is a *complete* BFS.** Grid state is finite (`agent × inventory × doors × pickups × boxes × quest-stage × chaser-cell × t-mod-P × neutralized-targets`), so BFS proves **SOLVABLE *and* UNSOLVABLE** and returns the **shortest witness**. It's uniform-cost by *real ticks* (a move = 1, a mud step = 2, a free aim-nudge = 0), so the horizon is honored in ticks.
- **Every shipped env carries a witness** re-executed on a **fresh** engine (`witness_replay`) — a bad witness can never ship.
- **Coherence = the load-bearing proof.** For each requested mechanic, the audit **ablates** the affordance and re-runs the complete oracle: still solvable ⇒ the mechanic was *cosmetic* ⇒ **hard-reject**; unsolvable ⇒ *necessary*. Because the grid oracle is complete, these verdicts are **proofs** (`keep the barrier, delete the affordance` — e.g. to test a door, remove the *key*, not the door).

### The budget knee (measured, not guessed)

`--sweep-budget` holds a fixed set of hard levels (incl. a staged quest + a reactive chaser) and varies only the oracle's expansion budget:

| max_expansions | 200 | 800 | 3 000 | 12 000 | 50 000 | 200 000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| solvable-rate | 8% | 50% | 67% | 79% | **83%** | 83% |

<p align="center"><img src="assets/sweep.png" width="58%"/></p>

The knee (~12k–50k) is where extra compute stops buying coverage — the principled place to set "how hard should the oracle try before rejecting?". The remaining ~17% are correctly *rejected* within budget, never shipped broken.

---

## How this plugs into GI's three downstream uses

1. **Post-training environments.** An unbounded, *pre-certified* supply — each env comes with a machine-checkable goal predicate + bounded horizon, guaranteed solvable-but-non-trivial, and (now) with each requested mechanic proven load-bearing. Diversity is measured, not assumed.
2. **Code-level objectives.** The objective *is* code: `agent == goal` / `collected == all` / `item_placed` / `switch_neutralised` — a verifiable predicate, not a VLM guess on pixels. That predicate is what the oracle certifies and the reward fires on.
3. **Reward-model bridge.** Every play logs `(frame, state, event, reward_sparse, reward_dense, action)` tuples (`outputs/rm_bridge/`): rendered PNG frames beside the code-truth reward — the labelled **code-truth → pixel** data for a reward model. The canonical reward is the **sparse** goal predicate (un-hackable — it *is* the objective); a dense progress signal is logged as a **separate channel that never enters any optimisation target**.

---

## Repo layout

```
certgym/
  dsl/          schema.py (the DSL) · json_schema.py (strict LLM schema) · validators.py · entities.py
  engine/       base.py (Engine ABC) · registry · compose (substrate dispatch)
                grid/{engine,generators,render}          ← the grid substrate
  oracle/       base · result · grid_bfs (complete BFS) · registry
  checks/       pipeline.py (the 8-stage certify gate) · coherence.py (load-bearing audit) · degeneracy
  generation/   llm_client (provider-agnostic) · generator · mock (offline) · repair · usage
  requirements/ extract.py (command → requirement DAG, the ground-truth "what was asked")
  agent/        policy (Greedy + LLM + Vision) · loop
  recording/    recorder (RM-bridge tuples) · gif (side-by-side)
  metrics/      funnel · diversity (coverage + spec-distance) · table
  theme/        skin.py (prompt nouns → emoji/label; pure presentation)
  pipeline/     run_batch · library_sweep · report · sweep (budget knee)
  web/          server.py (hosts the UI + LLM /api) · __main__ (python -m certgym.web)
  cli.py
web/            the static "Book of Worlds" frontend (certgym.js = browser port) — GitHub Pages
library/gold/   50+ curated, certified worlds (spec/witness/coherence + level.png + play.gif)
docs/           grid-features-reference.md · coherence_report.html (dashboard) · known-issues.md
```

Provider-agnostic: OpenAI by default (strict structured outputs), Grok via one env-var swap (`OPENAI_BASE_URL` / `LLM_PROVIDER`) — GI is buying the *certify pipeline*, not a particular model.

---

## Honest limitations

See **[`docs/known-issues.md`](docs/known-issues.md)** for the full, tested list. In brief:

- **Chasers are the hardest to place well.** A reactive chaser can seal the only corridor and make a level (correctly) UNSOLVABLE — some seeds are rejected by the gate; the honest fix is to try another seed (the gate never ships a broken one). Mid-path chase oracle-verify is a known follow-up.
- **Teleporters are often *cosmetic* in a connected grid** (a portal that isn't the shortest route). The coherence gate labels these honestly rather than pretending they matter.
- **The agent is a weak stand-in.** `GreedyPolicy` (83%) and `LLMPolicy` are reactive per-step policies meant to expose the agent≠oracle gap, not to be strong.

---

## Run everything

```bash
python -m certgym.cli --demo            # fast offline batch (no key)
python -m certgym.cli --repl            # interactive prompt → env
python -m certgym.cli --command "..."   # one env, full 8-stage funnel + GIF
python -m certgym.cli --batch commands.txt --seeds 5   # the 100-env metrics table
python -m certgym.cli --sweep-budget    # the budget knee
python -m certgym.web                   # the browser UI (+ LLM path with a key)
python scripts/build_gold.py            # rebuild the 50+ world gold library (offline, deterministic)
pytest -q                               # determinism · oracle-soundness · coherence · invariants
```

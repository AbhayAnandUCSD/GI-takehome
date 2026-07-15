<h1 align="center">The Book of Worlds</h1>
<p align="center"><b>Turn a text command into a <i>certified</i> 2D training environment.</b><br>
An LLM draws the world; a complete-search gate ships only what it can <i>prove</i> is trainable.</p>

<p align="center">
  <img alt="python" src="https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img alt="tests" src="https://img.shields.io/badge/tests-112%20passing-2ea44f">
  <img alt="generation" src="https://img.shields.io/badge/generation-LLM%20freeform-c9a24a">
  <img alt="oracle" src="https://img.shields.io/badge/grid%20oracle-complete%20BFS-8a5cf6">
</p>

<p align="center"><b>▶ Live demo &amp; write-up: <a href="https://abhayanand.com/generalintuition">abhayanand.com/generalintuition</a></b></p>

<table align="center">
<tr>
<td width="50%" align="center"><img src="web/assets/hero_left.gif" width="100%"/></td>
<td width="50%" align="center"><img src="web/assets/hero_right.gif" width="100%"/></td>
</tr>
<tr>
<td align="center"><code>"the switch sits across a lava moat,<br>shoot it to unseal the door"</code></td>
<td align="center"><code>"a grand vault: two keys, a shoot-switch,<br>and the loot, then escape"</code></td>
</tr>
</table>

<p align="center"><em>One command → a certified world, solved by the <b>proof oracle</b> (a complete BFS).<br>
Left: a 2-axis <b>mouse-aim</b> dials in and fires across lava the agent cannot walk.<br>
Right: it composes — a staged quest whose every mechanic the gate proved <b>load-bearing</b>.</em></p>

---

## 60-second start

Generation is an LLM **drawing** each level, so you need an API key. The test suite needs none.

> Tested with **`gpt-5.6-terra`** (the default model — a weaker model draws more cosmetic/broken levels that the gate then rejects). Override with `OPENAI_MODEL`.

```bash
git clone <this-repo> && cd GI-takehome
python -m venv .venv && source .venv/bin/activate
pip install -e .
echo "OPENAI_API_KEY=sk-..." > .env          # OpenAI by default; Grok via OPENAI_BASE_URL

# one world, end to end — draw → certify → save the oracle's proof solution (GIF in outputs/)
python -m certgym.cli --command "grab the key, dodge the lava, unlock the door, reach the exit"

python -m certgym.cli --repl                  # type prompts, watch worlds get drawn + certified
python -m certgym.cli --batch commands.txt --seeds 5   # the metrics run → outputs/metrics.md
python -m certgym.web                         # local browser UI (same freeform pipeline)

pytest -q                                     # 112 tests — deterministic, no API key needed
```

Every run prints the ASCII layout + the 8-stage certify funnel and writes a **GIF of the oracle's certified proof solution**. The shipped artifact is the env + that proof — **you bring your own agent** to train on it.

---

## How an environment is created

The LLM owns **intent** (it draws the tiles); the gate owns **truth** (it proves the drawing is trainable). Nothing ships until it passes.

```mermaid
flowchart TD
    A["text command"] --> B["LLM <b>draws</b> the level as ASCII<br/>(freeform — no templates, no knobs)"]
    B --> C["parse → concrete Level<br/>walls · keys · lava · switches · boxes · enemies …"]
    C --> G{"CERTIFY · 8 stages · cheapest-first, fail-fast"}
    G -->|"reject + machine critique"| R["LLM redraws its own level<br/>(conversational repair, ≤ 3×)"]
    R --> C
    G -->|"ship ✓"| P["certified env + the oracle's<br/>proof solution + reward-model tuples"]
```

Because the model draws freely, most raw drawings are broken or lazy — which is exactly why the gate, not the generator, is the product. The shipped artifact is the **certified environment plus the oracle's proof solution**; you plug in your own agent to train on it.

---

## The gate — 8 checks, cheapest-first, fail-fast

An env ships only if it clears **all 8**. They run in order and bail on the first failure (cheap structural checks before the expensive search). Each answers one of two questions — **is it real?** (valid + provably solvable) or **is winning it earned?** (non-trivial + every mechanic load-bearing) — and because the grid oracle is a **complete** BFS, the answers are *proofs*, not heuristics.

| # | Stage | What it checks | Asks |
| :---: | --- | --- | :---: |
| 1 | `static` | well-formed: exactly one agent, valid glyphs, bounded horizon, a goal predicate that parses | real? |
| 2 | `instantiate` | the engine builds, resets, and evaluates the predicate/observation with no error | real? |
| 3 | `degeneracy_pre` | the start state doesn't *already* satisfy the objective (nothing to do) | earned? |
| 4 | `oracle` | a **complete BFS** returns a shortest winning **witness**, or proves the level UNSOLVABLE | real? |
| 5 | `witness_replay` | that witness, replayed on a **fresh** engine, actually reaches a win — a bad proof can't ship | real? |
| 6 | `degeneracy_naive` | no brain-dead baseline (do-nothing / walk-at-goal) already wins it — the mechanics must matter | earned? |
| 7 | `degeneracy_post` | the shortest solution is long enough (≥ a minimum × number of stages) — not solved in a move or two | earned? |
| 8 | `coherence` | **ablation** — delete each requested mechanic's affordance and re-run the oracle; still solvable ⇒ that mechanic was **cosmetic** ⇒ reject | earned? |

The two that carry the pitch: **`oracle`** (solvability is *proven*, not vibe-checked) and **`coherence`** (remove the key — if the level is still solvable, the key was cosmetic, so you *cannot* win by ignoring the point of the prompt).

---

## What you can ask for

Describe a world in plain language; the model draws it and the gate certifies it. Every mechanic must be **load-bearing** — the gate rejects it if you could win while ignoring it — and you can **combine** them freely.

| Say something like… | Looks like | Mechanic | Win when |
| --- | :---: | --- | --- |
| *"a twisty maze to the exit"* | 🤖 → 🏁 | navigation | you reach the goal |
| *"find the key to unlock the door"* | 🔑 🚪 | a key gates a locked door | the door opens |
| *"press the button to open the gate"* | 🔘 🚧 | a button opens a gate | you reach the goal |
| *"push the crate onto the plate"* | 📦 🎯 | a sokoban box you shove | the box sits on the plate |
| *"dodge the lava to the exit"* | 🌋 | lethal hazard (forces a detour) | you reach the goal |
| *"slide over ice, slog through mud"* | 🧊 🟤 | ice (slide) · mud (slow) floors | you reach the goal |
| *"sneak past the patrolling guard"* | 💂 | a timed patrol you must avoid | you reach the goal |
| *"escape while a robber hunts you"* | 🦹 | a homing chaser | you reach the goal |
| *"take the teleporter to the exit"* | 🌀 | a portal pair | you reach the goal |
| *"collect all the coins"* | 🪙 🪙 | pickups | you collect them all |
| *"carry the canister to the drop point"* | 📦 → 🎯 | pick-and-place | the item is on the target |
| *"shoot the switch across the lava, then reach the exit"* | 🔫 → 🏁 | **aim-and-shoot** (see below) | you shoot, then reach the goal |
| *"grab the key, dodge lava, unlock the door, then escape"* | 🔑 🌋 🚪 🏁 | **staged quest** (ordered) | every stage, in order |

---

## Metrics

`--batch commands.txt --seeds 5` runs the whole corpus through the gate and writes `outputs/metrics.md`: the certify **funnel** (how many drawings pass each stage), the **repair-lift** (extra envs saved by the conversational redraw), and **diversity** (mechanic coverage / distinct combos) — plus a GIF of each shipped env's oracle proof, a per-env ledger (`records.json`), and an `rm_bridge/` sample. This is the yield story: *given raw LLM drawings, how many become certified, trainable environments — and how varied are they.*

Every shipped env carries the code-truth reward and the oracle's proof; there is **no built-in agent** — GI supplies the policy that learns on these worlds.

---

## Structure

```
certgym/
  generation/   freeform.py  ← the LLM draws the level; conversational repair loop
                llm_client.py (provider-agnostic) · feedback · usage
  dsl/          schema.py (Level + typed sub-goals) · validators · entities
  engine/       base.py (Engine ABC) · registry · compose · grid/{engine,generators,render}
  oracle/       grid_bfs.py (complete BFS) · base · result · registry
  checks/       pipeline.py (the 8-stage certify gate) · coherence.py (load-bearing ablation) · degeneracy
  requirements/ extract.py (command → requirement DAG via the LLM — the gate's answer-key)
  recording/    recorder (reward-model tuples) · gif (the oracle's proof solution)
  metrics/      funnel · diversity · table
  pipeline/     run_batch.py (the metrics run)
  web/          server.py (local UI + freeform /api) · __main__
  cli.py
scripts/        build_showcase.py (bakes the frontend's 50-world archive from the pool)
web/            the Book of Worlds frontend (deployed to Pages) · assets/ the baked worlds
docs/           grid-features-reference.md
```

Two data levels: a **command** is intent the LLM draws; a **`Level`** is the concrete world it becomes. The certify gate depends only on the `Engine` and `Oracle` ABCs, so it is substrate-agnostic; grid is the shipped substrate.

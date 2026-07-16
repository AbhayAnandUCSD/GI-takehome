<h1 align="center">The Book of Worlds</h1>
<p align="center"><b>Turn a text command into a <i>certified</i> 2D training environment.</b><br>
An LLM draws the world; a complete-search gate ships only what it can <i>prove</i> is trainable.</p>

<p align="center">
  <img alt="python" src="https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img alt="tests" src="https://img.shields.io/badge/tests-399%20passing-2ea44f">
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

---

## 60-second start

```bash
git clone <this-repo> && cd GI-takehome
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip                    # 21.3+ — older pip can't do a pyproject-only editable install
pip install -e ".[dev]"                      # [dev] adds pytest; plain `-e .` if you won't run it
echo "OPENAI_API_KEY=sk-..." > .env          # OpenAI by default; Grok via OPENAI_BASE_URL
```

**Two commands.** `certgym` makes worlds and needs a key. `certgym-play` plays them and needs nothing.

```bash
# ── certgym — make worlds ──────────────────────────────────────────────────
certgym --command "a tiny room with lava between you and the exit"
certgym --command "..." --frames             # + per-step training data for that world
certgym --repl                               # keep typing prompts
certgym --batch commands.txt --seeds 5       # many worlds + the yield funnel

# ── certgym-play — play worlds (YOUR policy needs no key) ──────────────────
certgym-play --list                          # the 50 that ship certified in the box
certgym-play --world 25_a-floor-of-fire      # the DEFAULT policy is a vision LLM — needs a key
certgym-play --file outputs/single_a-tiny-room-….txt        # ...or a world YOU made
certgym-play --world 25_a-floor-of-fire --policy you:Yours  # ...or YOURS plays it — no key
```

> Generation is an LLM **drawing** each level, so `certgym` needs a key. Tested with **`gpt-5.6-terra`** — a weaker model draws more cosmetic/broken levels that the gate then rejects. Override with `OPENAI_MODEL`.
> **Playing needs no key**, and neither does `pytest -q` (399 tests). Only the *default* policy is an LLM, and replacing it is the point.

### What lands in `outputs/`

```
single_<slug>.gif     the oracle's proof solution, played           ← --command
single_<slug>.txt     THE WORLD — 414 bytes, replayable            ← --command
single_<slug>/        tuples.json + frames/f000.png …              ← --command --frames

metrics.md            the funnel: 100 drawn -> N certified, and where the rest died ← --batch
records.json          per-env ledger: every attempt, shipped or rejected, with why  ← --batch
gifs/                 oracle proofs for a diverse sample                            ← --batch
rm_bridge/NN_<slug>/  per-step training tuples (1 env; --rm-bridge 20 for twenty)   ← --batch
```

That `.txt` is the whole world in the same format as `certgym/corpus/` — the grid the model drew, plus a flat header carrying the objective, horizon, seed, and `witness`: the oracle's **proven-optimal** solution.

```
###########
#@...L...G#          @ you   ·   L lava   ·   G the exit
#....L....#
#....L....#
#.........#
###########
{"command": "a tiny room with lava…", "seed": 0, "objective": "reach_goal", "horizon": 100,
 "witness": ["down","down","down","right","right","right","right","right","up","up","up", …]}
```

The engine is deterministic, so those 414 bytes replay exactly — frames, states, rewards and all. **The GIF is a preview; the `.txt` is the artifact.** See [the training artifact](#the-training-artifact) for the per-step format.

---

## Bring your own policy

The oracle is the reference agent: it plays every world it certifies, and the proof GIF is that playthrough. But it reads code state, and yours won't — so the same worlds are reachable as **frames in, actions out**, with no key and no spend.

<p align="center"><img src="web/assets/agent_vs_oracle.gif" width="88%"/></p>

<p align="center"><em>One certified world, played twice. <b>Left:</b> the oracle's proof — complete BFS, optimal by construction.<br>
<b>Right:</b> a vision policy that sees only the rendered frame and answers one action at a time — it matched the proof, 16 for 16.</em></p>

**A policy is any object with `act()`**:

```python
# mypolicy.py
class MyPolicy:
    def act(self, obs, frame):        # frame = (H,W,3) uint8 — drop it for the symbolic obs
        return "up"                   # any of obs["legal_actions"]
```

```bash
certgym-play --world 25_a-floor-of-fire --policy mypolicy:MyPolicy
#  world  : a floor of fire pits between you and the goal
#  oracle : 24 ticks (proven optimal)
#  policy : mypolicy:MyPolicy reading rendered frames
#  ran out of time in 120 steps        <- that stub always walks up. yours won't.
```

**No API key** — the harness never calls a model to run *yours*. Whether you get pixels is decided by your own signature, not by inheriting from anything. Works on `--world` (the 50 in the box) and on `--file` (one you generated); `--gif out.gif` saves your run beside the oracle's proof.

**Your policy is not limited to the 50.** Play a world you generated with `--file`, or over HTTP call `/api/generate` — it mints a session too, so a prompt becomes a certified world your policy can play in the same breath (that one costs a model call; the rest never do).

```bash
certgym --command "a tiny room with lava between you and the exit"
#  writes  outputs/single_a-tiny-room-with-lava-between-you-and-th.txt   <- the world itself

certgym-play --file outputs/single_a-tiny-room-with-lava-between-you-and-th.txt \
             --policy mypolicy:MyPolicy
```

Drop `--policy` and the built-in vision policy plays instead — `gpt-5.6-terra`, pixels only, **solved that world in 24 steps against the 24-tick optimum**, and a freshly generated one in 16/16. It exists to show the socket works end to end with a real vision model; it isn't the product.

**Not Python?** The same loop is plain JSON over HTTP — `python -m certgym.web`, then:

```bash
curl -sXPOST localhost:8000/api/play/catalog -d '{}'          # -> 50 certified worlds
curl -sXPOST localhost:8000/api/play/new -d '{"id":"48_the-switch-sits-across-a-lava-moat-shoot-it"}'
                                                             # -> session + solutionLen
curl -sXPOST localhost:8000/api/play/reset -d '{"session":"…"}'          # -> the first frame
curl -sXPOST localhost:8000/api/play/step  -d '{"session":"…","actions":["up","aim_up","fire"]}'
```

Every step returns a PNG frame and the `legal` actions — `{up,down,left,right,wait}`, plus `aim_left/aim_right/aim_up/aim_down` (**mouse ΔX/ΔY**) and `fire` on a ranged level. **That is a controller.** `examples/play_over_http.py` is that loop in ~70 stdlib-only lines, importing nothing from `certgym` — so your policy can be any language, any model, any machine.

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
| *"shoot the switch across the lava, then reach the exit"* | 🔫 → 🏁 | **aim-and-shoot** (see above) | you shoot, then reach the goal |

---

## Metrics — does it actually work at supply?

One world proves a world. This is the yield curve: **given 100 levels the model drew (20 prompts × 5 seeds), how many survive the gate — and which stage killed the rest.**

```bash
certgym --batch commands.txt --seeds 5
#  writes  outputs/metrics.md      the FUNNEL: 100 drawn -> N certified, and where the
#                                  rest died (unsolvable? a cosmetic key you never
#                                  needed?) + repair-lift + mechanic diversity
#          outputs/records.json    per-env ledger — every attempt, shipped or not
#          outputs/gifs/           the oracle's proof for a diverse sample
#          outputs/rm_bridge/      per-step training tuples — ONE env by default,
#                                  --rm-bridge 20 for twenty, 0 for none
```

That funnel is the whole supply claim. The model draws freely, so plenty of raw levels are broken or lazy — the interesting number isn't that a world got made, it's **how many survived, and that the ones that did are provably worth training on.** The `coherence` rejects are the sharpest part: those are levels that *worked*, and got thrown out because the key you asked for turned out to be decoration.

### The training artifact

Because the reward is defined in **code** rather than judged from pixels, every step can be labelled with certainty. That is the `rm_bridge/` sample — what a policy *sees*, next to what the code *knows*:

```
outputs/rm_bridge/NN_<slug>/         ← --batch   (or outputs/single_<slug>/ ← --command --frames)
  tuples.json
  frames/f000.png  f001.png  …        one PNG per tick (32px tiles)
```

```jsonc
{
  "command":   "a twisty maze to the exit",
  "objective": "reach_goal",
  "note": "reward_sparse is the canonical training truth; reward_dense_logged is a
           separate channel and is NOT an optimization target.",
  "steps": [
    { "t": 0, "frame": "frames/f000.png",
      "state": { "grid_size": [16,14], "agent": [6,10], "goal": [14,3],
                 "walls": [[0,5], …], "hazards": [], … },   // 30 keys, real JSON
      "event": "reset",  "action": null,
      "reward_sparse": 0.0,  "reward_dense_logged": 0.0 },

    { "t": 1, "frame": "frames/f001.png",
      "state": { "agent": [7,10], … },
      "event": "move",   "action": "right",
      "reward_sparse": 0.0,  "reward_dense_logged": -0.024 }
  ]
}
```

`reward_sparse` fires **once**, exactly when the goal predicate flips — that's the code-truth. `reward_dense_logged` is a progress signal that is *logged only*: nothing in this repo optimizes it, and neither should you. It's labelled data for a downstream reward model, not a training signal here.

Get it with `certgym --command "…" --frames` for one world, or `certgym --batch … --rm-bridge 20` for twenty. Because the witness is **proven optimal**, every row is an expert demonstration — `(what the policy would see, the provably right move)`.

**Or derive it from any world, any time.** The `.txt` carries the proof and the engine is deterministic, so the frames regenerate exactly — no key, no model, no flag:

```python
from certgym import corpus
from certgym.recording.recorder import record_actions
from certgym.engine.grid.engine import GridEngine

c    = corpus.get("25_a-floor-of-fire-pits-between-you-and-the-goa")   # exact id; --list shows them
#      corpus.load_file("outputs/single_….txt")            # ...or one you generated
traj = record_actions(GridEngine, c.level, list(c.witness))
#  traj.frames    25 x (288,480,3) uint8   the pixels — len == steps + 1 (frame 0 is pre-move)
#  traj.states    25  the full symbolic dict per tick
#  traj.actions   24  ['down','down','down', …]   plain strings, not an enum
#  traj.rewards   24  sparse — 0 everywhere, 1.0 on the tick it wins
#  traj.dense     24  logged-only
#  traj.events    24  ['move','move', …, 'win']
#  traj.success   True
```

Storing the **actions** rather than the frames is deliberate: 414 bytes instead of 9 KB, exact rather than lossy, and re-renderable at any resolution. The GIF is a preview; the `.txt` is the artifact.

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
  corpus/       levels/*.txt ← 50 certified worlds as text, no key needed · serialize.py
  agent/        policy.py (LLMPolicy · VisionPolicy) · loop.py (run_episode) ← the socket
  recording/    recorder (reward-model tuples) · gif (oracle proof · oracle-vs-agent side-by-side)
  metrics/      funnel · diversity · table
  pipeline/     run_batch.py (the metrics run)
  web/          server.py (local UI + freeform /api + the free /api/play/* socket) · __main__
  cli.py        `certgym`       — generate (needs a key)
  play_cli.py   `certgym-play`  — play a certified world (the harness needs no key)
examples/       play_over_http.py (a policy loop in ~70 stdlib-only lines — imports no certgym)
scripts/        build_showcase.py (bakes the 50-world archive) · build_corpus.py · build_agent_demo.py
web/            the Book of Worlds frontend (deployed to Pages) · assets/ the baked worlds
docs/           grid-features-reference.md
```

Two data levels: a **command** is intent the LLM draws; a **`Level`** is the concrete world it becomes. The certify gate depends only on the `Engine` and `Oracle` ABCs, so it is substrate-agnostic; grid is the shipped substrate.

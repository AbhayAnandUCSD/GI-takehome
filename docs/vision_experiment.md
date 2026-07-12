# Vision agent + rendering experiment — the code-truth↔pixel bridge

GI's policy observes **rendered frames** and outputs controller actions; the environment's reward is
**code-defined**. This experiment builds the 2D analog: a policy that plays *certified* levels from
pixels, scored by the code oracle — and measures the gap that is the training signal.

## The vision agent

`VisionPolicy` (`certgym/agent/policy.py`) plays off `engine.render()` (the frame), never
`engine.state()`. Run it with `certgym --command "..." --vision-agent` (watch one) or
`certgym --vision-eval` (measure a spread). Enum-constrained actions via `LLMClient.choose_vision`
(the frame is sent as an inline PNG), so every move is legal.

**Fair single-frame baseline** (both matter — a naive baseline scored 0/8):
- frames are integer-upscaled to ≥480px (a 9×8 grid renders ~224px — thin walls unreadable);
- the policy is *stateful*: it tracks whether each move actually moved the agent and tells the model
  when a move was **BLOCKED by a wall** (proprioception a real policy has; without it a stateless
  single-frame policy bangs into walls forever).

## Result (8 certified envs, gpt-4.1-mini, ≤45 steps)

| policy | observation | solved |
| --- | --- | ---: |
| oracle (proof) | code state | **100%** (by construction) |
| symbolic greedy | `engine.state()` dict | **88%** |
| **vision** | **rendered pixels** | **~0–12%** (1 win incl. fetch-key-open-door, 1 lava death, rest timeout) |

The **~88-point oracle→vision gap is the code-truth↔pixel signal**: the code environment scores the
pixel policy with *certainty* — it knows the death at step 3, the win at 24, every timeout — which a
VLM on pixels could not. This is exactly why GI trains a specialized vision policy, and certgym is a
substrate for it: unlimited certified envs, code-defined rewards, an oracle upper bound.

## Object-context rendering ("lava looks like lava")

The grid renderer (`certgym/engine/grid/render.py`) draws **recognizable icons** — molten lava,
key shapes, a goal flag, coins, a monster, a crate, portal rings, a character agent — so a vision
policy can lean on pretrained visual priors instead of learning arbitrary colour→meaning mappings.

**Measured effect: none, for this model.** Semantic icons vs flat colours scored 0/8 vs 1/8 — within
noise at n=8. **Diagnosis:** the per-step trace shows the model already reasons about semantics
correctly ("that's the goal, move toward it"); its failures are **spatial** — it can't track which
cell it occupies or route around thin walls. Icons clarify *what* a tile is, not *where* the agent
is, and the **spatial floor masks any semantic benefit**.

**Implication (useful, honest):** semantic rendering is still the right choice — for a *trained*
policy that has learned spatial control and can then exploit object priors, for transfer, and for
human legibility — but its benefit is unmeasurable on a zero-shot VLM stuck below the spatial floor.

## Does a stronger model break the spatial floor?

| model | vision solved | note |
| --- | ---: | --- |
| gpt-4.1-mini | ~0–12% (1/8) | |
| **gpt-4.1** | **12% (1/8)** | solved the *lava* env **optimally** (10 steps) where mini died; still timed out on open-room/maze routing |

The spatial floor **persists across model tiers** — the bottleneck is the fundamental difficulty of
*precise 2D grid navigation from pixels* for current VLMs, not model scale (in this range) or object
semantics. gpt-4.1 can navigate perfectly on *some* layouts (optimal lava crossing) but is
inconsistent on others, so it's not uniformly hopeless — just unreliable. This *strengthens* the GI
thesis: you need a **trained** vision policy, not a bigger off-the-shelf VLM — and certgym is the
substrate (unlimited certified envs, code-defined rewards, an oracle upper bound) to train and
evaluate one. (Caveat: n=8, single-seed — directional, not significant.)

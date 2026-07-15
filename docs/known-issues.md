# Known issues & honest limitations

This is the tested, honest list of what does *not* work perfectly. It was produced by
beta-testing every grid mechanic offline (`scripts/build_gold.py` + the certify gate),
reading the per-env verdicts in `library/gold/index.json`.

## The framing that matters

**The certify gate never ships a broken environment.** Grid BFS is *complete*, so a
"reject" is the gate doing its job, not a silent failure. Most items below are therefore
**generator heuristics that sometimes produce a cosmetic or over-hard world, which the
gate then correctly rejects** — the honest workaround is to try another seed (the gate
guarantees the ones that *do* ship are solvable, non-trivial, and mechanic-load-bearing).

On the curated corpus (`scripts/build_gold.py`, offline, seeds 0–1 → 64 attempts):
**52/64 ship, 52/52 shipped are coherent, 0 cosmetic mechanics slipped through.** Every
requested mechanic is represented by ≥1 shipped world **except chase enemies** (0/4 —
see #1). The rejects break down below.

## Generator heuristics that get (correctly) rejected — retry another seed

| # | Symptom | Why | Status |
|---|---|---|---|
| 1 | **Chase enemies often rejected** — "chase_enemy is cosmetic" or the whole level is UNSOLVABLE | The chaser is spawned far from the agent but the generator does **not** verify it forces a detour (load-bearing). On many seeds it never threatens the shortest path (cosmetic → rejected); occasionally it seals the only corridor (UNSOLVABLE → rejected). | **Known gap.** Load-bearing chase-by-construction + mid-path oracle-verify is deferred (a mid-path spawn can seal the corridor, so it needs the same self-verifying carve the other gadgets use). Workaround: try another seed; `avoid-guards` (patrol) is the reliable "enemy" demo. |
| 2 | **Cosmetic patrol / hazard on some seeds** — "patrol_enemy/hazard_present is cosmetic" | A patrol or hazard that happens to land off every shortest path doesn't change the solution, so the coherence gate rejects it as decorative. | Gate working as intended. Retry seed; most seeds place it on the critical path. |
| 3 | **Over-hard "brutal" combos can be UNSOLVABLE** — e.g. brutal size + double gate + a chaser | Stacking a brutal grid, two keyed gates, and a reactive chaser can seal the level; the complete oracle proves it unsolvable and rejects it. | Gate working. Reduce difficulty or drop one mechanic; the gate never ships the sealed one. |
| 4 | **Some phrasings under-place a gate** — e.g. "a gauntlet of fire and locked doors" → "key_gates_door is missing" | The keyword generator sometimes prioritizes the hazard/difficulty knobs and doesn't carve the door as a *load-bearing* chokepoint, so the requested key-gate isn't necessary and coherence rejects. | Minor generator heuristic. Explicit phrasings ("grab the key to unlock the door") place a load-bearing gate reliably. |
| 5 | **Teleporters are usually cosmetic** in a connected grid | A portal that isn't the *only* / shortest route doesn't change reachability, so it's honestly labelled cosmetic (or rejected when the prompt implies it must matter). `sealed-key-decoy` shows the load-bearing case (portal is the only way through). | By design — the coherence gate refuses to pretend a decorative portal matters. |

## Genuine design limitations (not bugs)

- **The agent is a weak stand-in — on purpose.** `GreedyPolicy` and `LLMPolicy` time out on
  ranged (aim-shoot), sokoban, and teleporter worlds that the oracle *proves* solvable. That
  gap (`agent success 83%` vs `solvable 100%`) is the whole "env broken vs agent bad" training
  signal; a strong agent would erase it. In `library/gold/`, entries with `agent: timeout`
  are the sharpest examples.
- **Difficulty is `(requested, achieved)`, not guaranteed.** Requesting `brutal` scales size +
  clutter, but the *achieved* difficulty is whatever the gate measures (and, per #3, a too-hard
  request may be rejected rather than shipped). This is the honest curriculum label, not a bug.

## Frontend (the "Book of Worlds")

- **GitHub Pages is client-side only.** The LLM path (`/api/generate`) needs a local server
  (`python -m certgym.web`) with `OPENAI_API_KEY` set; the composer's LLM toggle is disabled
  until `/api/health` reports a key. The default in-browser generator (`web/certgym.js`) needs
  no key and is the full Pages experience.
- **Phosphor icons + Google Fonts load from a CDN** (React is vendored locally). Offline/air-gapped,
  the icons/fonts degrade gracefully; the worlds still generate, certify, and play.
- **The browser port is internally deterministic but not byte-identical to CPython.** `web/certgym.js`
  uses its own seedable PRNG, so the *same* prompt+seed yields a *different layout* in the browser
  vs Python — both are independently certified by their own complete oracle. It is validated by
  `web/selfcheck.mjs` (every mechanic must still certify + replay), not by byte-matching Python.

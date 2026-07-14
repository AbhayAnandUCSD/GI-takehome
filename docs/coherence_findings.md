# certgym coherence findings — gate ENFORCED (every shipped env honors the prompt)

_458 (prompt,seed) envs · generator: LLM gpt-4.1-mini_

> **Scope note.** This is the **historical gated sweep** that motivated the coherence gate; it
> was run before the grid-only cut, so the per-category table below still includes the now-archived
> heading/platformer substrates (`aim-launch`, `twin-stick`, `lofted-throw`, `hit_target`, …). The
> grid conclusions are unchanged and are what ships today. For the **current grid-only** numbers, see
> the offline gold sweep (`scripts/build_gold.py` → `library/gold/index.json`): **52/64 shipped,
> 52/52 coherent, 0 cosmetic**, and the interactive dashboard `docs/coherence_report.html`.

## Headline

- **shipped**: 397/458 (87%)
- **coherent (every requested mechanic load-bearing)**: 397/397 (100%)
- **cosmetic-mechanic findings**: 0
- **LLM spend**: $0.6062 (770 calls)

## Before → after (coherence fix)

| metric | before | after |
|---|---|---|
| coherence rate | 63% | 100% |
| cosmetic findings | 129 | 0 |

## Can a stronger model fix it? (gpt-5 escalation)

Re-ran **30** gpt-4.1-mini failures through **gpt-5**:

- now **shipped**: 30/30 (frontier model has better schema adherence)
- now shipped **and coherent**: 4/30 (13%)

> The model recovers *shippability* but barely moves *coherence* — because cosmetic mechanics are a **procedural-placement** bug in `materialize`, not a model-quality bug. You can't prompt your way out of it; the fix is the certification gate + the generator.

## What breaks (never shipped)

Rejected by the certify gate, by stage:

- `coherence`: 52
- `oracle`: 4
- `static`: 3
- `degeneracy_naive`: 2

## Is each requested mechanic load-bearing? (ablation verdicts)

| requirement | satisfied | cosmetic | missing | unknown |
|---|---|---|---|---|
| `arena_navigate` | 0 | **0** | 0 | 30 |
| `box_push` | 10 | **0** | 0 | 4 |
| `button_gates_door` | 26 | **0** | 0 | 0 |
| `carry_item` | 17 | **0** | 0 | 2 |
| `chase_enemy` | 17 | **0** | 0 | 2 |
| `collect_n` | 28 | **0** | 0 | 12 |
| `hazard_present` | 23 | **0** | 0 | 22 |
| `hit_target` | 0 | **0** | 0 | 72 |
| `key_gates_door` | 43 | **0** | 0 | 18 |
| `land_in_zone` | 0 | **0** | 0 | 28 |
| `multi_room` | 24 | **0** | 0 | 2 |
| `patrol_enemy` | 29 | **0** | 0 | 18 |
| `reach_goal` | 192 | **0** | 3 | 72 |
| `stage_order` | 34 | **0** | 0 | 14 |
| `teleporter_used` | 16 | **0** | 0 | 0 |

## Coherence by category

| category | n | shipped | coherent |
|---|---|---|---|
| aim-launch | 74 | 72 | 72 |
| adversarial-cosmetic | 52 | 45 | 45 |
| staged-quest | 40 | 35 | 35 |
| semantic-mismatch | 38 | 36 | 36 |
| combo | 32 | 21 | 21 |
| twin-stick | 26 | 26 | 26 |
| patrol-enemy | 24 | 18 | 18 |
| lofted-throw | 24 | 24 | 24 |
| reach-goal | 20 | 20 | 20 |
| key-door | 18 | 14 | 14 |
| sokoban | 16 | 5 | 5 |
| button-door | 14 | 12 | 12 |
| chase-enemy | 14 | 10 | 10 |
| hazard-avoid | 12 | 9 | 9 |
| collect-all | 10 | 10 | 10 |
| multi-gate | 10 | 10 | 10 |
| multi-room | 8 | 8 | 8 |
| pick-and-place | 6 | 6 | 6 |
| teleporter | 6 | 6 | 6 |
| hazard | 6 | 4 | 4 |
| collect | 4 | 4 | 4 |
| carry | 2 | 2 | 2 |
| multi_room | 2 | 0 | 0 |

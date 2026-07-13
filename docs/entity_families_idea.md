# Entity families — deferred design idea (grid + physics)

**Status:** idea, *deferred* (parked 2026-07-12). Applies to **both substrates** — the
grid already has most of this vocabulary; the platformer is catching up. Pick this up as
"Stage 3" whenever we come back to it.

## The idea

Instead of adding one bespoke mechanic at a time (goomba, lava, spring, key…), generalize
entities into a small set of **families × typed variants**. A family is one dataclass +
a `kind` enum; the engine dispatches behaviour by `kind`; cosmetic/param variants
(guard, bat, spinner) are just a `sprite`/params tag. This is the "infinite types"
north star applied to *entities* — combinatorial variety the generator can compose from a
fixed vocabulary, instead of N one-off mechanics.

The realization that prompted this: springs + stompable enemies + hazards + keyed gates is
already the skeleton of a Mario-ish platformer entity system. Families are the natural next
step.

## The key insight: split by DETERMINISM CLASS, not by costume

For a *certification* harness, cosmetics (goomba vs guard vs bat) are free and irrelevant.
What actually changes the plumbing is **how the entity's behaviour is determined**. There
are exactly three classes, and they need different handling:

| Class | Examples | Behaviour is… | Certification plumbing |
|---|---|---|---|
| **Time-deterministic** | goomba, bat, spinner, moving platform | a pure function of `t` | folded into the visited-key via `t mod P` — **already built** for platformer patrol enemies; grid patrol enemies too |
| **Agent-reactive** | chaser, guard-that-aggros | depends on the agent's path → genuine **state** | threaded into `snapshot`, **never folded**, count-capped for tractability. Grid already does this (chase enemies: memoryless, deterministic pursuit, excluded from `P`, ≤1 chaser, grid ≤12×12) |
| **Status-effect** | **ice = freeze N frames**, mud = slow | imposes a timed status on the **agent** | new agent state (e.g. `frozen_until`) in `snapshot` + visited-key; deterministic countdown |

Within each class, unlimited cheap cosmetic variants. A "guard" that patrols is a goomba
with different params + sprite — free. A "chaser" is real work. **Ice-that-freezes-you** is
the star of class 3: it doesn't kill, it makes you *wait*, adding timing/planning difficulty,
and it certifies cleanly (a countdown is fully deterministic and fold-safe).

## Concrete shape (data-oriented, matches the codebase)

The codebase style is *frozen dataclass + `kind` enum + engine dispatch* (how
`Mechanic`/`ObjectiveType`/`Template` already work) — NOT a deep OOP class tree.

```python
class EnemyKind(Enum):   PATROL, CHASE            # the determinism split
class HazardKind(Enum):  LETHAL, FREEZE, SLOW     # LETHAL = today's lava/spikes

@dataclass(frozen=True)
class Enemy:   kind: EnemyKind; ...geometry/params...; sprite: str = "goomba"
@dataclass(frozen=True)
class Hazard:  kind: HazardKind; rect: Rect; duration: int = 0   # frames, for status effects
```

- `lava` → `Hazard(LETHAL)`; `ice` → `Hazard(FREEZE, duration=30)`.
- `PatrolEnemy` → `Enemy(kind=PATROL)`; add `Enemy(kind=CHASE)`.
- `patrol_period_lcm()` already excludes non-patrol kinds (mirrors grid's chase exclusion).

## Certification implications (the honest engineering)

- Cosmetic/param patrol variants: ~free (params + sprite + the existing `t mod P` fold).
- **Stateful variants cost certified-rate.** Every agent-reactive or status variant enlarges
  the oracle's state space → harder search → more UNKNOWN → lower certified-rate. That fights
  the "maintain certainty" constraint. So **bias the vocabulary toward time-deterministic
  variants** (cheap, fold-safe, high ship-rate) and spend stateful ones (chase, freeze)
  deliberately, with tractability caps like the grid's ≤1 chaser.

## Recommended rollout — variant-driven (don't big-bang refactor)

We have exactly one enemy (goomba) and one hazard (lava) on the platformer. Abstracting
speculatively risks the wrong shape. Instead, let a **new variant in each family force the
generalization** (rule of three, informed by the grid's precedent):

1. Generalize `PatrolEnemy` → `Enemy(kind)`; add a **chase** variant (port the grid's
   memoryless-pursuit + snapshot-state pattern to continuous space).
2. Generalize `lava` → `Hazard(kind)`; add **ice/freeze** (`frozen_until` status effect) as
   the first non-lethal hazard.
3. Cosmetic variants (guard, bat, spikes) then fall out for free.

You can't add chase/freeze without the family, so the abstraction earns itself and new
gameplay is the payoff.

## Substrate-agnostic note

The grid `Mechanic` enum is effectively the "family list" already: WALLS, HAZARDS,
DOORS_KEYS, BUTTONS, PICKUPS, CARRY, BOXES, ENEMIES, TELEPORTERS. A longer-term move is a
*shared* entity-family vocabulary both substrates draw from (grid = discrete cells, physics =
continuous Rects), so a "chase enemy" or "freeze hazard" is one concept realized twice.
That also unblocks substrate-aware coverage metrics (make `derive_mechanics` polymorphic).

---

## What was left right now (as of parking this)

Branch `worktree-platformer-teeth`, 77/77 tests green. Stages per the plan
(`~/.claude/plans/handoff-physics-purrfect-codd.md`):

**Done + committed:**
- Stage 1 — difficulty gate (`degeneracy_naive`), 2D sub-goal reward, coin-aware oracle +
  escalation. (`4d822a3`)
- Stage 2 mechanics — springs (`6612dae`), stompable Goombas + `t mod P` fold (`cbdb153`),
  keys + locked doors (`f948aa7`).

**Stage 2 remaining (in progress now):**
- Real `PlatformerPolicy` agent (`agent/policy.py`) — a reactive controller off the
  platformer obs, so we get the honest naive↔oracle↔agent gap (today GreedyPolicy returns
  WAIT on platformer obs, and the showcase only replays the oracle witness).
- Keys/doors showcase GIF (finish the Stage-2 artifact:
  https://claude.ai/code/artifact/42919b67-035e-48ae-906f-5b7c9795a394).

**Stage 3 = this doc** (entity taxonomy: chase enemy + ice/freeze hazard).

**Later stages:**
- Moving platforms (iconic, but physics "carry" threatens replay determinism — prototype
  carefully; needs `t mod P` fold).
- A cheap second substrate (e.g. tilt-maze) to *prove* the certify gate is substrate-agnostic
  — likely higher leverage for "infinite types" than more platformer gadgets.
- Substrate-aware coverage metrics (`derive_mechanics` polymorphic over `PlatformerLevel`).
- README update (physics section: difficulty gate, real agent, mechanics, honesty about the
  positive-only lower bound).

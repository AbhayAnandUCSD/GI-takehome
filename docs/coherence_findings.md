# certgym coherence findings — is each requested mechanic load-bearing?

_458 (prompt,seed) envs · generator: LLM gpt-4.1-mini_

## Headline

- **shipped**: 430/458 (94%)
- **coherent (every requested mechanic load-bearing)**: 298/430 (69%)
- **cosmetic-mechanic findings**: 121
- **LLM spend**: $0.4253 (567 calls)

## Before → after (coherence fix)

| metric | before | after |
|---|---|---|
| coherence rate | 63% | 69% |
| cosmetic findings | 129 | 121 |

## Can a stronger model fix it? (gpt-5 escalation)

Re-ran **30** gpt-4.1-mini failures through **gpt-5**:

- now **shipped**: 30/30 (frontier model has better schema adherence)
- now shipped **and coherent**: 4/30 (13%)

> The model recovers *shippability* but barely moves *coherence* — because cosmetic mechanics are a **procedural-placement** bug in `materialize`, not a model-quality bug. You can't prompt your way out of it; the fix is the certification gate + the generator.

## What breaks (never shipped)

Rejected by the certify gate, by stage:

- `degeneracy_naive`: 24
- `oracle`: 2
- `static`: 1
- `witness_replay`: 1

## Is each requested mechanic load-bearing? (ablation verdicts)

| requirement | satisfied | cosmetic | missing | unknown |
|---|---|---|---|---|
| `arena_navigate` | 0 | **0** | 0 | 30 |
| `box_push` | 0 | **30** | 10 | 2 |
| `button_gates_door` | 30 | **0** | 0 | 0 |
| `carry_item` | 20 | **0** | 0 | 1 |
| `chase_enemy` | 3 | **23** | 0 | 0 |
| `collect_n` | 30 | **0** | 2 | 9 |
| `hazard_present` | 0 | **36** | 0 | 15 |
| `hit_target` | 0 | **0** | 0 | 72 |
| `key_gates_door` | 53 | **0** | 18 | 11 |
| `land_in_zone` | 0 | **0** | 0 | 28 |
| `multi_room` | 29 | **0** | 0 | 2 |
| `patrol_enemy` | 6 | **26** | 6 | 9 |
| `reach_goal` | 224 | **0** | 29 | 47 |
| `teleporter_used` | 12 | **6** | 0 | 0 |

## Cosmetic-mechanic findings (shipped but the mechanic wasn't required)

Each row is a prompt whose requested mechanic the level did NOT make load-bearing — proven by ablation (remove the affordance, re-run the complete oracle, still solvable).

| requirement | prompt | why it should matter (hypothesis) |
|---|---|---|
| `box_push` | push the crate onto the target tile | Atomic Sokoban: 'push'+'crate' → box_push; no goal/collect/carry keyword, so reach_goal fallback supplies the win. Tests single bo |
| `box_push` | a box blocks the only path; shove it aside to reach the exit | Push-block gate coherence: the box must actually sit on the sole path so it MUST be pushed. Audit ablation turns the box into an i |
| `box_push` | an easy open room: push the box onto the marked square | Easiest box-push instance in an open room. Tests that even the trivial single-box case yields a non-trivial witness (box start !=  |
| `box_push` | a hard sokoban puzzle: push the blocks out of the corridor t | Multi-block corridor congestion: 'sokoban'+'push'+'blocks' → box_push on the corridors template. Tests tunnel-deadlock avoidance ( |
| `box_push` | shove the block out of the passage so you can slip through t | Natural push-block phrasing: 'shove'+'block' → box_push, 'goal' → reach_goal. Tests that casual wording ('slip through') doesn't i |
| `box_push` | a big tough warehouse of crates to shove out of the way to t | Large-scale box pushing: 'crates'+'shove' → box_push. Tests generator tractability + solvability at size with multiple crates, and |
| `hazard_present` | dodge the lava and reach the goal | Avoidable hazard (not crossing): 'lava' → hazard_present, 'dodge' implies detour, no _CROSS word so unsatisfiable=False. CONSTRAIN |
| `hazard_present` | a hard maze with spikes and traps everywhere between you and | Dense hazards on a maze: 'spikes'+'traps' → hazard_present. Tests the hazard-free-spine invariant — a lethal-free path must exist  |
| `hazard_present` | weave around the fire pits to the finish | Natural avoid phrasing: 'fire'+'pit' → hazard_present, 'weave around' signals detour (no crossing verb → satisfiable). Tests that  |
| `hazard_present` | avoid the danger tiles in the corridor and get to the goal | Hazard in a narrow corridor: 'danger' → hazard_present, 'avoid' → detour. Corridors make load-bearing hazards hardest (little room |
| `hazard_present` | a brutal sprawling level full of acid pits, reach the exit a | Brutal-tier hazard density: 'acid'+'pit' → hazard_present. Tests that even a hazard-saturated brutal level still certifies (a safe |
| `hazard_present` | a tiny room, hop around the single spike pit to the goal | Minimal hazard: one 'spike pit' → hazard_present in a tiny room. Tests the smallest CONSTRAINT case — a single hazard tile must st |
| `patrol_enemy` | an open room with patrolling guards between you and the exit | Patrol isolation: 'patrolling'+'guards' → patrol_enemy (chase branch not triggered). A patrol is time-deterministic (folded via t  |
| `patrol_enemy` | time your run past the sentry pacing the corridor to the goa | Sentry synonym on corridors: 'sentry' → patrol_enemy. A corridor patrol is the cleanest timing puzzle — the sentry blocks the sole |
| `patrol_enemy` | slip past the soldiers marching the maze to the exit | Soldier synonym on a maze: 'soldiers' → patrol_enemy. Tests that multiple patrols on a maze fold correctly by the LCM of their per |
| `patrol_enemy` | a brutal gauntlet of guards on patrol; reach the exit withou | Brutal-tier patrol density: 'guards'+'patrol' → patrol_enemy. Tests that a heavily-patrolled level still certifies (a timing-feasi |
| `patrol_enemy` | dodge two patrolling monsters to reach the finish | Multiple patrols via 'monsters': patrol_enemy (enemy counts are not parsed into count, so the extractor emits one patrol_enemy req |
| `chase_enemy` | a monster chases you — escape to the exit | Chase precedence: 'chases' (a _CHASE token) → chase_enemy, taking priority over the 'monster' patrol keyword via the elif. Tests t |
| `chase_enemy` | a robber hunts you through the halls; reach the exit before  | Precedence stress: 'robber' is a patrol keyword but 'hunts' is a chase keyword — chase must win (checked first), emitting chase_en |
| `chase_enemy` | a hunter homes in on you while you race to the goal | Homing synonyms: 'hunter'+'homing' → chase_enemy. Tests the line-of-sight aggro (Bresenham) chaser as genuine unfolded state — its |
| `chase_enemy` | a homing creature hunts you through the maze; find the way o | Chaser on a maze: 'homing'+'hunts' → chase_enemy, 'way out' → reach_goal. Maze walls let the agent break line of sight — tests tha |
| `chase_enemy` | a relentless stalker pursues you across a tough level to the | More chase synonyms: 'stalk'/'pursue' → chase_enemy. Tests recognition breadth of the _CHASE vocab and that a single capped chaser |
| `chase_enemy` | a tiny room where a hunter chases you to the exit | Smallest chase arena: 'hunter'+'chases' → chase_enemy in a tiny room. Tests tractability of the agent×chaser state space at minimu |
| `teleporter_used` | use the portal to warp across the wall to the goal | Teleporter isolation: 'portal'+'warp' → teleporter_used, a SHORTCUT-class affordance. The audit removes the pair and checks the so |
| `teleporter_used` | step into the warp pad to skip across to the far exit | Warp-pad synonym: 'warp' → teleporter_used, 'exit' → reach_goal. Tests that the pad is a genuine shortcut (its use event appears i |
| `patrol_enemy` | a locked vault that needs a gold key guarded by a monster be | Key-gate plus patrol constraint: the key must gate the vault (exit) AND the monster must threaten the route to the key or door in  |
| `box_push` | boxes blocking the only path to the goal that you must push  | Signature push-block gate. The box must sit on the sole corridor to the goal so that turning it into an immovable wall (the ablati |
| `box_push` | a sokoban puzzle: shove the crate onto the pressure plate to | Box-as-weight combined with a button-door. Both the push and the plate must be load-bearing: box frozen to a wall must block the p |
| `box_push` | push the block out of the narrow corridor to clear a path to | Chokepoint clear-the-path: the block plugs a one-wide tunnel. Ablation (block -> immovable wall) must seal the corridor and make t |
| `box_push` | shove the crate off the path and dodge the lava to reach the | Sokoban + hazard combo. The crate must gate the path (block when frozen) AND the lava must force a detour (removing hazards shorte |
| `hazard_present` | shove the crate off the path and dodge the lava to reach the | Sokoban + hazard combo. The crate must gate the path (block when frozen) AND the lava must force a detour (removing hazards shorte |
| `box_push` | push the boulder onto the marked tile without wedging it int | Deadlock-aware pick-and-place: the box (boulder) must be pushed onto a target, and the layout must admit a non-deadlocking solutio |
| `hazard_present` | avoid the lava and route around the spikes to reach the gree | Constraint-class mechanic: 'avoid/around' keeps it satisfiable. Ablation removes the hazards and compares path length — a SHORTER  |
| `hazard_present` | thread the single safe gap between the fire pits to the exit | LavaGap pattern: one safe corridor through a hazard band. 'thread the gap' is satisfiable (routing, not stepping on lava). The haz |
| `hazard_present` | a room dusted with spikes and traps somewhere on the way to  | Cosmetic-hazard probe: vague placement invites a generator to scatter hazards off the optimal path. The audit removes them and if  |
| `patrol_enemy` | three guards on patrol routes blocking the only corridor to  | Time-deterministic patrol constraint: the guards must intersect the solution in space-time so the agent has to wait/time its run.  |
| `patrol_enemy` | sneak past the patrolling sentry and reach the treasure | Stealth-timing: a single sentry must occupy the spine on a folded period so passage requires a WAIT. Tests patrol-as-constraint —  |
| `patrol_enemy` | guards you must avoid somewhere in the dungeon on the way to | Cosmetic-enemy probe: vague 'somewhere' lets a generator park guards off the path. The audit removes the patrols and compares path |
| `chase_enemy` | a monster hunts you down through the dungeon while you escap | Reactive homing enemy (chase precedes patrol in the extractor). The chaser is genuine state; it must credibly threaten the escape  |
| `chase_enemy` | collect all the coins while a hunter homes in on you, then g | Collect-all + chaser + staged exit. The coins objective must enforce full collection AND the homing enemy must pressure the sweep. |

## Coherence by category

| category | n | shipped | coherent |
|---|---|---|---|
| aim-launch | 74 | 70 | 70 |
| adversarial-cosmetic | 52 | 49 | 35 |
| staged-quest | 40 | 34 | 26 |
| semantic-mismatch | 38 | 29 | 25 |
| combo | 32 | 32 | 3 |
| twin-stick | 26 | 26 | 26 |
| patrol-enemy | 24 | 21 | 4 |
| lofted-throw | 24 | 24 | 24 |
| reach-goal | 20 | 20 | 20 |
| key-door | 18 | 15 | 11 |
| sokoban | 16 | 16 | 0 |
| button-door | 14 | 14 | 12 |
| chase-enemy | 14 | 14 | 1 |
| hazard-avoid | 12 | 12 | 0 |
| collect-all | 10 | 10 | 10 |
| multi-gate | 10 | 10 | 8 |
| multi-room | 8 | 8 | 8 |
| pick-and-place | 6 | 6 | 6 |
| teleporter | 6 | 6 | 3 |
| hazard | 6 | 6 | 0 |
| collect | 4 | 4 | 4 |
| carry | 2 | 2 | 2 |
| multi_room | 2 | 2 | 0 |

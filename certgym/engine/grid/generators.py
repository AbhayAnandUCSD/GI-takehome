"""Procedural composer: EnvSpec (intent) -> Level (concrete layout).

Deterministic given the spec's seed. This is where CODE guarantees the boring
structural invariants — connectivity, in-bounds, no entity-in-wall, doors that
have a reachable key — so the LLM never has to count tiles. Semantic consistency
(does collect_all actually have pickups?) and true solvability are deliberately
left to the certify gate, which is what gives the repair/reject metrics real
signal.
"""

from __future__ import annotations

import random
from collections import deque
from typing import Dict, Iterable, List, Optional, Set, Tuple

from ...dsl.entities import EnemyKind
from ...dsl.schema import (
    Door,
    Enemy,
    EnvSpec,
    Key,
    Level,
    ObjectiveSpec,
    ObjectiveType,
    Pos,
    Switch,
    Teleporter,
    Template,
)
from .engine import _raycast          # the shared ray primitive (generator == engine)

NEI = [(0, -1), (0, 1), (-1, 0), (1, 0)]


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _inb(p, W, H):
    return 0 <= p[0] < W and 0 <= p[1] < H


def _neighbors(p, W, H):
    return [(p[0] + dx, p[1] + dy) for dx, dy in NEI if _inb((p[0] + dx, p[1] + dy), W, H)]


def _manh(a: Pos, b: Pos) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _spread_order(cells, rng) -> List[Pos]:
    """Farthest-point ordering: greedily emit cells so each new one is as far as
    possible from those already emitted. Turns a flat candidate pool into a spread
    traversal, so collectibles cover the map instead of bunching in one corner."""
    pool = list(cells)
    if not pool:
        return []
    rng.shuffle(pool)
    out = [pool.pop(0)]
    while pool:
        best_i, best_d = 0, -1
        for i, c in enumerate(pool):
            d = min(_manh(c, o) for o in out)
            if d > best_d:
                best_i, best_d = i, d
        out.append(pool.pop(best_i))
    return out


# --------------------------------------------------------------------------- #
# connectivity                                                                #
# --------------------------------------------------------------------------- #
def _components(W, H, walls: Set[Pos]):
    comp_id: Dict[Pos, int] = {}
    comps: List[List[Pos]] = []
    for y in range(H):
        for x in range(W):
            p = (x, y)
            if p in walls or p in comp_id:
                continue
            idx = len(comps)
            comp: List[Pos] = []
            stack = [p]
            comp_id[p] = idx
            while stack:
                c = stack.pop()
                comp.append(c)
                for n in _neighbors(c, W, H):
                    if n not in walls and n not in comp_id:
                        comp_id[n] = idx
                        stack.append(n)
            comps.append(comp)
    return comps, comp_id


def _ensure_connected(W, H, walls: Set[Pos], links: Iterable[Tuple[Pos, Pos]] = ()) -> Set[Pos]:
    """Carve the fewest walls so every floor cell is reachable — but count ``links``
    (teleporter endpoint pairs) as connections rather than tunnelling around them.

    Walking is not the only way to move. A region reachable ONLY through a portal is
    already connected; carving into it destroys exactly the level the prompt asked for
    ("a portal is the sole way into the sealed vault"). Without this, the generator digs
    the vault open and the coherence gate then rejects the level for not being sealed —
    the drawing was right and both halves of the harness were wrong.

    ``links`` defaults to empty, so every caller that has no portals is unchanged.
    Being link-aware can only ever carve LESS; the oracle stays the backstop — if a
    portal-only region isn't actually reachable, certify proves it UNSOLVABLE and the
    level is rejected, never shipped.
    """
    walls = set(walls)
    pairs = [(tuple(a), tuple(b)) for a, b in links]
    while True:
        comps, comp_id = _components(W, H, walls)
        if len(comps) <= 1:
            return walls
        # Union components joined by a portal: a and b are one region for our purposes.
        parent = list(range(len(comps)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a, b in pairs:
            ia, ib = comp_id.get(a), comp_id.get(b)
            if ia is None or ib is None:
                continue                      # an endpoint sits in a wall — not our problem
            ra, rb = find(ia), find(ib)
            if ra != rb:
                parent[ra] = rb
        groups: Dict[int, List[Pos]] = {}
        for i, comp in enumerate(comps):
            groups.setdefault(find(i), []).extend(comp)
        if len(groups) <= 1:
            return walls                      # portals already tie the map together
        # carve an L-tunnel between two genuinely unreachable GROUPS (not components,
        # or we would tunnel between two halves a portal already joins)
        keys = list(groups)
        a = groups[keys[0]][0]
        b = groups[keys[1]][0]
        x, y = b
        while (x, y) != a:
            if x < a[0]:
                x += 1
            elif x > a[0]:
                x -= 1
            elif y < a[1]:
                y += 1
            elif y > a[1]:
                y -= 1
            walls.discard((x, y))


# --------------------------------------------------------------------------- #
# BFS over free cells                                                          #
# --------------------------------------------------------------------------- #
def _bfs_dist(src: Pos, W, H, blocked: Set[Pos]) -> Dict[Pos, int]:
    dist = {src: 0}
    q = deque([src])
    while q:
        c = q.popleft()
        for n in _neighbors(c, W, H):
            if n in blocked or n in dist:
                continue
            dist[n] = dist[c] + 1
            q.append(n)
    return dist


def _bfs_path(src: Pos, dst: Pos, W, H, blocked: Set[Pos]) -> Optional[List[Pos]]:
    if src == dst:
        return [src]
    prev = {src: None}
    q = deque([src])
    while q:
        c = q.popleft()
        for n in _neighbors(c, W, H):
            if n in blocked or n in prev:
                continue
            prev[n] = c
            if n == dst:
                path = [n]
                while prev[path[-1]] is not None:
                    path.append(prev[path[-1]])
                return list(reversed(path))
            q.append(n)
    return None


def _reach(src: Pos, W, H, blocked: Set[Pos]) -> Set[Pos]:
    return set(_bfs_dist(src, W, H, blocked).keys())


def _natural_cut(agent, target, cand_cells, walls, door_cells, occupied, W, H,
                 extra_block=frozenset()):
    """The first cell in ``cand_cells`` whose closure separates ``agent`` from
    ``target`` (an articulation point on every agent->target path), or None.
    Placing a locked door there makes its key genuinely load-bearing. ``extra_block``
    (e.g. hazards) is impassable for the reachability test but not a wall."""
    if target is None:
        return None
    base = set(walls) | set(door_cells) | set(extra_block)
    for c in cand_cells:
        if c in door_cells or c in occupied or c == target or c == agent:
            continue
        if target not in _reach(agent, W, H, base | {c}):
            return c
    return None


def _carve_choke(agent, target, walls, occupied, door_cells, W, H, extra_block=frozenset(),
                 rng=None):
    """Wall a BFS shell around ``target`` (all but one gap cell) so the gap is the
    UNIQUE passage from ``agent`` to ``target`` — turning an over-connected open
    grid into a genuine gate. Returns ``(gap, new_walls_set)`` or None.

    Any path from a cell at target-distance >L to the target (distance 0) must
    cross distance exactly L, so if every distance-L cell but the gap is a wall,
    the gap is a cut. Only free, unoccupied cells are walled, and agent/target/all
    occupied cells are verified reachable through the gap (else that layer is
    skipped) — so a carve can never strand an entity."""
    if target is None:
        return None
    walls = set(walls)
    xb = set(extra_block)
    dist = _bfs_dist(target, W, H, walls | xb)      # target-distance over free cells
    if agent not in dist or dist[agent] < 2:
        return None
    protect = set(occupied) | set(door_cells) | {agent, target}
    Da = dist[agent]
    # Collect EVERY layer that yields a valid cut, then pick one via the seeded rng
    # so the chokepoint isn't always at the same ~1/3 depth (layout diversity).
    cands = []
    for L in range(1, Da):
        shell = [c for c, d in dist.items() if d == L]
        if not shell or any(c in protect for c in shell):
            continue
        gaps = [c for c in sorted(shell)
                if any(dist.get(n) == L - 1 for n in _neighbors(c, W, H))]
        for gap in gaps:
            new_walls = walls | (set(shell) - {gap})
            reach = _reach(agent, W, H, new_walls | xb)
            if gap in reach and target in reach and protect <= reach:
                cands.append((gap, new_walls))
                break                      # one gap per layer is enough
    if not cands:
        return None
    if rng is not None:
        return rng.choice(cands)
    cands.sort(key=lambda gw: abs(dist[gw[0]] - max(1, Da // 3)))   # deterministic fallback
    return cands[0]


def _carve_box_gate(agent, target, walls, occupied, door_cells, W, H, extra_block=frozenset(),
                    rng=None):
    """Make a box a LOAD-BEARING sokoban gate. Return ``(G, P, F, Cp, new_walls)``
    or None. The box sits on a 1-wide cut ``G``; the agent (standing at push-from
    ``Cp = G+p``) shoves it into a **dead-end pocket** ``P = G-p`` and continues to
    the target through the forward cell ``F = G+f`` (``f`` toward target, ``p`` ⟂
    ``f``). Verified with plain BFS: with the box treated as a wall at ``G`` the
    target is unreachable (load-bearing = exactly ``_ablate(BOX_PUSH)``), yet with
    the box present the single shove clears the only path (solvable). Deterministic
    (BFS + fixed layer/gap/orientation order, no RNG)."""
    if target is None:
        return None
    walls = set(walls)
    xb = set(extra_block)
    dist = _bfs_dist(target, W, H, walls | xb)
    if agent not in dist or dist[agent] < 3:
        return None
    protect = set(occupied) | set(door_cells) | {agent, target}
    Da = dist[agent]
    layers = list(range(1, Da))
    if rng is not None:
        rng.shuffle(layers)                             # vary the gate depth per seed
    else:
        layers.sort(key=lambda l: (abs(l - max(1, Da // 3)), l))
    for L in layers:
        shell = [c for c, d in dist.items() if d == L]
        if not shell or any(c in protect for c in shell):
            continue
        gs = sorted(shell)
        if rng is not None:
            rng.shuffle(gs)                             # vary which cell is the gate
        for G in gs:
            for f in NEI:                              # forward: one step toward target
                F = (G[0] + f[0], G[1] + f[1])
                if dist.get(F) != L - 1 or F in walls or F in xb:
                    continue
                for p in NEI:                          # perpendicular escape axis
                    if p[0] * f[0] + p[1] * f[1] != 0:
                        continue
                    P = (G[0] - p[0], G[1] - p[1])     # dead-end pocket (shove destination)
                    Cp = (G[0] + p[0], G[1] + p[1])    # push-from (agent side)
                    if not (_inb(P, W, H) and _inb(Cp, W, H)):
                        continue
                    if P in protect or Cp in protect or P in xb or Cp in xb:
                        continue
                    new_walls = (walls | (set(shell) - {G})) - {P, Cp, F}
                    if any(x in new_walls for x in (G, P, Cp, F)):
                        continue
                    block = new_walls | xb
                    # P must be a dead-end (only exit is G) so it's not a bypass
                    if any(n != G and n not in block for n in _neighbors(P, W, H)):
                        continue
                    # load-bearing: box == wall at G ⇒ target unreachable
                    if target in _reach(agent, W, H, block | {G}):
                        continue
                    # solvable: reach the push-from, shove G→P, then G→F→target
                    if Cp not in _reach(agent, W, H, block | {G}):
                        continue
                    if target not in _reach(G, W, H, block | {P}):
                        continue
                    if not protect <= _reach(agent, W, H, block | {P}):
                        continue
                    return G, P, F, Cp, new_walls
    return None


def _place_detour_hazards(agent, target, walls, occupied, n_hazards, W, H, rng=None):
    """Hazard a full shortest-path *layer* so EVERY shortest agent->target path is
    blocked, forcing a strictly longer SAFE detour (⇒ removing the hazards shortens
    the solution ⇒ load-bearing). Return the hazard cells, or [] if no layer within
    ``n_hazards`` leaves a still-solvable longer route. Deterministic (BFS + fixed
    layer order). MUST run before the spine is reserved, so the reserved solution
    routes around it."""
    if target is None or n_hazards <= 0:
        return []
    da = _bfs_dist(agent, W, H, walls)
    dt = _bfs_dist(target, W, H, walls)
    if target not in da:
        return []
    D0 = da[target]
    if D0 < 3:
        return []
    protect = set(occupied) | {agent, target}
    cands = []
    for L in range(1, D0):
        # every shortest path passes exactly one cell with da==L and dt==D0-L
        layer = [c for c in da if da.get(c) == L and dt.get(c) == D0 - L]
        if not layer or len(layer) > n_hazards:
            continue
        if any(c in protect for c in layer):    # can't hazard a protected cell
            continue
        blocked = set(walls) | set(layer)
        d1 = _bfs_dist(agent, W, H, blocked)
        if target not in d1 or d1[target] <= D0:  # no longer safe route ⇒ not a detour
            continue
        if not protect <= set(d1):                # something got sealed off
            continue
        cands.append(layer)
    if not cands:
        return []
    # pick which bottleneck to lava via the seeded rng (varied depth/shape) so lava
    # doesn't "work one way" across every env — but bias toward the narrower half so
    # a wide layer doesn't over-constrain a multi-gate grid into unsolvability.
    if rng is not None:
        cands.sort(key=len)
        k = max(1, (len(cands) * 2) // 3)
        chosen = rng.choice(cands[:k])
    else:
        chosen = min(cands, key=len)
    return list(chosen)


def _carve_teleporter_pocket(agent, target, walls, occupied, W, H, extra_block=frozenset()):
    """Isolate ``target`` in a walled pocket whose ONLY entrance is a teleporter:
    endpoint ``A`` inside the pocket, ``B`` outside (agent-reachable). Returns
    ``(A, B, new_walls)`` or None. Load-bearing by construction — remove the portal
    and ``target`` is unreachable (the pocket is a full wall ring). Deterministic."""
    if target is None:
        return None
    walls = set(walls)
    xb = set(extra_block)
    dist = _bfs_dist(target, W, H, walls | xb)
    if agent not in dist or dist[agent] < 4:
        return None
    protect = set(occupied) | {agent, target}
    for L in (2, 3):                                   # a small pocket around target
        shell = [c for c in dist if dist[c] == L]
        if not shell or any(c in protect for c in shell):
            continue
        new_walls = walls | set(shell)
        inside = _reach(target, W, H, new_walls | xb)  # the sealed pocket
        outside = _reach(agent, W, H, new_walls | xb)
        if target in outside:                          # shell wasn't a full ring
            continue
        A = next((c for c in sorted(inside)
                  if c != target and c not in occupied and c not in xb), None)
        B = next((c for c in sorted(outside)
                  if c != agent and c not in occupied and c not in xb), None)
        if A is None or B is None or A == B:
            continue
        if target not in _reach(A, W, H, new_walls | xb):   # A must reach target inside
            continue
        return A, B, new_walls
    return None


# --------------------------------------------------------------------------- #
# templates                                                                   #
# --------------------------------------------------------------------------- #
def _template_walls(template: Template, W, H, density, n_rooms, rng) -> Set[Pos]:
    if template == Template.MAZE:
        return _maze_walls(W, H, rng)
    if template == Template.ROOMS:
        return _rooms_walls(W, H, n_rooms, rng)
    if template == Template.CORRIDORS:
        return {(x, y) for y in range(H) for x in range(W) if x % 2 == 1 and y % 2 == 1}
    # OPEN
    walls = set()
    for y in range(1, H - 1):
        for x in range(1, W - 1):
            if rng.random() < density:
                walls.add((x, y))
    return walls


def _maze_walls(W, H, rng) -> Set[Pos]:
    walls = {(x, y) for y in range(H) for x in range(W)}
    start = (0, 0)
    walls.discard(start)
    visited = {start}
    stack = [start]
    while stack:
        c = stack[-1]
        opts = []
        for dx, dy in [(2, 0), (-2, 0), (0, 2), (0, -2)]:
            n = (c[0] + dx, c[1] + dy)
            if _inb(n, W, H) and n not in visited:
                opts.append(n)
        if opts:
            n = rng.choice(opts)
            between = ((c[0] + n[0]) // 2, (c[1] + n[1]) // 2)
            walls.discard(between)
            walls.discard(n)
            visited.add(n)
            stack.append(n)
        else:
            stack.pop()
    return walls


def _rooms_walls(W, H, n_rooms, rng) -> Set[Pos]:
    walls: Set[Pos] = set()
    n_v = max(0, (n_rooms - 1) // 2 + (n_rooms - 1) % 2)
    n_h = max(0, (n_rooms - 1) // 2)
    for _ in range(n_v):
        c = rng.randint(1, W - 2)
        gap = rng.randint(0, H - 1)
        for y in range(H):
            if y != gap:
                walls.add((c, y))
    for _ in range(n_h):
        r = rng.randint(1, H - 2)
        gap = rng.randint(0, W - 1)
        for x in range(W):
            if x != gap:
                walls.add((x, r))
    return walls


# --------------------------------------------------------------------------- #
# main                                                                         #
# --------------------------------------------------------------------------- #
def materialize(spec: EnvSpec) -> Level:
    g = spec.generator
    # aim-and-shoot levels use a dedicated, self-verifying constructor (a "shooting
    # gallery" that composes lava + navigation + one shot). Keeps the general grid
    # generator untouched for every other env.
    if g.n_switches > 0 or g.shoot_enemies:
        return _materialize_ranged(spec)
    # door-is-win / box-onto-plate: the destination is the door/plate itself (no goal
    # tile). Only when the headline is that objective AND no reach_goal leaf exists
    # (a staged quest that ends in reach_goal keeps the classic goal-tile behaviour).
    _leaf_kinds = {l.type for stage in (spec.stages or ()) for l in stage}
    if spec.objective.type == ObjectiveType.OPEN_DOOR and ObjectiveType.REACH_GOAL not in _leaf_kinds:
        return _materialize_open_door(spec)
    if spec.objective.type == ObjectiveType.BOX_ON_TARGET and ObjectiveType.REACH_GOAL not in _leaf_kinds:
        return _materialize_box_plate(spec)
    rng = random.Random(spec.seed)
    # A chase enemy makes reachable-state ~ agent_cells x chaser_cells, so the
    # grid is hard-capped at 12x12 to keep the complete BFS tractable.
    hi = 12 if g.enemy_chase else 24
    # Each load-bearing gadget (key/box/hazard/teleporter/button) carves walls and
    # reserves cells; stacking several in a small grid over-constrains it into
    # occasional unsolvability. Raise the size FLOOR with the gadget count so combos
    # have room — but never the ceiling (bigger grids blow the oracle's search budget
    # on staged/collect quests). Simple envs stay small (fast, tight).
    n_gadgets = (bool(g.n_keys) + bool(g.n_boxes) + bool(g.n_hazards)
                 + bool(g.n_teleporters) + bool(g.n_buttons)
                 + bool(g.n_ice) + bool(g.n_mud))
    lo = min(hi, 6 + 3 * n_gadgets)
    W = _clamp(g.width, lo, hi)
    H = _clamp(g.height, lo, hi)

    walls = _template_walls(g.template, W, H, g.wall_density, g.n_rooms, rng)
    walls = _ensure_connected(W, H, walls)
    free = [(x, y) for y in range(H) for x in range(W) if (x, y) not in walls]
    rng.shuffle(free)

    occupied: Set[Pos] = set()

    def take(pred=None, pool=None) -> Optional[Pos]:
        for c in (pool if pool is not None else free):
            if c in occupied:
                continue
            if pred is None or pred(c):
                occupied.add(c)
                return c
        return None

    agent = take()
    if agent is None:  # pathological: 1 free cell
        agent = free[0]
        occupied.add(agent)
    dist_agent = _bfs_dist(agent, W, H, walls)
    reachable = [c for c in free if c in dist_agent and c != agent]
    reachable.sort(key=lambda c: -dist_agent[c])  # farthest first

    # The goal/item anchor is picked RANDOMLY among the farthest third — still far
    # from the agent (so the level stays non-trivial) but not always the same
    # corner across seeds. A drop target is placed far from its item (a real carry).
    far_third = reachable[: max(1, len(reachable) // 3)]

    def take_far():
        pool = list(far_third)
        rng.shuffle(pool)
        return take(pool=pool + reachable)

    def take_away_from(anchor):
        if anchor is None:
            return take(pool=reachable)
        cand = sorted((c for c in reachable if c not in occupied),
                      key=lambda c: -_manh(c, anchor))
        return take(pool=cand)

    obj = spec.objective.type
    goal: Optional[Pos] = None
    item: Optional[Pos] = None
    target: Optional[Pos] = None
    pickups: List[Pos] = []

    # --- objective anchors (goal / item / target) -------------------------- #
    # pickups are NOT placed here — they are all placed together, spread out and
    # clear of the goal, once the anchors are finalised (see below).
    if obj == ObjectiveType.REACH_GOAL:
        goal = take_far()
    elif obj == ObjectiveType.PICK_AND_PLACE:
        item = take_far()
        target = take_away_from(item)

    # NOTE: no decoy carry item. Placing an item+target under a reach_goal objective
    # created a COSMETIC carry (the win never needs it) — the coherence gate would
    # reject it. Carry entities exist ONLY when a pick_and_place leaf governs the win.

    # --- staged top-up: place entities every leaf needs, not just the headline #
    # (degenerate single-objective specs have no `stages`, so this is a no-op and
    #  the layout is byte-identical to before). Ordering is enforced by the win
    #  predicate, so this only has to make the whole quest *solvable*.
    key_colors = list(range(g.n_keys))
    n_buttons_eff = g.n_buttons
    if spec.stages:
        leaves = [l for stage in spec.stages for l in stage]
        kinds = {l.type for l in leaves}
        if ObjectiveType.REACH_GOAL in kinds and goal is None:
            goal = take_far()
        if ObjectiveType.PICK_AND_PLACE in kinds and item is None:
            item = take_far()
            target = take_away_from(item)
        for c in sorted({l.ref for l in leaves
                         if l.type == ObjectiveType.COLLECT_KEY and l.ref is not None}):
            if c not in key_colors:
                key_colors.append(c)
        if ObjectiveType.PRESS_BUTTON in kinds and n_buttons_eff < 1:
            n_buttons_eff = 1

    # --- pickups: SPREAD across the map, kept clear of the goal ------------- #
    # farthest-first placement used to bunch every pickup in the goal's corner,
    # so "collect then reach" was a trivial sweep. Instead place them all here via
    # farthest-point spread, with a gap from the objective anchors, so a collect
    # quest is a genuine tour. Ordering is still enforced by the win predicate.
    leaves_all = [l for stage in (spec.stages or ((spec.objective,),)) for l in stage]
    collect_needs = [(l.count or g.n_pickups or 1)
                     for l in leaves_all if l.type == ObjectiveType.COLLECT_ALL]
    n_pick = max(collect_needs) if collect_needs else g.n_pickups
    if n_pick > 0:
        anchors = [c for c in (goal, item, target) if c is not None]
        gap = max(2, (W + H) // 8)
        cand = [c for c in reachable
                if c not in occupied and all(_manh(c, a) >= gap for a in anchors)]
        if len(cand) < n_pick:  # gap filter too strict on a cramped grid -> relax
            cand = [c for c in reachable if c not in occupied]
        for c in _spread_order(cand, rng)[:n_pick]:
            occupied.add(c)
            pickups.append(c)

    # A gate/detour should stand between the agent and the FINAL objective anchor,
    # so its key/box/hazard is genuinely required (not bypassable decoration).
    gate_target = goal if goal is not None else (target if target is not None else item)

    # --- load-bearing DETOUR hazards, placed BEFORE the spine is reserved ---- #
    # so the reserved SAFE solution routes AROUND them ⇒ removing them shortens the
    # path ⇒ they are load-bearing (not the off-spine decoration they used to be).
    hazards: List[Pos] = []
    for c in _place_detour_hazards(agent, gate_target, walls, occupied, g.n_hazards, W, H, rng=rng):
        occupied.add(c)
        hazards.append(c)
    hazard_set: Set[Pos] = set(hazards)

    # --- reserved spine: shortest SAFE paths (avoid hazards) to objective cells #
    spine: Set[Pos] = {agent}
    spine_targets = [c for c in (goal, item, target, *pickups) if c is not None]
    for tcell in spine_targets:
        p = _bfs_path(agent, tcell, W, H, walls | hazard_set)
        if p:
            spine.update(p)

    # --- doors + keys along the spine -------------------------------------- #
    keys: List[Key] = []
    doors: List[Door] = []
    door_cells: Set[Pos] = set()

    spine_mid = [c for c in spine if c != agent and c not in occupied]
    rng.shuffle(spine_mid)

    def _choose_gate(cands):
        """(door_pos, new_walls_or_None). new_walls set => a chokepoint to commit."""
        nc = _natural_cut(agent, gate_target, cands, walls, door_cells, occupied, W, H,
                          extra_block=hazard_set)
        if nc is not None:
            return nc, None
        carved = _carve_choke(agent, gate_target, walls, occupied, door_cells, W, H,
                              extra_block=hazard_set, rng=rng)
        if carved is not None:
            return carved[0], carved[1]
        for c in cands:  # fallback: any spine cell (may be cosmetic — flagged honestly)
            if c not in door_cells and c not in occupied:
                return c, None
        return None, None

    for color in key_colors:
        door_pos, new_walls = _choose_gate(spine_mid)
        if door_pos is None:
            break
        # key must sit on the agent's side once this door is closed (use the carved
        # walls if we're about to commit one)
        eff_walls = new_walls if new_walls is not None else walls
        blocked = set(eff_walls) | {door_pos} | door_cells | hazard_set
        agent_side = _bfs_dist(agent, W, H, blocked)
        key_pool = [c for c in reachable if c in agent_side and c not in occupied
                    and c != door_pos and (new_walls is None or c not in new_walls)]
        key_pool.sort(key=lambda c: -agent_side[c])
        key_pos = take(pool=key_pool)
        if key_pos is None:
            continue
        if new_walls is not None:                 # commit the carve atomically
            newly = new_walls - walls
            walls = new_walls
            free[:] = [c for c in free if c not in newly]
            reachable[:] = [c for c in reachable if c not in newly]
            pth = _bfs_path(agent, gate_target, W, H, walls | hazard_set)   # protect the choke
            if pth:
                spine.update(pth)
            spine_mid = sorted(c for c in spine if c != agent and c not in occupied)
        occupied.add(door_pos)
        door_cells.add(door_pos)
        doors.append(Door(pos=door_pos, color=color))
        keys.append(Key(pos=key_pos, color=color))

    # --- buttons + button-doors -------------------------------------------- #
    buttons: List[Pos] = []
    for _ in range(n_buttons_eff):
        door_pos, new_walls = _choose_gate(spine_mid)
        if door_pos is None:
            break
        eff_walls = new_walls if new_walls is not None else walls
        blocked = set(eff_walls) | {door_pos} | door_cells | hazard_set
        agent_side = _bfs_dist(agent, W, H, blocked)
        btn_pool = [c for c in reachable if c in agent_side and c not in occupied
                    and c != door_pos and (new_walls is None or c not in new_walls)]
        btn_pos = take(pool=btn_pool)
        if btn_pos is None:
            continue
        if new_walls is not None:                 # commit the carve atomically
            newly = new_walls - walls
            walls = new_walls
            free[:] = [c for c in free if c not in newly]
            reachable[:] = [c for c in reachable if c not in newly]
            pth = _bfs_path(agent, gate_target, W, H, walls | hazard_set)
            if pth:
                spine.update(pth)
            spine_mid = sorted(c for c in spine if c != agent and c not in occupied)
        occupied.add(door_pos)
        door_cells.add(door_pos)
        doors.append(Door(pos=door_pos, color=0, button_controlled=True))
        buttons.append(btn_pos)

    # --- reserve access to keys/buttons too (before hazards/boxes) ---------- #
    # The initial `spine` only reserved paths to goal/item/target/pickups. A key
    # or button placed deep in a carved pocket must ALSO stay reachable, or a
    # later off-spine hazard/box could seal it in -> UNSOLVABLE. Doors are passable
    # in pathing (not in `walls`), so the agent-side route to each affordance is
    # hazard-protected here.
    for _kp in [k.pos for k in keys] + list(buttons):
        p = _bfs_path(agent, _kp, W, H, walls | hazard_set)
        if p:
            spine.update(p)

    # --- load-bearing box gate (sokoban chokepoint) ------------------------ #
    # One box made genuinely required: a 1-wide cut the agent must shove aside.
    # (Ablation walls ALL boxes, so a single gating box already makes BOX_PUSH
    #  load-bearing; the rest, below, stay decorative.)
    boxes: List[Pos] = []
    box_gate_placed = False
    if g.n_boxes > 0:
        bg = _carve_box_gate(agent, gate_target, walls, occupied, door_cells, W, H,
                             extra_block=hazard_set, rng=rng)
        if bg is not None:
            box_gate_placed = True
            G, P, F, Cp, new_walls = bg
            newly = new_walls - walls
            walls = new_walls
            free[:] = [c for c in free if c not in newly]
            reachable[:] = [c for c in reachable if c not in newly]
            occupied.update({G, P})                     # box cell + reserved pocket
            spine.update({G, P, F, Cp})                 # protect the gate from hazards
            pa = _bfs_path(agent, Cp, W, H, walls | hazard_set | {G})  # approach (box G blocks!)
            if pa:
                spine.update(pa)
            pe = _bfs_path(G, gate_target, W, H, walls | {P} | hazard_set)  # exit after shove
            if pe:
                spine.update(pe)
            boxes.append(G)

    # --- floor family: ice (slide) / mud (slow) on a forced crossing -------- #
    # Carve a chokepoint (a cut on the way to the goal) and fill the gap + a short run
    # with the floor tile, so the agent MUST cross it. It is load-bearing by *behaviour*
    # (coherence ablates tile -> normal floor and checks the ticks-to-win change):
    #   ICE  — placed as a STRAIGHT run in the agent's entry direction so the whole
    #          crossing is ONE slide (1 tick) instead of N walked ticks -> a real
    #          slide-shortcut (removing it lengthens the clock).
    #   MUD  — each tile costs 2 ticks, so a forced mud crossing costs ticks -> removing
    #          it shortens the clock. (Shape doesn't matter for mud.)
    # One floor gate only, and not stacked on a box gate (avoids over-constraint).
    ice: List[Pos] = []
    mud: List[Pos] = []
    floor_kind = ("mud", mud, g.n_mud) if g.n_mud > 0 else (("ice", ice, g.n_ice) if g.n_ice > 0 else None)
    if floor_kind is not None and gate_target is not None and not box_gate_placed:
        _kname, _klist, _kn = floor_kind
        carved = _carve_choke(agent, gate_target, walls, occupied, door_cells, W, H,
                              extra_block=hazard_set | set(boxes), rng=rng)
        if carved is not None:
            gap, new_walls = carved
            newly = new_walls - walls
            walls = new_walls
            free[:] = [c for c in free if c not in newly]
            reachable[:] = [c for c in reachable if c not in newly]
            path = _bfs_path(agent, gate_target, W, H, walls | hazard_set) or []
            cells = [gap]
            if gap in path:
                gi = path.index(gap)
                blocked = set(walls) | set(occupied) | set(door_cells) | hazard_set | {gate_target}
                if _kname == "ice" and gi >= 1:
                    # extend STRAIGHT in the entry direction so the crossing is one slide
                    ex, ey = gap[0] - path[gi - 1][0], gap[1] - path[gi - 1][1]
                    c = gap
                    while len(cells) < _kn:
                        nxt = (c[0] + ex, c[1] + ey)
                        if not _inb(nxt, W, H) or nxt in blocked:
                            break
                        cells.append(nxt); c = nxt
                    if len(cells) < 2:
                        cells = []          # a 1-cell "slide" is cosmetic — skip ice this seed
                else:
                    for j in range(gi + 1, min(gi + _kn, len(path))):   # mud: any direction
                        c = path[j]
                        if c in blocked:
                            break
                        cells.append(c)
            for c in cells:
                occupied.add(c)
                _klist.append(c)
            spine.update(cells)
            if path:
                spine.update(path)
    teleporters: List[Teleporter] = []
    # ONE load-bearing portal: seal the goal in a pocket whose only entrance is the
    # teleporter (remove it => goal unreachable). In a fully-connected grid a portal
    # is otherwise never necessary, so the rest are spread-apart (cosmetic) shortcuts.
    # skip the portal pocket if a box gate already gates this goal — two gadgets
    # sealing the same target over-constrains it into occasional unsolvability.
    if g.n_teleporters > 0 and not box_gate_placed:
        pk = _carve_teleporter_pocket(agent, gate_target, walls, occupied, W, H,
                                      extra_block=hazard_set | set(boxes))  # boxes block too
        if pk is not None:
            A, B, new_walls = pk
            newly = new_walls - walls
            walls = new_walls
            free[:] = [c for c in free if c not in newly]
            reachable[:] = [c for c in reachable if c not in newly]
            occupied.update({A, B})
            spine.update({A, B})
            pa = _bfs_path(agent, B, W, H, walls | hazard_set)     # approach to the outside portal
            if pa:
                spine.update(pa)
            pe = _bfs_path(A, gate_target, W, H, walls | hazard_set)  # inside portal -> goal
            if pe:
                spine.update(pe)
            teleporters.append(Teleporter(a=A, b=B))

    tp_pool = iter(_spread_order([c for c in reachable if c not in occupied], rng))

    def _take_tp():
        for c in tp_pool:
            if c not in occupied:
                occupied.add(c)
                return c
        return None

    while len(teleporters) < g.n_teleporters:
        a, b = _take_tp(), _take_tp()
        if a is None or b is None:
            break
        teleporters.append(Teleporter(a=a, b=b))

    # --- remaining hazards (decorative, off the safe spine) ---------------- #
    # (the load-bearing DETOUR hazards were already placed above, before the spine;
    #  `hazards` already holds them — scatter only what's left of the budget.)
    hazard_pool = [c for c in free if c not in spine and c not in occupied and c not in hazard_set]
    rng.shuffle(hazard_pool)
    for c in hazard_pool[: max(0, g.n_hazards - len(hazards))]:
        occupied.add(c)
        hazards.append(c)

    # --- remaining boxes (decorative, off spine) --------------------------- #
    box_pool = [c for c in free if c not in spine and c not in occupied and c not in set(hazards)]
    rng.shuffle(box_pool)
    for c in box_pool:
        if len(boxes) >= g.n_boxes:
            break
        occupied.add(c)
        boxes.append(c)

    # --- final Level assembly (parameterised on walls + enemy set so the chase scan
    #     and the guarded-patrol carve can oracle-verify before committing) ---- #
    def _mk2(walls_t, enemy_tuple):
        return Level(
            width=W, height=H, agent_start=agent,
            walls=tuple(sorted(walls_t)), hazards=tuple(hazards), goal=goal,
            keys=tuple(keys), doors=tuple(doors), buttons=tuple(buttons),
            pickups=tuple(pickups), item=item, target=target,
            boxes=tuple(boxes), enemies=enemy_tuple, teleporters=tuple(teleporters),
            ice=tuple(sorted(ice)), mud=tuple(sorted(mud)),
            objective=spec.objective, stages=spec.stages, reward=spec.reward,
            horizon=spec.horizon, seed=spec.seed,
        )

    def _mk(enemy_tuple):
        return _mk2(walls, enemy_tuple)

    # --- enemies ----------------------------------------------------------- #
    enemies: List[Enemy] = []
    if g.enemy_chase and g.n_enemies > 0:
        # a SINGLE homing enemy (capped at 1 so BFS stays tractable), placed by a
        # SELF-VERIFYING scan: compute the no-chaser shortest solution, then try spread
        # candidate spawns and keep the FIRST that stays SOLVABLE *and* whose witness is
        # strictly LONGER (so the chaser genuinely forces a detour ⇒ load-bearing). This
        # works in OPEN layouts (which is why the mock forces template=open for chase);
        # a maze has no detour room, so nothing qualifies and we fall back to the
        # farthest spawn (which the coherence gate then rejects, so it never ships).
        chosen = _pick_loadbearing_chaser(_mk, reachable, occupied, agent, goal, rng)
        if chosen is not None:
            enemies.append(chosen)
            if chosen.start is not None:
                occupied.add(chosen.start)
    else:
        # ONE load-bearing patrol guarding a MEANINGFUL cell. Preferred path: seal a
        # pickup/key (per guard_target) into a 1-gap pocket and pace a WITNESS-TIMED
        # patrol at the gap — self-verified to force a detour (the pocket makes the gap
        # a genuine cut, so the guard is provably load-bearing AND paces in front of the
        # coin/key). Fallback: a timed patrol on the agent→goal midpoint chokepoint.
        if g.n_enemies > 0 and gate_target is not None:
            placed = _place_guarded_patrol(_mk2, agent, goal, g.guard_target, keys,
                                           list(pickups), walls, occupied, hazard_set, W, H, rng)
            if placed is not None:
                new_walls, e = placed
                newly = new_walls - walls
                walls = new_walls
                free[:] = [c for c in free if c not in newly]
                reachable[:] = [c for c in reachable if c not in newly]
                enemies.append(e)
                occupied.update(e.path)
            else:
                sp = _bfs_path(agent, gate_target, W, H, walls | hazard_set)
                if sp and len(sp) >= 3:
                    anchor = _patrol_anchor_cell(g.guard_target, keys, list(pickups), (),
                                                 agent, walls, hazard_set, W, H)
                    e = None
                    if anchor is not None:
                        e = _timed_patrol(agent, anchor, walls, hazard_set, occupied, W, H)
                    if e is None:                              # fallback: midpoint chokepoint
                        e = _timed_patrol(agent, sp[len(sp) // 2], walls, hazard_set, occupied, W, H)
                    if e is not None:
                        enemies.append(e)
                        occupied.update(e.path)
        # decorative back-and-forth patrols (never on the agent's start cell at t=0)
        enemy_pool = [c for c in free if c not in occupied and c != agent]
        rng.shuffle(enemy_pool)
        for c in enemy_pool:
            if len(enemies) >= g.n_enemies:
                break
            path = _patrol_from(c, W, H, walls, occupied, rng)
            if len(path) >= 2 and agent not in path:
                enemies.append(Enemy(path=tuple(path), offset=rng.randint(0, len(path) - 1)))
                occupied.update(path)

    return _mk(tuple(enemies))


# --------------------------------------------------------------------------- #
# door-is-win (OPEN_DOOR): the keyed door IS the destination, no goal tile      #
# --------------------------------------------------------------------------- #
def _materialize_open_door(spec: EnvSpec) -> Level:
    """OPEN_DOOR — opening every keyed door IS the win (no goal tile). A row of nested
    chambers split by walled door-columns: each door is framed in walls (reads as a
    doorway) and its matching key sits in the chamber on the agent's side, so the agent
    must fetch key i to open door i to reach chamber i+1. Load-bearing by construction
    (remove a key ⇒ that door never opens ⇒ OPEN_DOOR unsatisfiable ⇒ UNSOLVABLE); the
    complete oracle is the backstop. Self-verified SOLVABLE here. Deterministic in seed."""
    from ...config import SearchBudget
    from ...oracle.grid_bfs import GridBFSOracle
    from ...oracle.result import OracleStatus
    from .engine import GridEngine

    g = spec.generator
    rng = random.Random(spec.seed)
    n_doors = _clamp(max(1, g.n_keys), 1, 3)
    H = 5
    door_x = [3 + 3 * i for i in range(n_doors)]
    W = door_x[-1] + 3
    agent = (1, 2)
    obj = ObjectiveSpec(ObjectiveType.OPEN_DOOR)

    # try a few seed-driven key-row arrangements; keep the first oracle-SOLVABLE one.
    budget = SearchBudget(max_expansions=100_000, max_depth=200)
    attempts = [tuple(rng.choice((1, 3)) for _ in range(n_doors)) for _ in range(4)]
    attempts.append(tuple(1 for _ in range(n_doors)))          # deterministic fallback
    last = None
    for key_rows in attempts:
        walls = set(_border_walls(W, H))
        for dx in door_x:                                      # walled door-columns
            for y in range(1, H - 1):
                walls.add((dx, y))
            walls.discard((dx, 2))                             # the doorway gap
        doors = tuple(Door(pos=(dx, 2), color=i) for i, dx in enumerate(door_x))
        keys = tuple(Key(pos=(door_x[i] - 1, key_rows[i]), color=i) for i in range(n_doors))
        lv = Level(width=W, height=H, agent_start=agent, walls=tuple(sorted(walls)),
                   keys=keys, doors=doors, objective=obj,
                   reward=spec.reward, horizon=max(spec.horizon, 60 + W * H), seed=spec.seed)
        last = lv
        if GridBFSOracle().solve(GridEngine(lv), budget).status == OracleStatus.SOLVABLE:
            return lv
    return last                                                # certify backstops if none verified


# --------------------------------------------------------------------------- #
# box-onto-plate (BOX_ON_TARGET): win when a box is shoved onto the plate       #
# --------------------------------------------------------------------------- #
def _materialize_box_plate(spec: EnvSpec) -> Level:
    """BOX_ON_TARGET — the win is a box resting on the target PLATE (not a carry, not a
    shove-aside). The plate sits AHEAD of the box's shove line: the agent walks up
    behind the box and pushes it forward onto the plate. Load-bearing by construction
    (make the box immovable ⇒ the plate can never be covered ⇒ UNSOLVABLE); the complete
    oracle backstops. Self-verified SOLVABLE + non-trivial here. Deterministic in seed."""
    from ...config import SearchBudget
    from ...oracle.grid_bfs import GridBFSOracle
    from ...oracle.result import OracleStatus
    from .engine import GridEngine

    rng = random.Random(spec.seed)
    obj = ObjectiveSpec(ObjectiveType.BOX_ON_TARGET)
    budget = SearchBudget(max_expansions=100_000, max_depth=200)

    # a horizontal push corridor (agent left of the box; plate one cell past the box),
    # with a couple of seed-driven distances so layouts vary. H=5, push along row 2.
    dists = [4, 5, 3]
    rng.shuffle(dists)
    last = None
    for bx in dists:
        W = bx + 3                                             # box at bx, plate at bx+1, border at bx+2
        H = 5
        agent = (1, 2)
        box = (bx, 2)
        plate = (bx + 1, 2)
        walls = _border_walls(W, H)
        lv = Level(width=W, height=H, agent_start=agent, walls=tuple(sorted(walls)),
                   boxes=(box,), target=plate, objective=obj,
                   reward=spec.reward, horizon=max(spec.horizon, 60 + W * H), seed=spec.seed)
        last = lv
        res = GridBFSOracle().solve(GridEngine(lv), budget)
        if res.status == OracleStatus.SOLVABLE and res.witness and len(res.witness) >= 3:
            return lv
    return last                                                # certify backstops if none verified


# --------------------------------------------------------------------------- #
# aim-and-shoot ("shooting gallery"): a self-verifying ranged level            #
# --------------------------------------------------------------------------- #
_NAIVE_DIRS = {(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)}


def _reduced(dx: int, dy: int) -> Pos:
    from math import gcd
    g = gcd(abs(dx), abs(dy)) or 1
    return (dx // g, dy // g)


def _hitting_aim(src: Pos, tcell: Pos, walls, W, H, K, oblique: bool):
    """First aim in [-K,K]^2 whose ray from ``src`` hits ``tcell`` first. If
    ``oblique``, restricted to non-naive reduced directions (so the shot genuinely
    needs the deltaX/deltaY channel, not a cardinal/45-degree default)."""
    for ay in range(-K, K + 1):
        for ax in range(-K, K + 1):
            if ax == 0 and ay == 0:
                continue
            if oblique and _reduced(ax, ay) in _NAIVE_DIRS:
                continue
            if _raycast(src, (ax, ay), walls, {tcell}, W, H) == tcell:
                return (ax, ay)
    return None


def _border_walls(W, H) -> Set[Pos]:
    return {(x, y) for x in range(W) for y in range(H)
            if x in (0, W - 1) or y in (0, H - 1)}


def _find_firing(agent, target, walls, lava, W, H, K, strict=True, block=frozenset()):
    """A firing cell F (reachable, dry) with an OBLIQUE line to ``target`` (so the
    shot genuinely uses the deltaX/deltaY channel, not a cardinal default). With
    ``strict`` (switch mode) the target must NOT be hittable from the agent's start
    and F != agent, so the agent must reposition; without it (guard mode) any oblique
    firing cell != agent is fine. ``block`` marks cells still SHUT before the shot (the
    closed door / the live guard on the gap) so F is reachable WHILE THE GATE HOLDS —
    otherwise the turret can land on the far, still-unreachable side. F is always the
    TURRET (fire is gated on it), so F != agent is required. Returns (F, aim) or (None, None)."""
    if strict and _hitting_aim(agent, target, walls, W, H, K, oblique=False) is not None:
        return None, None                           # trivially hittable from start
    reach = _reach(agent, W, H, walls | lava | set(block))
    for c in sorted(reach, key=lambda c: (-_manh(c, agent), c)):
        if c in lava or c == target or c == agent:  # the turret must be distinct (navigate to it)
            continue
        a = _hitting_aim(c, target, walls, W, H, K, oblique=True)
        if a is not None:
            return c, a
    return None, None


def _materialize_ranged(spec: EnvSpec) -> Level:
    """A certified aim-and-shoot level: the agent navigates a room (avoiding lava) to
    a firing spot, aims an OBLIQUE shot to neutralise the gate — a **switch** across a
    lava lane (opens a keyless door) or a **standing guard** on the only corridor —
    then reaches the exit. Every load-bearing invariant is verified here with the
    SHARED ``_raycast`` + BFS, so certify confirms rather than discovers.
    Deterministic in ``spec.seed``."""
    g = spec.generator
    rng = random.Random(spec.seed)
    K = 5
    W = _clamp(g.width, 11, 12)
    H = _clamp(g.height, 9, 11)
    guard_mode = (g.n_switches <= 0 and g.shoot_enemies)
    if guard_mode and g.guard_motion in ("patrol", "chase"):
        return _moving_guard_gallery(spec, g.guard_motion)
    mid = W // 2
    agent = (1, H // 2)
    goal = (W - 2, H // 2)
    reach_goal = ObjectiveSpec(ObjectiveType.REACH_GOAL)

    # exclude the agent's own row so a guard on the divider is never straight-right of
    # the agent (which would let a trivial cardinal FIRE-from-spawn solve it).
    door_rows = [r for r in range(2, H - 2) if r != agent[1]]
    rng.shuffle(door_rows)
    for door_row in door_rows:
        base = _border_walls(W, H)
        for y in range(1, H - 1):                   # divider column
            base.add((mid, y))
        gap = (mid, door_row)                       # the one corridor opening
        base.discard(gap)

        if guard_mode:
            # the GUARD itself is the target: it stands on the only corridor and its
            # contact-lethality blocks the exit until it is shot from across the room.
            walls, lava = set(base), set()
            # the TURRET must be reachable WHILE the guard still blocks the gap (else it
            # lands on the far, sealed-off side), so treat the gap as blocked here.
            F, aim = _find_firing(agent, gap, walls, lava, W, H, K, strict=False, block={gap})
            if F is None:
                continue
            # forbid a naive (cardinal/45deg) aim from the agent's START hitting the
            # guard — the shot must require dialing an oblique aim or repositioning,
            # so it genuinely exercises the deltaX/deltaY channel (not a spawn-fire).
            if any(_raycast(agent, dv, walls, {gap}, W, H) == gap for dv in _NAIVE_DIRS):
                continue
            if goal in _reach(agent, W, H, walls | {gap}):   # guard alive => gap lethal
                continue
            if goal not in _reach(agent, W, H, walls):       # guard gone => connects
                continue
            doors, switches = (), ()
            enemies = (Enemy(path=(gap,), offset=0, kind=EnemyKind.PATROL),)
            stages = ((ObjectiveSpec(ObjectiveType.SHOOT_TARGET, ref=None),), (reach_goal,))
        else:
            # a SWITCH sealed behind a lava lane (walls beside, lava below) — walk-
            # unreachable, hittable only by an oblique shot; it opens the keyless door.
            placed = None
            for sx in range(mid - 2, 2, -1):
                walls = set(base) | {(sx - 1, 1), (sx + 1, 1)}
                S = (sx, 1)
                walls.discard(S)
                lava = {(sx, 2)}
                if S in _reach(agent, W, H, walls | lava):
                    continue                        # must be walk-unreachable
                # the TURRET must be reachable WHILE the door is still shut (block gap)
                F, aim = _find_firing(agent, S, walls, lava, W, H, K, block={gap})
                if F is None:
                    continue
                if goal in _reach(agent, W, H, walls | lava | {gap}):
                    continue                        # door closed must block
                if goal not in _reach(agent, W, H, walls | lava):
                    continue                        # door open must connect
                placed = (walls, lava, S)
                break
            if placed is None:
                continue
            walls, lava, S = placed
            doors = (Door(pos=gap, color=0, switch_controlled=True),)
            switches = (Switch(pos=S, ref=0),)
            enemies = ()
            stages = ((ObjectiveSpec(ObjectiveType.SHOOT_TARGET, ref=0),), (reach_goal,))

        if F == agent or F not in _reach(agent, W, H, walls | lava | {gap}):
            continue                     # distinct TURRET, reachable while the gate holds
        lava = set(lava) | _decor_lava(agent, F, gap, goal, walls, lava, W, H, rng)
        return Level(
            width=W, height=H, agent_start=agent,
            walls=tuple(sorted(walls)), hazards=tuple(sorted(lava)), goal=goal,
            doors=doors, switches=switches, enemies=enemies,
            objective=reach_goal, stages=stages,
            reward=spec.reward, horizon=max(spec.horizon, 120),
            seed=spec.seed, aim_max=K, shoot_enemies=guard_mode, turret=F,
        )
    return _fallback_ranged(spec, W, H, K, guard_mode)


def _decor_lava(agent, F, gap, goal, walls, lava, W, H, rng) -> Set[Pos]:
    """A few extra lava tiles for 'avoid lava' flavour, kept off the agent's route
    (agent->F->gap->goal) so the level stays solvable."""
    spine = set()
    for a, b in ((agent, F), (F, gap), (gap, goal)):
        p = _bfs_path(a, b, W, H, walls | lava)
        if p:
            spine.update(p)
    spine |= {agent, F, gap, goal}
    pool = [(x, y) for y in range(1, H - 1) for x in range(1, W - 1)
            if (x, y) not in walls and (x, y) not in lava and (x, y) not in spine]
    rng.shuffle(pool)
    out = set()
    for c in pool[:2]:
        if goal in _reach(agent, W, H, walls | lava | out | {c}):
            out.add(c)
    return out


def _moving_guard_gallery(spec: EnvSpec, motion: str) -> Level:
    """A MOVING shootable guard the agent must LEAD and shoot (the timed shot-macro),
    then reach the exit. `motion='patrol'` paces a corridor; `motion='chase'` hunts the
    agent. The shot is load-bearing via the SHOOT_TARGET stage (kill the guard). Each
    candidate is verified SOLVABLE by the oracle here so it certifies rather than gets
    discovered. Deterministic in `spec.seed`."""
    from ...config import SearchBudget
    from ...oracle.grid_bfs import GridBFSOracle
    from ...oracle.result import OracleStatus
    from .engine import GridEngine

    rng = random.Random(spec.seed)
    reach = ObjectiveSpec(ObjectiveType.REACH_GOAL)
    stages = ((ObjectiveSpec(ObjectiveType.SHOOT_TARGET, ref=None),), (reach,))
    budget = SearchBudget(max_expansions=200_000, max_depth=250)
    W = rng.choice([9, 10, 11])
    H = rng.choice([7, 7, 9])
    ar = rng.randint(2, H - 3)
    gr = rng.randint(2, H - 3)
    agent, goal = (1, ar), (W - 2, gr)
    walls = tuple(sorted(_border_walls(W, H)))

    if motion == "patrol":                       # pace a column up-and-down (ping-pong)
        cols = list(range(3, W - 2))
        rng.shuffle(cols)
        cands = []
        for col in cols + [W // 2]:
            up = tuple((col, y) for y in range(1, H - 1))
            cands.append(Enemy(path=up + up[-2:0:-1], offset=rng.randint(0, len(up)),
                               kind=EnemyKind.PATROL))
    else:                                        # a chaser homing on the agent
        corners = [(W - 2, 1), (W - 2, H - 2), (W // 2, 1)]
        rng.shuffle(corners)
        cands = [Enemy(start=c, aggro=a, kind=EnemyKind.CHASE)
                 for c in corners for a in (10, 7, 14)]

    last = None
    for e in cands:
        # The agent's START is the turret: it stands there and LEADS a timed shot as the
        # moving guard sweeps into a clear line (fire is gated on the turret, so removing
        # it makes the shot impossible ⇒ the turret is load-bearing).
        lv = Level(width=W, height=H, agent_start=agent, walls=walls, goal=goal,
                   enemies=(e,), shoot_enemies=True,
                   objective=reach, stages=stages, reward=spec.reward,
                   horizon=max(spec.horizon, 160), seed=spec.seed, aim_max=5, turret=agent)
        last = lv
        if GridBFSOracle().solve(GridEngine(lv), budget).status == OracleStatus.SOLVABLE:
            return lv
    return last                                  # certify is the backstop if none verified


def _fallback_ranged(spec, W, H, K, guard_mode) -> Level:
    """A hard-coded, guaranteed-valid switch gallery (used only if the seeded search
    finds no placement — keeps generation total). The switch at (2,1) is hit from the
    TURRET at (4,3) via the oblique aim (-1,-1); the closed door at (5,4) gates the
    exit. Firing is gated on the turret, so the agent must first navigate to it."""
    W, H = 11, 9
    mid = 5
    agent = (1, 4)
    goal = (9, 4)
    walls = _border_walls(W, H)
    for y in range(1, H - 1):
        walls.add((mid, y))
    gap = (mid, 4)
    walls.discard(gap)
    S = (2, 1)
    walls |= {(1, 1), (3, 1)}
    walls.discard(S)
    lava = {(2, 2)}
    reach_goal = ObjectiveSpec(ObjectiveType.REACH_GOAL)
    doors = (Door(pos=gap, color=0, switch_controlled=True),)
    switches = (Switch(pos=S, ref=0),)
    stages = ((ObjectiveSpec(ObjectiveType.SHOOT_TARGET, ref=0),), (reach_goal,))
    # turret with an oblique LOS to the switch (verified with the shared _raycast)
    turret = next((c for c in ((4, 3), (3, 3), (4, 2))
                   if _raycast(c, _reduced(S[0] - c[0], S[1] - c[1]), walls, {S}, W, H) == S
                   and c in _reach(agent, W, H, walls | lava)), (4, 3))
    return Level(
        width=W, height=H, agent_start=agent, walls=tuple(sorted(walls)),
        hazards=tuple(sorted(lava)), goal=goal, doors=doors, switches=switches,
        objective=reach_goal, stages=stages, reward=spec.reward,
        horizon=max(spec.horizon, 120), seed=spec.seed, aim_max=K, shoot_enemies=False,
        turret=turret,
    )


def _corridor_patrol(X, blockers, W, H):
    """The longest straight free run (>=3 cells) through ``X`` as a ping-pong cycle,
    or None. ``blockers`` = cells the patrol can't stand on. A real guard pacing a
    corridor in 2 directions — not a 2-cell wiggle."""
    best = None
    for d in ((1, 0), (0, 1)):
        cells = {X}
        for sgn in (1, -1):
            c = X
            while True:
                n = (c[0] + sgn * d[0], c[1] + sgn * d[1])
                if not _inb(n, W, H) or n in blockers:
                    break
                cells.add(n)
                c = n
        line = sorted(cells)                       # ordered along the axis
        if len(line) >= 3 and (best is None or len(line) > len(best)):
            best = line
    if best is None:
        return None
    return best + best[-2:0:-1]                    # forward then back (ping-pong)


def _carve_pocket(agent, M, walls, occupied, hazard_set, W, H):
    """Seal the meaningful cell ``M`` into a pocket whose ONLY entrance is a single free
    neighbour ``gap`` — walling M's other free neighbours (never an occupied/hazard cell)
    and verifying agent/M/gap and every occupied cell stay reachable. Returns
    ``(gap, new_walls)`` or None. The gap becomes a genuine 1-wide cut in front of M, so
    a patrol pacing it is provably load-bearing (and paces adjacent M)."""
    walls = set(walls)
    xb = set(hazard_set)
    nbrs = [n for n in _neighbors(M, W, H) if n not in walls and n not in xb]
    if len(nbrs) < 2:
        return None                                    # no room to seal (M in a corridor already)
    protect = set(occupied) | {agent, M}
    for gap in nbrs:
        wall_off = [n for n in nbrs if n != gap and n not in protect]
        if not wall_off:
            continue
        new_walls = walls | set(wall_off)
        reach = _reach(agent, W, H, new_walls | xb)
        if M in reach and gap in reach and (protect | {gap}) <= reach:
            return gap, new_walls
    return None


def _place_guarded_patrol(mk2, agent, goal, pref, keys, pickups, walls, occupied,
                          hazard_set, W, H, rng):
    """Self-verifying guarded patrol. Seals a pickup/key (in ``pref`` order) into a
    pocket, then paces a WITNESS-TIMED corridor patrol at the gap and oracle-checks that
    it lengthens the optimal solution (load-bearing). ``mk2(walls, enemies)`` builds the
    candidate Level. Returns ``(new_walls, Enemy)`` or None (⇒ caller uses the midpoint
    fallback). Deterministic given the seed."""
    from ...config import SearchBudget
    from ...oracle.grid_bfs import GridBFSOracle
    from ...oracle.result import OracleStatus

    kp = [k.pos for k in keys]
    targets = {"key": kp + pickups, "coin": pickups + kp}.get(pref, pickups + kp)
    targets = sorted(dict.fromkeys(targets), key=lambda m: _manh(m, agent))[:3]
    if not targets:
        return None
    budget = SearchBudget(max_expansions=100_000, max_depth=250)
    for M in targets:
        pocket = _carve_pocket(agent, M, walls, occupied - {M}, hazard_set, W, H)
        if pocket is None:
            continue
        gap, new_walls = pocket
        base = GridBFSOracle().solve(_engine(mk2(new_walls, ())), budget)
        if base.status != OracleStatus.SOLVABLE or not base.witness:
            continue
        # first tick the base-optimal witness steps onto the gap (its natural arrival)
        eng = _engine(mk2(new_walls, ()))
        arr = {eng.agent: eng.t}
        for a in base.witness:
            eng.step(a)
            arr.setdefault(eng.agent, eng.t)
        if gap not in arr:
            continue
        path = _corridor_patrol(gap, set(new_walls) | set(hazard_set), W, H)
        if path is None or agent in path:
            continue
        idx = path.index(gap)
        for doff in (0, 1, -1, 2):                     # nudge the phase so it blocks arrival
            e = Enemy(path=tuple(path), offset=(idx - arr[gap] - doff) % len(path),
                      kind=EnemyKind.PATROL)
            res = GridBFSOracle().solve(_engine(mk2(new_walls, (e,))), budget)
            if res.status == OracleStatus.SOLVABLE and res.witness and len(res.witness) > len(base.witness):
                return new_walls, e
    return None


def _engine(level):
    from .engine import GridEngine
    return GridEngine(level)


def _pick_loadbearing_chaser(mk, reachable, occupied, agent, goal, rng):
    """Self-verifying chaser placement (see the call site). ``mk(enemies)`` builds the
    candidate Level. Returns a load-bearing ``Enemy`` (SOLVABLE with the chaser, and its
    optimal solution strictly longer than the no-chaser optimum) or, if none qualifies,
    the farthest-spawn chaser (which the coherence gate then rejects if cosmetic)."""
    from ...config import SearchBudget
    from ...oracle.grid_bfs import GridBFSOracle
    from ...oracle.result import OracleStatus
    from .engine import GridEngine

    budget = SearchBudget(max_expansions=60_000, max_depth=200)
    base = GridBFSOracle().solve(GridEngine(mk(())), budget)
    base_len = len(base.witness) if base.status == OracleStatus.SOLVABLE and base.witness else None

    cands = [c for c in reachable
             if c not in occupied and c != agent and c != goal and _manh(c, agent) >= 3]
    for c in _spread_order(cands, rng)[:12]:                   # bounded, spread sample
        trial = Enemy(kind=EnemyKind.CHASE, start=c, aggro=5)
        res = GridBFSOracle().solve(GridEngine(mk((trial,))), budget)
        if (res.status == OracleStatus.SOLVABLE and res.witness
                and base_len is not None and len(res.witness) > base_len):
            return trial                                       # load-bearing: forces a detour
    for c in reachable:                                        # fallback: farthest spawn
        if c not in occupied and c != agent and c != goal:
            return Enemy(kind=EnemyKind.CHASE, start=c, aggro=5)
    return None


def _patrol_anchor_cell(pref, keys, pickups, doors, agent, walls, hazard_set, W, H):
    """Pick a MEANINGFUL cell (a key / pickup / door, in a preference order set by the
    ``guard_target`` intent) that the agent has a real route to, and return the path
    cell just before it — the chokepoint to pace so the guard stands in front of real
    content. None => no meaningful cell on a route, use the geometric midpoint."""
    kp = [k.pos for k in keys]
    dp = [d.pos for d in doors if not d.button_controlled]
    groups = {
        "coin": [pickups, kp, dp],
        "key": [kp, pickups, dp],
        "door": [dp, kp, pickups],
    }.get(pref, [pickups, kp, dp])                             # auto: pickups, then keys, then doors
    for group in groups:
        for M in sorted(group, key=lambda m: _manh(m, agent)):  # nearest first (visited earliest)
            path = _bfs_path(agent, M, W, H, walls | set(hazard_set))
            if path and len(path) >= 3:
                return path[-2]                                # adjacent M, on the approach
    return None


def _timed_patrol(agent, X, walls, hazards, occupied, W, H):
    """A corridor patrol pacing through spine chokepoint ``X``, timed (via ``offset``)
    to occupy ``X`` when the agent would naturally arrive — so it forces a wait/detour
    instead of being walked past. Returns an ``Enemy`` or None."""
    da = _bfs_dist(agent, W, H, walls | set(hazards))
    if X not in da:
        return None
    tX = da[X]
    blockers = set(walls) | set(hazards) | (set(occupied) - {X})
    path = _corridor_patrol(X, blockers, W, H)
    if path is None or agent in path:
        return None
    offset = (path.index(X) - tX) % len(path)
    return Enemy(path=tuple(path), offset=offset)


def _patrol_from(start: Pos, W, H, walls, occupied, rng) -> List[Pos]:
    """Build a short back-and-forth patrol along free cells."""
    path = [start]
    cur = start
    for _ in range(rng.randint(1, 3)):
        opts = [n for n in _neighbors(cur, W, H)
                if n not in walls and n not in occupied and n not in path]
        if not opts:
            break
        cur = rng.choice(opts)
        path.append(cur)
    # append the reverse (excluding endpoints) to make a ping-pong cycle
    if len(path) >= 2:
        path = path + path[-2:0:-1]
    return path

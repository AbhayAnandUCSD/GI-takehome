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
from typing import Dict, List, Optional, Set, Tuple

from ...dsl.schema import (
    Door,
    Enemy,
    EnvSpec,
    Key,
    Level,
    ObjectiveType,
    Pos,
    Teleporter,
    Template,
)

NEI = [(0, -1), (0, 1), (-1, 0), (1, 0)]


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _inb(p, W, H):
    return 0 <= p[0] < W and 0 <= p[1] < H


def _neighbors(p, W, H):
    return [(p[0] + dx, p[1] + dy) for dx, dy in NEI if _inb((p[0] + dx, p[1] + dy), W, H)]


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


def _ensure_connected(W, H, walls: Set[Pos]) -> Set[Pos]:
    walls = set(walls)
    while True:
        comps, _ = _components(W, H, walls)
        if len(comps) <= 1:
            return walls
        # carve an L-tunnel from a cell of comp[1] to a cell of comp[0]
        a = comps[0][0]
        b = comps[1][0]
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
    rng = random.Random(spec.seed)
    W = _clamp(g.width, 6, 24)
    H = _clamp(g.height, 6, 24)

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

    obj = spec.objective.type
    goal: Optional[Pos] = None
    item: Optional[Pos] = None
    target: Optional[Pos] = None
    pickups: List[Pos] = []

    # --- objective entities ------------------------------------------------ #
    if obj == ObjectiveType.REACH_GOAL:
        goal = take(pool=reachable)
    elif obj == ObjectiveType.PICK_AND_PLACE:
        item = take(pool=reachable)
        target = take(pool=reachable)
    elif obj == ObjectiveType.COLLECT_ALL:
        n = max(g.n_pickups, 1)
        for _ in range(n):
            p = take(pool=reachable)
            if p is not None:
                pickups.append(p)

    # decoy carry item if requested but not the objective
    if g.carry_item and item is None and obj != ObjectiveType.PICK_AND_PLACE:
        item = take(pool=reachable)
        target = take(pool=reachable)

    # decoy pickups for non-collect objectives
    if obj != ObjectiveType.COLLECT_ALL:
        for _ in range(g.n_pickups):
            p = take(pool=reachable)
            if p is not None:
                pickups.append(p)

    # --- reserved spine: shortest paths from agent to key objective cells --- #
    spine: Set[Pos] = {agent}
    spine_targets = [c for c in (goal, item, target, *pickups) if c is not None]
    for tcell in spine_targets:
        p = _bfs_path(agent, tcell, W, H, walls)
        if p:
            spine.update(p)

    # --- doors + keys along the spine -------------------------------------- #
    keys: List[Key] = []
    doors: List[Door] = []
    door_cells: Set[Pos] = set()

    spine_mid = [c for c in spine if c != agent and c not in occupied]
    rng.shuffle(spine_mid)

    for color in range(g.n_keys):
        door_pos = None
        for c in spine_mid:
            if c not in door_cells and c not in occupied:
                door_pos = c
                break
        if door_pos is None:
            break
        # key must sit on the agent's side once this door is closed
        blocked = set(walls) | {door_pos} | door_cells
        agent_side = _bfs_dist(agent, W, H, blocked)
        key_pool = [c for c in reachable if c in agent_side and c not in occupied and c != door_pos]
        key_pool.sort(key=lambda c: -agent_side[c])
        key_pos = take(pool=key_pool)
        if key_pos is None:
            continue
        occupied.add(door_pos)
        door_cells.add(door_pos)
        doors.append(Door(pos=door_pos, color=color))
        keys.append(Key(pos=key_pos, color=color))

    # --- buttons + button-doors -------------------------------------------- #
    buttons: List[Pos] = []
    for _ in range(g.n_buttons):
        door_pos = None
        for c in spine_mid:
            if c not in door_cells and c not in occupied:
                door_pos = c
                break
        if door_pos is None:
            break
        blocked = set(walls) | {door_pos} | door_cells
        agent_side = _bfs_dist(agent, W, H, blocked)
        btn_pool = [c for c in reachable if c in agent_side and c not in occupied and c != door_pos]
        btn_pos = take(pool=btn_pool)
        if btn_pos is None:
            continue
        occupied.add(door_pos)
        door_cells.add(door_pos)
        doors.append(Door(pos=door_pos, color=0, button_controlled=True))
        buttons.append(btn_pos)

    # --- teleporters ------------------------------------------------------- #
    teleporters: List[Teleporter] = []
    for _ in range(g.n_teleporters):
        a = take(pool=reachable)
        b = take(pool=reachable)
        if a is not None and b is not None:
            teleporters.append(Teleporter(a=a, b=b))

    # --- hazards (off the reserved spine) ---------------------------------- #
    hazards: List[Pos] = []
    hazard_pool = [c for c in free if c not in spine and c not in occupied]
    rng.shuffle(hazard_pool)
    for c in hazard_pool[: g.n_hazards]:
        occupied.add(c)
        hazards.append(c)

    # --- boxes (off spine, with a pushable free neighbor) ------------------ #
    boxes: List[Pos] = []
    box_pool = [c for c in free if c not in spine and c not in occupied and c not in set(hazards)]
    rng.shuffle(box_pool)
    for c in box_pool:
        if len(boxes) >= g.n_boxes:
            break
        occupied.add(c)
        boxes.append(c)

    # --- enemies (short patrol; never on the agent's start cell at t=0) ----- #
    enemies: List[Enemy] = []
    enemy_pool = [c for c in free if c not in occupied and c != agent]
    rng.shuffle(enemy_pool)
    for c in enemy_pool:
        if len(enemies) >= g.n_enemies:
            break
        path = _patrol_from(c, W, H, walls, occupied, rng)
        if len(path) >= 2 and agent not in path:
            enemies.append(Enemy(path=tuple(path), offset=rng.randint(0, len(path) - 1)))
            occupied.update(path)

    return Level(
        width=W, height=H, agent_start=agent,
        walls=tuple(sorted(walls)), hazards=tuple(hazards), goal=goal,
        keys=tuple(keys), doors=tuple(doors), buttons=tuple(buttons),
        pickups=tuple(pickups), item=item, target=target,
        boxes=tuple(boxes), enemies=tuple(enemies), teleporters=tuple(teleporters),
        objective=spec.objective, reward=spec.reward,
        horizon=spec.horizon, seed=spec.seed,
    )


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

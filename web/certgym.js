/* certgym.js — a faithful, dependency-free browser port of the certgym harness.
 *
 * This is the same pipeline as the Python repo, reimplemented for the browser so
 * the whole loop runs client-side with zero backend:
 *
 *   text command
 *     -> mockSpec         keyword parse -> a structured EnvSpec (the DSL "intent")
 *     -> materialize      deterministic procedural layout -> a concrete Level
 *     -> certify          the 6-stage fail-fast gate (oracle proof at its centre)
 *     -> GridEngine       the tile world the agent/oracle actually run
 *     -> GridBFSOracle    a COMPLETE breadth-first search: proves SOLVABLE/UNSOLVABLE
 *     -> GreedyPolicy     an oracle-independent reactive agent (the "weak player")
 *     -> renderFrame      semantic-icon raster (lava looks like lava)
 *
 * Ported from certgym/{dsl,engine/grid,oracle,checks,generation,agent}. The RNG is
 * a self-contained seedable PRNG (internal determinism: same prompt+seed => same
 * world in-browser), not a byte-match of CPython's Mersenne Twister.
 */
(function () {
  "use strict";

  // ─────────────────────────────────────────────────────────────────────────
  // vocabulary (the "fence")
  // ─────────────────────────────────────────────────────────────────────────
  const OBJ = {
    REACH_GOAL: "reach_goal",
    COLLECT_ALL: "collect_all",
    PICK_AND_PLACE: "pick_and_place",
    COLLECT_KEY: "collect_key",
    PRESS_BUTTON: "press_button",
    SHOOT_TARGET: "shoot_target",
  };
  const TPL = { OPEN: "open", MAZE: "maze", ROOMS: "rooms", CORRIDORS: "corridors" };
  const ACTIONS = ["up", "down", "left", "right", "wait"];         // grid verbs
  // aim-and-shoot (mouse-delta channel) verbs — only a RANGED level advertises them.
  const AIM_VERBS = ["aim_left", "aim_right", "aim_up", "aim_down"];  // FREE (no time cost)
  const RANGED_VERBS = AIM_VERBS.concat(["fire"]);
  const AIM0 = [1, 0];                                             // default aim (+x)
  const DELTA = { up: [0, -1], down: [0, 1], left: [-1, 0], right: [1, 0], wait: [0, 0] };

  const BUDGET = { max_expansions: 80000, max_depth: 500 };
  const MIN_SOLUTION_LEN = 3;

  // ─────────────────────────────────────────────────────────────────────────
  // seedable RNG — internal determinism (Python parity is not required here)
  // ─────────────────────────────────────────────────────────────────────────
  function fnv1a(str) {
    let h = 0x811c9dc5 >>> 0;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 0x01000193) >>> 0;
    }
    return h >>> 0;
  }
  function mulberry32(a) {
    return function () {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  class RNG {
    constructor(seed) { this._r = mulberry32((seed >>> 0) || 1); }
    random() { return this._r(); }
    randint(a, b) { return a + Math.floor(this.random() * (b - a + 1)); } // inclusive
    uniform(a, b) { return a + this.random() * (b - a); }
    choice(arr) { return arr[Math.floor(this.random() * arr.length)]; }
    shuffle(arr) {
      for (let i = arr.length - 1; i > 0; i--) {
        const j = Math.floor(this.random() * (i + 1));
        const t = arr[i]; arr[i] = arr[j]; arr[j] = t;
      }
      return arr;
    }
  }
  function stableSeed(command, seed) {
    return (fnv1a(command.toLowerCase()) ^ (Math.imul(seed, 2654435761) >>> 0)) >>> 0;
  }

  // pos helpers ───────────────────────────────────────────────────────────
  const K = (p) => p[0] + "," + p[1];
  const manh = (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]);
  const NEI = [[0, -1], [0, 1], [-1, 0], [1, 0]];
  const inb = (p, W, H) => p[0] >= 0 && p[0] < W && p[1] >= 0 && p[1] < H;
  const has = (text, ...words) => words.some((w) => text.indexOf(w) !== -1);
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  // Shared Bresenham ray primitive (aim-and-shoot). Marches from `start` in integer
  // direction `aim` (reduced by gcd); returns the FIRST cell (as [x,y]) in `targets`
  // (a Set of "x,y" keys) reached before any wall / the border, else null. Blocked
  // ONLY by walls (hazards/floors are transparent — a shot crosses a lava lane).
  // Used by BOTH the engine's FIRE and the generator's placement check, so
  // prediction and replay cannot diverge.
  function raycast(start, aim, walls, targets, W, H) {
    let [dx, dy] = aim;
    if (dx === 0 && dy === 0) return null;
    const g = gcd(Math.abs(dx), Math.abs(dy)) || 1;
    const rx = dx / g, ry = dy / g;
    const n = W + H + 2;
    let x = start[0], y = start[1];
    const x1 = start[0] + rx * n, y1 = start[1] + ry * n;
    const adx = Math.abs(x1 - x), ady = Math.abs(y1 - y);
    const sx = x < x1 ? 1 : -1, sy = y < y1 ? 1 : -1; let err = adx - ady;
    let first = true;
    for (;;) {
      if (!first) {
        if (!inb([x, y], W, H)) return null;
        const k = x + "," + y;
        if (walls.has(k)) return null;
        if (targets.has(k)) return [x, y];
      }
      first = false;
      if (x === x1 && y === y1) return null;
      const e2 = 2 * err;
      if (e2 > -ady) { err -= ady; x += sx; }
      if (e2 < adx) { err += adx; y += sy; }
    }
  }

  // ── mouse -> aim (the mouse-delta channel, human side) ───────────────────
  // These live HERE, not in the page, so selfcheck.mjs can prove them against the real
  // engine. They are pure: no DOM, no engine state.

  // Float tile coords under the cursor -> the integer aim the engine can actually hold.
  // Measured from the agent's CENTRE, then scaled so max(|ax|,|ay|) === aimMax. That puts
  // every aim on the square ring of radius aimMax — exactly the set of directions the ±1
  // dial can express, at the finest angular resolution available — and makes [0,0]
  // unreachable (raycast rejects it). Returns null in the dead-zone (cursor on the agent)
  // so the caller simply keeps its current aim.
  function aimFromDelta(agent, cell, aimMax) {
    const k = Math.max(1, aimMax | 0);
    const vx = cell[0] - (agent[0] + 0.5);
    const vy = cell[1] - (agent[1] + 0.5);
    const m = Math.max(Math.abs(vx), Math.abs(vy));
    if (!(m > 1e-9)) return null;
    const s = k / m;
    const cl = (v) => Math.max(-k, Math.min(k, Math.round(v)));
    const ax = cl(vx * s), ay = cl(vy * s);
    if (ax === 0 && ay === 0) return null;
    return [ax, ay];
  }

  // cur aim -> target aim as a list of FREE aim_* verbs. Computed ARITHMETICALLY from
  // target-cur — never by looping until eng.aim matches, which would spin forever if the
  // target sat outside _nudgeAim's clamp. Bounded by construction: <= 4*aimMax verbs.
  function aimVerbsTo(cur, target, aimMax) {
    const k = Math.max(1, aimMax | 0);
    const cl = (v) => Math.max(-k, Math.min(k, v | 0));
    const dx = cl(target[0]) - cur[0], dy = cl(target[1]) - cur[1];
    const out = [];
    for (let i = 0; i < Math.abs(dx); i++) out.push(dx > 0 ? "aim_right" : "aim_left");
    for (let i = 0; i < Math.abs(dy); i++) out.push(dy > 0 ? "aim_down" : "aim_up");
    return out;
  }

  // ─────────────────────────────────────────────────────────────────────────
  // 1. mockSpec — keyword parse -> EnvSpec  (generation/mock.py)
  // ─────────────────────────────────────────────────────────────────────────
  function mockSpec(command, seed) {
    seed = seed | 0;
    const text = command.toLowerCase();
    const rng = new RNG(stableSeed(command, seed));

    let template = TPL.OPEN;
    if (has(text, "maze")) template = TPL.MAZE;
    else if (has(text, "room")) template = TPL.ROOMS;
    else if (has(text, "corridor", "hall")) template = TPL.CORRIDORS;

    let objective;
    if (has(text, "carry", "deliver", "bring", "place", "pick-and-place", "pick and place", " can"))
      objective = OBJ.PICK_AND_PLACE;
    else if (has(text, "collect", "gather", "all the", "coins", "gems", "pickups", "every"))
      objective = OBJ.COLLECT_ALL;
    else objective = OBJ.REACH_GOAL;

    // aim-and-shoot (mouse-delta channel): a shooting command routes to the dedicated
    // ranged generator. "switch"/"guard" here is the SHOT TARGET, so it pre-empts the
    // button/enemy branches below.
    const is_shoot = has(text, "shoot", "shot", "fire at", "fire a", "gun ", "gun down",
      "laser", "blast", "snipe", "aim at", "aim and", "ranged");
    const shoot_enemies = is_shoot &&
      has(text, "guard", "sentry", "turret", "monster", "enemy", "drone", "robot", "chaser", "hunter", "pursuer") &&
      text.indexOf("switch") === -1;
    let n_switches = is_shoot && !shoot_enemies ? 1 : 0;
    let guard_motion = "still";
    if (shoot_enemies) {
      if (has(text, "chase", "chasing", "hunt", "hunting", "following", "homing", "chaser", "pursuing")) guard_motion = "chase";
      else if (has(text, "patrol", "patrolling", "moving", "pacing", "roaming", "wandering", "marching")) guard_motion = "patrol";
    }

    let n_keys = has(text, "key", "lock", "door", "fetch") ? rng.randint(1, 2) : 0;
    let n_buttons = has(text, "button", "switch", "lever", "plate") ? 1 : 0;
    let n_hazards = has(text, "hazard", "lava", "trap", "spike", "danger", "fire") ? rng.randint(3, 6) : 0;
    let n_boxes = has(text, "push", "sokoban", "crate", "block", "box") ? rng.randint(1, 2) : 0;
    let n_enemies = has(text, "enemy", "enemies", "guard", "monster", "patrol") ? rng.randint(1, 2) : 0;
    let n_teleporters = has(text, "teleport", "portal", "warp") ? 1 : 0;
    let n_ice = has(text, "ice", "icy", "slippery", "frozen", "slick", "slide") ? rng.randint(2, 4) : 0;
    let n_mud = has(text, "mud", "muddy", "swamp", "bog", "sludge", "marsh") ? rng.randint(2, 3) : 0;

    const enemy_chase = has(text, "chase", "hunt", "pursue", "seek", "hunter", "chaser", "stalk", "homing");
    if (enemy_chase) n_enemies = 1;

    let n_pickups;
    if (objective === OBJ.COLLECT_ALL) n_pickups = rng.randint(3, 6);
    else if (has(text, "coin", "gem", "pickup")) n_pickups = rng.randint(2, 4);
    else n_pickups = 0;

    let carry_item = objective === OBJ.PICK_AND_PLACE;

    // staged quest ("<gate> then reach the exit")
    let stages = [];
    if (has(text, " then", "after ", "first ", "quest", "step", "finally", "once you")) {
      let first;
      if (is_shoot) { first = { type: OBJ.SHOOT_TARGET, count: null, ref: shoot_enemies ? null : 0 }; }
      else if (objective === OBJ.PICK_AND_PLACE) { first = { type: OBJ.PICK_AND_PLACE, count: null, ref: null }; carry_item = true; }
      else if (objective === OBJ.COLLECT_ALL || n_pickups > 0) { first = { type: OBJ.COLLECT_ALL, count: null, ref: null }; n_pickups = Math.max(n_pickups, 3); }
      else if (n_buttons > 0 || has(text, "button", "switch", "lever", "plate")) { first = { type: OBJ.PRESS_BUTTON, count: null, ref: null }; n_buttons = Math.max(n_buttons, 1); }
      else if (n_keys > 0 || has(text, "key", "lock", "door")) { first = { type: OBJ.COLLECT_KEY, count: null, ref: 0 }; n_keys = Math.max(n_keys, 1); }
      else { first = { type: OBJ.COLLECT_ALL, count: null, ref: null }; n_pickups = Math.max(n_pickups, 3); }
      stages = [[first], [{ type: OBJ.REACH_GOAL, count: null, ref: null }]];
      objective = OBJ.REACH_GOAL;
    }

    // difficulty tier: one lever -> size + hazard clutter
    let difficulty;
    if (has(text, "brutal", "insane", "nightmare", "extreme", "punishing", "hardcore")) difficulty = "brutal";
    else if (has(text, "hard", "tough", "difficult", "challenging", "gauntlet")) difficulty = "hard";
    else if (has(text, "easy", "simple", "gentle", "beginner", "trivial", "cozy")) difficulty = "easy";
    else difficulty = "medium";
    const diff_base = { easy: 8, medium: 12, hard: 16, brutal: 20 }[difficulty];
    const diff_haz = { easy: 0, medium: 0, hard: 3, brutal: 6 }[difficulty];
    const diff_pick = { easy: 0, medium: 0, hard: 2, brutal: 3 }[difficulty];
    n_hazards = Math.min(12, n_hazards + diff_haz);
    n_pickups = Math.min(8, n_pickups + diff_pick);

    let base = diff_base;
    if (has(text, "big", "large", "huge", "sprawling")) base = Math.min(22, base + 4);
    else if (has(text, "small", "tiny", "compact")) base = Math.max(7, base - 3);
    let width = Math.min(24, base + rng.randint(0, 4));
    let height = Math.min(24, base - 2 + rng.randint(0, 4));
    if (enemy_chase) { width = Math.min(width, 12); height = Math.min(height, 12); }
    const n_rooms = template === TPL.ROOMS ? rng.randint(3, 5) : 1;
    const horizon = 60 + width * height;

    const wall_density = template === TPL.OPEN ? Math.round(rng.uniform(0.08, 0.2) * 100) / 100 : 0.0;

    return {
      substrate: "grid",
      objective: { type: objective, count: null, ref: null },
      generator: {
        template, width, height, wall_density, n_rooms, n_hazards, n_keys,
        n_buttons, n_pickups, n_boxes, n_enemies, n_teleporters, carry_item, enemy_chase,
        n_ice, n_mud, n_switches, shoot_enemies, guard_motion,
      },
      reward: { sparse_goal_value: 1.0, hazard_penalty: -1.0, step_penalty: -0.01, progress_weight: 0.1 },
      horizon, seed, command, stages,
      difficulty,
    };
  }

  // ─────────────────────────────────────────────────────────────────────────
  // 2. materialize — EnvSpec -> concrete Level  (engine/grid/generators.py)
  // ─────────────────────────────────────────────────────────────────────────
  function components(W, H, walls) {
    const compId = new Map();
    const comps = [];
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const p = [x, y], k = K(p);
      if (walls.has(k) || compId.has(k)) continue;
      const idx = comps.length, comp = [], stack = [p];
      compId.set(k, idx);
      while (stack.length) {
        const c = stack.pop(); comp.push(c);
        for (const [dx, dy] of NEI) {
          const n = [c[0] + dx, c[1] + dy];
          if (!inb(n, W, H)) continue;
          const nk = K(n);
          if (!walls.has(nk) && !compId.has(nk)) { compId.set(nk, idx); stack.push(n); }
        }
      }
      comps.push(comp);
    }
    return comps;
  }
  function ensureConnected(W, H, walls) {
    walls = new Set(walls);
    for (;;) {
      const comps = components(W, H, walls);
      if (comps.length <= 1) return walls;
      const a = comps[0][0], b = comps[1][0];
      let x = b[0], y = b[1];
      while (x !== a[0] || y !== a[1]) {
        if (x < a[0]) x++;
        else if (x > a[0]) x--;
        else if (y < a[1]) y++;
        else if (y > a[1]) y--;
        walls.delete(x + "," + y);
      }
    }
  }
  function bfsDist(src, W, H, blocked) {
    const dist = new Map([[K(src), 0]]);
    const q = [src]; let head = 0;
    while (head < q.length) {
      const c = q[head++];
      for (const [dx, dy] of NEI) {
        const n = [c[0] + dx, c[1] + dy];
        if (!inb(n, W, H)) continue;
        const nk = K(n);
        if (blocked.has(nk) || dist.has(nk)) continue;
        dist.set(nk, dist.get(K(c)) + 1); q.push(n);
      }
    }
    return dist;
  }
  function bfsPath(src, dst, W, H, blocked) {
    if (K(src) === K(dst)) return [src];
    const prev = new Map([[K(src), null]]);
    const q = [src]; let head = 0;
    while (head < q.length) {
      const c = q[head++];
      for (const [dx, dy] of NEI) {
        const n = [c[0] + dx, c[1] + dy];
        if (!inb(n, W, H)) continue;
        const nk = K(n);
        if (blocked.has(nk) || prev.has(nk)) continue;
        prev.set(nk, c);
        if (nk === K(dst)) {
          const path = [n];
          while (prev.get(K(path[path.length - 1])) !== null) path.push(prev.get(K(path[path.length - 1])));
          return path.reverse();
        }
        q.push(n);
      }
    }
    return null;
  }
  function spreadOrder(cells, rng) {
    const pool = cells.slice();
    if (!pool.length) return [];
    rng.shuffle(pool);
    const out = [pool.shift()];
    while (pool.length) {
      let bi = 0, bd = -1;
      for (let i = 0; i < pool.length; i++) {
        let d = Infinity;
        for (const o of out) d = Math.min(d, manh(pool[i], o));
        if (d > bd) { bd = d; bi = i; }
      }
      out.push(pool.splice(bi, 1)[0]);
    }
    return out;
  }
  function templateWalls(template, W, H, density, n_rooms, rng) {
    const walls = new Set();
    if (template === TPL.MAZE) return mazeWalls(W, H, rng);
    if (template === TPL.ROOMS) return roomsWalls(W, H, n_rooms, rng);
    if (template === TPL.CORRIDORS) {
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (x % 2 === 1 && y % 2 === 1) walls.add(x + "," + y);
      return walls;
    }
    for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) if (rng.random() < density) walls.add(x + "," + y);
    return walls;
  }
  function mazeWalls(W, H, rng) {
    const walls = new Set();
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) walls.add(x + "," + y);
    const start = [0, 0]; walls.delete("0,0");
    const visited = new Set(["0,0"]); const stack = [start];
    while (stack.length) {
      const c = stack[stack.length - 1];
      const opts = [];
      for (const [dx, dy] of [[2, 0], [-2, 0], [0, 2], [0, -2]]) {
        const n = [c[0] + dx, c[1] + dy];
        if (inb(n, W, H) && !visited.has(K(n))) opts.push(n);
      }
      if (opts.length) {
        const n = rng.choice(opts);
        const between = [(c[0] + n[0]) >> 1, (c[1] + n[1]) >> 1];
        walls.delete(K(between)); walls.delete(K(n)); visited.add(K(n)); stack.push(n);
      } else stack.pop();
    }
    return walls;
  }
  function roomsWalls(W, H, n_rooms, rng) {
    const walls = new Set();
    const n_v = Math.max(0, ((n_rooms - 1) >> 1) + ((n_rooms - 1) % 2));
    const n_h = Math.max(0, (n_rooms - 1) >> 1);
    for (let i = 0; i < n_v; i++) {
      const c = rng.randint(1, W - 2), gap = rng.randint(0, H - 1);
      for (let y = 0; y < H; y++) if (y !== gap) walls.add(c + "," + y);
    }
    for (let i = 0; i < n_h; i++) {
      const r = rng.randint(1, H - 2), gap = rng.randint(0, W - 1);
      for (let x = 0; x < W; x++) if (x !== gap) walls.add(x + "," + r);
    }
    return walls;
  }

  function materialize(spec) {
    const g = spec.generator;
    // aim-and-shoot levels use a dedicated, self-verifying constructor.
    if (g.n_switches > 0 || g.shoot_enemies) return materializeRanged(spec);
    const rng = new RNG(spec.seed | 0);
    const hi = g.enemy_chase ? 12 : 24;
    // Raise the size FLOOR with the gadget count so load-bearing gadgets (incl. the
    // ice/mud floor gate) have room; never the ceiling. Simple envs stay small.
    const n_gadgets = (!!g.n_keys + !!g.n_boxes + !!g.n_hazards + !!g.n_teleporters
      + !!g.n_buttons + !!g.n_ice + !!g.n_mud);
    const lo = Math.min(hi, 6 + 3 * n_gadgets);
    const W = clamp(g.width, lo, hi);
    const H = clamp(g.height, lo, hi);

    let walls = templateWalls(g.template, W, H, g.wall_density, g.n_rooms, rng);
    walls = ensureConnected(W, H, walls);
    const free = [];
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (!walls.has(x + "," + y)) free.push([x, y]);
    rng.shuffle(free);

    const occupied = new Set();
    function take(pred, pool) {
      const src = pool || free;
      for (const c of src) {
        if (occupied.has(K(c))) continue;
        if (!pred || pred(c)) { occupied.add(K(c)); return c; }
      }
      return null;
    }

    let agent = take();
    if (agent === null) { agent = free[0]; occupied.add(K(agent)); }
    const distAgent = bfsDist(agent, W, H, walls);
    let reachable = free.filter((c) => distAgent.has(K(c)) && K(c) !== K(agent));
    reachable.sort((a, b) => distAgent.get(K(b)) - distAgent.get(K(a))); // farthest first
    const farThird = reachable.slice(0, Math.max(1, reachable.length / 3 | 0));

    const takeFar = () => { const pool = farThird.slice(); rng.shuffle(pool); return take(null, pool.concat(reachable)); };
    const takeAwayFrom = (anchor) => {
      if (anchor === null) return take(null, reachable);
      const cand = reachable.filter((c) => !occupied.has(K(c))).sort((a, b) => manh(b, anchor) - manh(a, anchor));
      return take(null, cand);
    };

    const obj = spec.objective.type;
    let goal = null, item = null, target = null; const pickups = [];

    if (obj === OBJ.REACH_GOAL) goal = takeFar();
    else if (obj === OBJ.PICK_AND_PLACE) { item = takeFar(); target = takeAwayFrom(item); }

    if (g.carry_item && item === null && obj !== OBJ.PICK_AND_PLACE) { item = takeFar(); target = takeAwayFrom(item); }

    // staged top-up
    let key_colors = []; for (let i = 0; i < g.n_keys; i++) key_colors.push(i);
    let n_buttons_eff = g.n_buttons;
    if (spec.stages.length) {
      const leaves = spec.stages.flat();
      const kinds = new Set(leaves.map((l) => l.type));
      if (kinds.has(OBJ.REACH_GOAL) && goal === null) goal = takeFar();
      if (kinds.has(OBJ.PICK_AND_PLACE) && item === null) { item = takeFar(); target = takeAwayFrom(item); }
      const refs = [...new Set(leaves.filter((l) => l.type === OBJ.COLLECT_KEY && l.ref != null).map((l) => l.ref))].sort((a, b) => a - b);
      for (const c of refs) if (!key_colors.includes(c)) key_colors.push(c);
      if (kinds.has(OBJ.PRESS_BUTTON) && n_buttons_eff < 1) n_buttons_eff = 1;
    }

    // pickups: spread, clear of anchors
    const leavesAll = (spec.stages.length ? spec.stages : [[spec.objective]]).flat();
    const collectNeeds = leavesAll.filter((l) => l.type === OBJ.COLLECT_ALL).map((l) => l.count || g.n_pickups || 1);
    const n_pick = collectNeeds.length ? Math.max(...collectNeeds) : g.n_pickups;
    if (n_pick > 0) {
      const anchors = [goal, item, target].filter((c) => c !== null);
      const gap = Math.max(2, (W + H) / 8 | 0);
      let cand = reachable.filter((c) => !occupied.has(K(c)) && anchors.every((a) => manh(c, a) >= gap));
      if (cand.length < n_pick) cand = reachable.filter((c) => !occupied.has(K(c)));
      for (const c of spreadOrder(cand, rng).slice(0, n_pick)) { occupied.add(K(c)); pickups.push(c); }
    }

    // reserved spine
    const spine = new Set([K(agent)]);
    for (const t of [goal, item, target, ...pickups].filter((c) => c !== null)) {
      const p = bfsPath(agent, t, W, H, walls);
      if (p) for (const c of p) spine.add(K(c));
    }

    // doors + keys along spine
    const keys = [], doors = [], doorCells = new Set();
    const spineMid = [...spine].filter((k) => k !== K(agent) && !occupied.has(k)).map((k) => k.split(",").map(Number));
    rng.shuffle(spineMid);
    for (const color of key_colors) {
      let doorPos = null;
      for (const c of spineMid) if (!doorCells.has(K(c)) && !occupied.has(K(c))) { doorPos = c; break; }
      if (doorPos === null) break;
      const blocked = new Set(walls); blocked.add(K(doorPos)); for (const dc of doorCells) blocked.add(dc);
      const agentSide = bfsDist(agent, W, H, blocked);
      const keyPool = reachable.filter((c) => agentSide.has(K(c)) && !occupied.has(K(c)) && K(c) !== K(doorPos))
        .sort((a, b) => agentSide.get(K(b)) - agentSide.get(K(a)));
      const keyPos = take(null, keyPool);
      if (keyPos === null) continue;
      occupied.add(K(doorPos)); doorCells.add(K(doorPos));
      doors.push({ pos: doorPos, color, button_controlled: false });
      keys.push({ pos: keyPos, color });
    }

    // buttons + button-doors
    const buttons = [];
    for (let i = 0; i < n_buttons_eff; i++) {
      let doorPos = null;
      for (const c of spineMid) if (!doorCells.has(K(c)) && !occupied.has(K(c))) { doorPos = c; break; }
      if (doorPos === null) break;
      const blocked = new Set(walls); blocked.add(K(doorPos)); for (const dc of doorCells) blocked.add(dc);
      const agentSide = bfsDist(agent, W, H, blocked);
      const btnPool = reachable.filter((c) => agentSide.has(K(c)) && !occupied.has(K(c)) && K(c) !== K(doorPos));
      const btnPos = take(null, btnPool);
      if (btnPos === null) continue;
      occupied.add(K(doorPos)); doorCells.add(K(doorPos));
      doors.push({ pos: doorPos, color: 0, button_controlled: true });
      buttons.push(btnPos);
    }

    // teleporters
    const teleporters = [];
    const tpOrder = spreadOrder(reachable.filter((c) => !occupied.has(K(c))), rng);
    let tpi = 0;
    const takeTp = () => { while (tpi < tpOrder.length) { const c = tpOrder[tpi++]; if (!occupied.has(K(c))) { occupied.add(K(c)); return c; } } return null; };
    for (let i = 0; i < g.n_teleporters; i++) { const a = takeTp(), b = takeTp(); if (a && b) teleporters.push({ a, b }); }

    // extend the reserved spine to include safe routes to every key and button,
    // so dense hazards can't strand an interaction the solution depends on. (The
    // repo reserves goal/item/pickup routes; keys+buttons are placed after, so we
    // fold their routes in here, before hazards drop.)
    for (const k of keys) { const p = bfsPath(agent, k.pos, W, H, walls); if (p) for (const c of p) spine.add(K(c)); }
    for (const b of buttons) { const p = bfsPath(agent, b, W, H, walls); if (p) for (const c of p) spine.add(K(c)); }

    // --- floor family: ice (slide) / mud (slow) on the forced crossing ------ #
    // Placed on the reserved solution path so the agent MUST cross it (and added to
    // the spine BEFORE hazards, so decoration can't clobber it). ICE is a STRAIGHT
    // run in the entry direction (the crossing is one slide, 1 tick, not N walked
    // ticks); MUD is any run (each tile costs an extra tick). Determinism preserved.
    const ice = [], mud = [];
    {
      const gate_target = goal !== null ? goal : (target !== null ? target : item);
      const kName = g.n_mud > 0 ? "mud" : (g.n_ice > 0 ? "ice" : null);
      const kList = kName === "mud" ? mud : ice;
      const kN = kName === "mud" ? g.n_mud : g.n_ice;
      if (kName !== null && gate_target !== null) {
        const path = bfsPath(agent, gate_target, W, H, walls) || [];
        const placeable = (c) => !occupied.has(K(c)) && !doorCells.has(K(c))
          && K(c) !== K(agent) && K(c) !== K(gate_target);
        let cells = [];
        if (path.length >= 3) {
          if (kName === "ice") {
            // longest maximal straight run of interior path cells; leave the exit cell
            // (the next cell in the run direction) non-ice so the slide stops cleanly.
            let best = [];
            for (let s = 1; s < path.length - 1; s++) {
              const dir = [path[s][0] - path[s - 1][0], path[s][1] - path[s - 1][1]];
              let e = s;
              while (e + 1 < path.length &&
                path[e + 1][0] - path[e][0] === dir[0] && path[e + 1][1] - path[e][1] === dir[1]) e++;
              // run cells path[s..e]; the exit is path[e] (kept non-ice), ice = path[s..e-1]
              const run = [];
              for (let j = s; j < e; j++) { if (!placeable(path[j])) break; run.push(path[j]); }
              if (run.length > best.length) best = run;
              s = e; // jump to the run end
            }
            cells = best.slice(0, Math.max(1, kN));
            if (cells.length < 1) cells = [];
          } else {
            for (let j = 1; j < path.length - 1 && cells.length < kN; j++) {
              if (!placeable(path[j])) break;
              cells.push(path[j]);
            }
          }
        }
        for (const c of cells) { occupied.add(K(c)); spine.add(K(c)); kList.push(c); }
        if (path.length) for (const c of path) spine.add(K(c));
      }
    }

    // hazards (off spine)
    const hazards = [];
    const hazardPool = free.filter((c) => !spine.has(K(c)) && !occupied.has(K(c)));
    rng.shuffle(hazardPool);
    for (const c of hazardPool.slice(0, g.n_hazards)) { occupied.add(K(c)); hazards.push(c); }

    // boxes
    const boxes = [];
    const hazardSet = new Set(hazards.map(K));
    const boxPool = free.filter((c) => !spine.has(K(c)) && !occupied.has(K(c)) && !hazardSet.has(K(c)));
    rng.shuffle(boxPool);
    for (const c of boxPool) { if (boxes.length >= g.n_boxes) break; occupied.add(K(c)); boxes.push(c); }

    // enemies
    const enemies = [];
    if (g.enemy_chase && g.n_enemies > 0) {
      for (const c of reachable) if (!occupied.has(K(c)) && K(c) !== K(agent)) {
        enemies.push({ path: [], offset: 0, mode: "chase", start: c, aggro: Math.min(6, Math.max(W, H)) });
        occupied.add(K(c)); break;
      }
    } else {
      const enemyPool = free.filter((c) => !occupied.has(K(c)) && K(c) !== K(agent));
      rng.shuffle(enemyPool);
      for (const c of enemyPool) {
        if (enemies.length >= g.n_enemies) break;
        const path = patrolFrom(c, W, H, walls, occupied, rng);
        if (path.length >= 2 && !path.some((p) => K(p) === K(agent))) {
          enemies.push({ path, offset: rng.randint(0, path.length - 1), mode: "patrol", start: null, aggro: 6 });
          for (const p of path) occupied.add(K(p));
        }
      }
    }

    return {
      width: W, height: H, agent_start: agent,
      walls: [...walls].map((k) => k.split(",").map(Number)),
      hazards, goal, keys, doors, buttons, pickups, item, target, boxes, enemies, teleporters,
      ice, mud, switches: [], shoot_enemies: false, aim_max: 5,
      objective: spec.objective, stages: spec.stages, reward: spec.reward, horizon: spec.horizon, seed: spec.seed,
    };
  }
  function patrolFrom(start, W, H, walls, occupied, rng) {
    let path = [start]; let cur = start;
    const steps = rng.randint(1, 3);
    for (let i = 0; i < steps; i++) {
      const opts = NEI.map(([dx, dy]) => [cur[0] + dx, cur[1] + dy])
        .filter((n) => inb(n, W, H) && !walls.has(K(n)) && !occupied.has(K(n)) && !path.some((p) => K(p) === K(n)));
      if (!opts.length) break;
      cur = rng.choice(opts); path.push(cur);
    }
    if (path.length >= 2) path = path.concat(path.slice(1, -1).reverse());
    return path;
  }

  // ─────────────────────────────────────────────────────────────────────────
  // aim-and-shoot ("shooting gallery"): a self-verifying ranged level
  // (engine/grid/generators.py::_materialize_ranged)
  // ─────────────────────────────────────────────────────────────────────────
  const NAIVE_DIRS = new Set(["1,0", "-1,0", "0,1", "0,-1", "1,1", "1,-1", "-1,1", "-1,-1"]);
  const reduced = (dx, dy) => { const g = gcd(Math.abs(dx), Math.abs(dy)) || 1; return [dx / g, dy / g]; };
  const unionSet = (a, b) => { const s = new Set(a); for (const k of b) s.add(k); return s; };
  const keysToCells = (set) => [...set].map((k) => k.split(",").map(Number));
  const reachSet = (src, W, H, blocked) => new Set(bfsDist(src, W, H, blocked).keys());
  function borderWalls(W, H) {
    const s = new Set();
    for (let x = 0; x < W; x++) for (let y = 0; y < H; y++) if (x === 0 || y === 0 || x === W - 1 || y === H - 1) s.add(x + "," + y);
    return s;
  }
  function hittingAim(src, tcell, walls, W, H, AIMK, oblique) {
    const tset = new Set([K(tcell)]);
    for (let ay = -AIMK; ay <= AIMK; ay++) for (let ax = -AIMK; ax <= AIMK; ax++) {
      if (ax === 0 && ay === 0) continue;
      if (oblique && NAIVE_DIRS.has(K(reduced(ax, ay)))) continue;
      const hit = raycast(src, [ax, ay], walls, tset, W, H);
      if (hit !== null && K(hit) === K(tcell)) return [ax, ay];
    }
    return null;
  }
  function findFiring(agent, target, walls, lava, W, H, AIMK, strict) {
    // a firing cell (reachable, dry) with an OBLIQUE line to the target. strict (switch
    // mode): the target must NOT be hittable from start and F != agent.
    if (strict && hittingAim(agent, target, walls, W, H, AIMK, false) !== null) return [null, null];
    const blocked = unionSet(walls, lava);
    const cells = keysToCells(reachSet(agent, W, H, blocked))
      .sort((a, b) => (manh(b, agent) - manh(a, agent)) || (a[0] - b[0]) || (a[1] - b[1]));
    for (const c of cells) {
      if (lava.has(K(c)) || K(c) === K(target) || (strict && K(c) === K(agent))) continue;
      const aim = hittingAim(c, target, walls, W, H, AIMK, true);
      if (aim !== null) return [c, aim];
    }
    return [null, null];
  }
  function decorLava(agent, F, gap, goal, walls, lava, W, H, rng) {
    const spine = new Set();
    for (const [a, b] of [[agent, F], [F, gap], [gap, goal]]) {
      const p = bfsPath(a, b, W, H, unionSet(walls, lava)); if (p) for (const c of p) spine.add(K(c));
    }
    for (const c of [agent, F, gap, goal]) spine.add(K(c));
    const pool = [];
    for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
      const k = x + "," + y;
      if (!walls.has(k) && !lava.has(k) && !spine.has(k)) pool.push([x, y]);
    }
    rng.shuffle(pool);
    const out = new Set();
    for (const c of pool.slice(0, 2)) {
      const test = unionSet(unionSet(walls, lava), out); test.add(K(c));
      if (reachSet(agent, W, H, test).has(K(goal))) out.add(K(c));
    }
    return out;
  }
  function materializeRanged(spec) {
    const g = spec.generator;
    const rng = new RNG(spec.seed | 0);
    const AIMK = 5;
    const W = clamp(g.width, 11, 12), H = clamp(g.height, 9, 11);
    const guardMode = (g.n_switches <= 0 && g.shoot_enemies);
    if (guardMode && (g.guard_motion === "patrol" || g.guard_motion === "chase")) return movingGuardGallery(spec, g.guard_motion);
    const mid = W >> 1;
    const agent = [1, H >> 1], goal = [W - 2, H >> 1];
    const reach_goal = { type: OBJ.REACH_GOAL, count: null, ref: null };
    // exclude the agent's row so a guard on the divider is never straight-right of it.
    const doorRows = []; for (let r = 2; r < H - 2; r++) if (r !== agent[1]) doorRows.push(r);
    rng.shuffle(doorRows);
    for (const doorRow of doorRows) {
      const base = new Set(borderWalls(W, H));
      for (let y = 1; y < H - 1; y++) base.add(K([mid, y]));   // divider column
      const gap = [mid, doorRow]; base.delete(K(gap));         // the one corridor opening
      let walls, lava, doors, switches, enemies, stages, F, aim;
      if (guardMode) {
        // the GUARD itself is the target: it stands on the only corridor and its
        // contact-lethality blocks the exit until it is shot from across the room.
        walls = new Set(base); lava = new Set();
        [F, aim] = findFiring(agent, gap, walls, lava, W, H, AIMK, false);
        if (F === null) continue;
        // forbid a naive aim from the START hitting the guard (require oblique dial).
        if ([...NAIVE_DIRS].some((dk) => { const dv = dk.split(",").map(Number); const h = raycast(agent, dv, walls, new Set([K(gap)]), W, H); return h !== null && K(h) === K(gap); })) continue;
        if (reachSet(agent, W, H, unionSet(walls, new Set([K(gap)]))).has(K(goal))) continue;  // guard alive => gap lethal
        if (!reachSet(agent, W, H, walls).has(K(goal))) continue;                                // guard gone => connects
        doors = []; switches = [];
        enemies = [{ path: [gap], offset: 0, mode: "patrol", start: null, aggro: 6 }];
        stages = [[{ type: OBJ.SHOOT_TARGET, count: null, ref: null }], [reach_goal]];
      } else {
        // a SWITCH sealed behind a lava lane, hittable only by an oblique shot.
        let placed = null;
        for (let sx = mid - 2; sx > 2; sx--) {
          const w = new Set(base); w.add(K([sx - 1, 1])); w.add(K([sx + 1, 1]));
          const S = [sx, 1]; w.delete(K(S));
          const lv = new Set([K([sx, 2])]);
          if (reachSet(agent, W, H, unionSet(w, lv)).has(K(S))) continue;             // must be walk-unreachable
          const [ff, aa] = findFiring(agent, S, w, lv, W, H, AIMK, true);
          if (ff === null) continue;
          if (reachSet(agent, W, H, unionSet(unionSet(w, lv), new Set([K(gap)]))).has(K(goal))) continue;  // door closed must block
          if (!reachSet(agent, W, H, unionSet(w, lv)).has(K(goal))) continue;         // door open must connect
          placed = { w, lv, S, ff, aa }; break;
        }
        if (placed === null) continue;
        walls = placed.w; lava = placed.lv; F = placed.ff; aim = placed.aa;
        doors = [{ pos: gap, color: 0, switch_controlled: true, button_controlled: false }];
        switches = [{ pos: placed.S, ref: 0 }];
        enemies = [];
        stages = [[{ type: OBJ.SHOOT_TARGET, count: null, ref: 0 }], [reach_goal]];
      }
      if (!reachSet(agent, W, H, unionSet(walls, lava)).has(K(F))) continue;
      lava = unionSet(lava, decorLava(agent, F, gap, goal, walls, lava, W, H, rng));
      return {
        width: W, height: H, agent_start: agent,
        walls: keysToCells(walls), hazards: keysToCells(lava), goal,
        keys: [], doors, buttons: [], pickups: [], item: null, target: null, boxes: [],
        enemies, teleporters: [], ice: [], mud: [], switches, shoot_enemies: guardMode, aim_max: AIMK,
        objective: reach_goal, stages, reward: spec.reward, horizon: Math.max(spec.horizon, 120), seed: spec.seed,
      };
    }
    return fallbackRanged(spec, W, H, AIMK, guardMode);
  }
  function movingGuardGallery(spec, motion) {
    // a MOVING shootable guard the agent must LEAD and shoot (timed shot-macro), then
    // reach the exit. Each candidate is verified SOLVABLE by the oracle here.
    const rng = new RNG(spec.seed | 0);
    const reach_goal = { type: OBJ.REACH_GOAL, count: null, ref: null };
    const stages = [[{ type: OBJ.SHOOT_TARGET, count: null, ref: null }], [reach_goal]];
    const budget = { max_expansions: 200000, max_depth: 250 };
    const W = rng.choice([9, 10, 11]), H = rng.choice([7, 7, 9]);
    const ar = rng.randint(2, H - 3), gr = rng.randint(2, H - 3);
    const agent = [1, ar], goal = [W - 2, gr];
    const walls = keysToCells(borderWalls(W, H));
    let cands = [];
    if (motion === "patrol") {                          // pace a column up-and-down
      const cols = []; for (let c = 3; c < W - 2; c++) cols.push(c);
      rng.shuffle(cols);
      for (const col of cols.concat([W >> 1])) {
        const up = []; for (let y = 1; y < H - 1; y++) up.push([col, y]);
        const path = up.concat(up.slice(1, up.length - 1).reverse());
        cands.push({ path, offset: rng.randint(0, up.length), mode: "patrol", start: null, aggro: 6 });
      }
    } else {                                            // a chaser homing on the agent
      const corners = [[W - 2, 1], [W - 2, H - 2], [W >> 1, 1]];
      rng.shuffle(corners);
      for (const c of corners) for (const a of [10, 7, 14]) cands.push({ path: [], offset: 0, mode: "chase", start: c, aggro: a });
    }
    let last = null;
    for (const e of cands) {
      const lv = {
        width: W, height: H, agent_start: agent, walls, hazards: [], goal,
        keys: [], doors: [], buttons: [], pickups: [], item: null, target: null, boxes: [],
        enemies: [e], teleporters: [], ice: [], mud: [], switches: [], shoot_enemies: true, aim_max: 5,
        objective: reach_goal, stages, reward: spec.reward, horizon: Math.max(spec.horizon, 160), seed: spec.seed,
      };
      last = lv;
      if (oracleSolve(new GridEngine(lv), budget).status === "solvable") return lv;
    }
    return last;                                        // certify is the backstop
  }
  function fallbackRanged(spec, W, H, AIMK) {
    W = 11; H = 9; const mid = 5;
    const agent = [1, 4], goal = [9, 4];
    const walls = borderWalls(W, H);
    for (let y = 1; y < H - 1; y++) walls.add(K([mid, y]));
    const gap = [mid, 4]; walls.delete(K(gap));
    const S = [2, 1]; walls.add(K([1, 1])); walls.add(K([3, 1])); walls.delete(K(S));
    const lava = new Set([K([2, 2])]);
    const reach_goal = { type: OBJ.REACH_GOAL, count: null, ref: null };
    return {
      width: W, height: H, agent_start: agent, walls: keysToCells(walls), hazards: keysToCells(lava), goal,
      keys: [], doors: [{ pos: gap, color: 0, switch_controlled: true, button_controlled: false }],
      buttons: [], pickups: [], item: null, target: null, boxes: [], enemies: [], teleporters: [],
      ice: [], mud: [], switches: [{ pos: S, ref: 0 }], shoot_enemies: false, aim_max: AIMK,
      objective: reach_goal, stages: [[{ type: OBJ.SHOOT_TARGET, count: null, ref: 0 }], [reach_goal]],
      reward: spec.reward, horizon: Math.max(spec.horizon, 120), seed: spec.seed,
    };
  }

  // level helpers ───────────────────────────────────────────────────────────
  function resolvedStages(level) { return level.stages.length ? level.stages : [[level.objective]]; }
  function gcd(a, b) { while (b) { [a, b] = [b, a % b]; } return a; }
  function lcm(a, b) { return a && b ? (a * b) / gcd(a, b) : 0; }
  function patrolPeriodLcm(level) { let p = 1; for (const e of level.enemies) if (e.mode !== "chase") p = lcm(p, e.path.length); return p; }
  function deriveMechanics(level) {
    const m = [];
    if (level.walls.length) m.push("walls");
    if (level.hazards.length) m.push("hazards");
    if (level.keys.length || level.doors.some((d) => !d.button_controlled)) m.push("doors_keys");
    if (level.buttons.length) m.push("buttons");
    if (level.pickups.length) m.push("pickups");
    if (level.item !== null) m.push("carry");
    if (level.boxes.length) m.push("boxes");
    if (level.enemies.length) m.push(level.enemies.some((e) => e.mode === "chase") ? "chaser" : "enemies");
    if (level.teleporters.length) m.push("teleporters");
    if ((level.ice || []).length) m.push("ice");
    if ((level.mud || []).length) m.push("mud");
    if ((level.switches || []).length) m.push("switch");
    if (level.shoot_enemies) m.push("shoot_guard");
    return m;
  }

  // ─────────────────────────────────────────────────────────────────────────
  // 3. GridEngine  (engine/grid/engine.py)
  // ─────────────────────────────────────────────────────────────────────────
  class GridEngine {
    constructor(level) {
      this.level = level;
      this._P = Math.max(1, patrolPeriodLcm(level));
      this._chaseIdx = []; level.enemies.forEach((e, i) => { if (e.mode === "chase") this._chaseIdx.push(i); });
      this._walls = new Set(level.walls.map(K));
      this._hazards = new Set(level.hazards.map(K));
      this._ice = new Set((level.ice || []).map(K));    // slide terrain (empty => no change)
      this._mud = new Set((level.mud || []).map(K));    // slow terrain (a move INTO mud +1 tick)
      // aim-and-shoot (mouse-delta channel). Only a ranged level exposes AIM_*/FIRE
      // and carries aim/neutralized state; everything else is byte-identical.
      this._hasRanged = (level.switches && level.switches.length > 0) || !!level.shoot_enemies;
      this._switchAt = new Map(); (level.switches || []).forEach((s, i) => this._switchAt.set(K(s.pos), i));
      this._aimMax = Math.max(1, level.aim_max || 5);
      this._keyAt = new Map(); level.keys.forEach((k, i) => this._keyAt.set(K(k.pos), i));
      this._doorAt = new Map(); level.doors.forEach((d, i) => this._doorAt.set(K(d.pos), i));
      this._buttonAt = new Map(); level.buttons.forEach((b, i) => this._buttonAt.set(K(b), i));
      this._pickupAt = new Map(); level.pickups.forEach((p, i) => this._pickupAt.set(K(p), i));
      this._tpDest = new Map();
      for (const tp of level.teleporters) { this._tpDest.set(K(tp.a), tp.b); this._tpDest.set(K(tp.b), tp.a); }
      this._stages = resolvedStages(level);
      this.reset();
    }
    static validate(level) { return validateLevel(level); }
    static instantiate(level) { return new GridEngine(level); }

    reset() {
      this.t = 0;
      this.agent = this.level.agent_start.slice();
      this.keys_collected = new Set();
      this.doors_open = new Set();
      this.pickups_collected = new Set();
      this.boxes = this.level.boxes.map((b) => b.slice());
      this.holding_item = false;
      this.item_pos = this.level.item ? this.level.item.slice() : null;
      this.item_placed = false;
      this.dead = false;
      this.chase_pos = this._chaseIdx.map((i) => this.level.enemies[i].start.slice());
      // aim-and-shoot mutable state — scrubbed every reset so the oracle's reused
      // engine can't carry a stale aim/kill. neutralized holds "s:i"/"e:i" tags.
      this.aim = AIM0.slice();
      this.neutralized = new Set();
      this.stage = 0;
      this._advanceStages();
      this.won = this.stage >= this._stages.length;
      return this.state();
    }
    actionSpace() { return this._hasRanged ? ACTIONS.concat(RANGED_VERBS) : ACTIONS.slice(); }
    _heldColors() { const s = new Set(); for (const i of this.keys_collected) s.add(this.level.keys[i].color); return s; }
    enemyPositions(t) {
      const tt = t == null ? this.t : t; const out = []; let ci = 0;
      for (const e of this.level.enemies) {
        if (e.mode === "chase") { out.push(this.chase_pos[ci]); ci++; }
        else out.push(e.path[(tt + e.offset) % e.path.length]);
      }
      return out;
    }
    _losClear(a, b) {
      let [x, y] = a; const [x1, y1] = b;
      const dx = Math.abs(x1 - x), dy = Math.abs(y1 - y);
      const sx = x < x1 ? 1 : -1, sy = y < y1 ? 1 : -1; let err = dx - dy;
      while (x !== x1 || y !== y1) {
        const e2 = 2 * err;
        if (e2 > -dy) { err -= dy; x += sx; }
        if (e2 < dx) { err += dx; y += sy; }
        if ((x !== x1 || y !== y1) && this._walls.has(x + "," + y)) return false;
      }
      return true;
    }
    _chaseNext(epos, agent, aggro) {
      if (manh(epos, agent) > aggro || !this._losClear(epos, agent)) return epos;
      let best = epos, bestd = manh(epos, agent);
      const boxSet = new Set(this.boxes.map(K));
      for (const [dx, dy] of NEI) {
        const n = [epos[0] + dx, epos[1] + dy];
        if (!inb(n, this.level.width, this.level.height) || this._walls.has(K(n)) || boxSet.has(K(n))) continue;
        if (this._doorAt.has(K(n)) && !this.doors_open.has(this._doorAt.get(K(n)))) continue;
        const d = manh(n, agent);
        if (d < bestd) { best = n; bestd = d; }
      }
      return best;
    }
    _advanceChasers(agent) {
      if (!this._chaseIdx.length) return;
      this.chase_pos = this._chaseIdx.map((i, ci) => this._chaseNext(this.chase_pos[ci], agent, this.level.enemies[i].aggro));
    }
    _leafSatisfied(leaf) {
      const o = leaf.type;
      if (o === OBJ.REACH_GOAL) return this.level.goal !== null && K(this.agent) === K(this.level.goal);
      if (o === OBJ.COLLECT_ALL) { const need = leaf.count != null ? leaf.count : this.level.pickups.length; return this.pickups_collected.size >= need; }
      if (o === OBJ.PICK_AND_PLACE) return this.item_placed;
      if (o === OBJ.COLLECT_KEY) return this._heldColors().has(leaf.ref);
      if (o === OBJ.PRESS_BUTTON) {
        const controlled = []; this.level.doors.forEach((d, i) => { if (d.button_controlled) controlled.push(i); });
        return controlled.length > 0 && controlled.every((i) => this.doors_open.has(i));
      }
      if (o === OBJ.SHOOT_TARGET) {
        // a specific switch (leaf.ref) if given, else EVERY shootable target down
        if (leaf.ref !== null && leaf.ref !== undefined) return this.neutralized.has("s:" + leaf.ref);
        const targets = [];
        for (let i = 0; i < this.level.switches.length; i++) targets.push("s:" + i);
        if (this.level.shoot_enemies) for (let i = 0; i < this.level.enemies.length; i++) targets.push("e:" + i);
        return targets.length > 0 && targets.every((t) => this.neutralized.has(t));
      }
      return false;
    }
    _stageSatisfied(i) { return this._stages[i].every((leaf) => this._leafSatisfied(leaf)); }
    _advanceStages() { while (this.stage < this._stages.length && this._stageSatisfied(this.stage)) this.stage++; }
    isSuccess() { return this.won; }
    isTerminal() { return this.won || this.dead; }

    step(action) {
      if (this.isTerminal()) return this._result("wait", 0.0);
      // Aiming is FREE: adjust the aim vector WITHOUT advancing time or moving
      // enemies (a shot is instant relative to the mouse). Only ranged levels ever
      // return AIM_* from action_space, so this is inert elsewhere.
      if (this._hasRanged && AIM_VERBS.indexOf(action) !== -1) {
        this._nudgeAim(action);
        return this._result("move", 0.0);
      }
      const agentOld = this.agent.slice();
      this.t += 1;
      // FIRE resolves at the TOP (before any movement/teleport path).
      let event = (this._hasRanged && action === "fire") ? this._fire() : this._resolveMove(action);
      if (!this.dead) {
        const chaseOld = this.chase_pos.map((c) => c.slice());
        this._advanceChasers(this.agent);
        const enemyNew = this.enemyPositions(this.t);
        // a SHOT-neutralised enemy is gone: it can neither collide nor swap.
        const liveHit = enemyNew.some((e, i) => !this.neutralized.has("e:" + i) && K(e) === K(this.agent));
        const swapped = this.chase_pos.some((cn, ci) => {
          const i = this._chaseIdx[ci];
          return !this.neutralized.has("e:" + i) && K(this.agent) === K(chaseOld[ci]) && K(agentOld) === K(cn);
        });
        if (liveHit || swapped) { this.dead = true; event = "die_enemy"; }
      }
      if (!this.dead) { this._advanceStages(); this.won = this.stage >= this._stages.length; if (this.won) event = "win"; }
      const reward = this.won ? this.level.reward.sparse_goal_value : 0.0;
      return this._result(event, reward);
    }
    _resolveMove(action) {
      if (action === "wait") return "wait";
      // A verb with no delta (fire/aim_* on a NON-ranged level) reaches here only if a
      // caller ignored action_space(). Destructuring DELTA[action] would throw; Python's
      // Action.delta returns (0,0) and burns the tick. Match Python — never throw.
      const d = DELTA[action];
      if (!d) return "wait";
      const [dx, dy] = d;
      const tgt = [this.agent[0] + dx, this.agent[1] + dy];
      if (!inb(tgt, this.level.width, this.level.height) || this._walls.has(K(tgt))) return "blocked";
      if (this._doorAt.has(K(tgt))) {
        const di = this._doorAt.get(K(tgt));
        if (!this.doors_open.has(di)) {
          const door = this.level.doors[di];
          if (door.button_controlled) return "blocked";
          if (this._heldColors().has(door.color)) { this.doors_open.add(di); this.agent = tgt; this._enterEffects(tgt); return "open_door"; }
          return "blocked";
        }
      }
      const boxSet = new Set(this.boxes.map(K));
      if (boxSet.has(K(tgt))) {
        const beyond = [tgt[0] + dx, tgt[1] + dy];
        if (inb(beyond, this.level.width, this.level.height) && !this._walls.has(K(beyond)) && !this._hazards.has(K(beyond))
          && !boxSet.has(K(beyond)) && !(this._doorAt.has(K(beyond)) && !this.doors_open.has(this._doorAt.get(K(beyond))))) {
          const idx = this.boxes.findIndex((b) => K(b) === K(tgt));
          this.boxes[idx] = beyond; this.agent = tgt; return "push_box";
        }
        return "blocked";
      }
      if (this._hazards.has(K(tgt))) { this.agent = tgt; this.dead = true; return "die_hazard"; }
      this.agent = tgt;
      let event = this._enterEffects(tgt);
      // ICE: if we landed on ice (and didn't teleport off it), slide.
      if (this._ice.has(K(tgt)) && !this.dead && K(this.agent) === K(tgt)) event = this._slide(dx, dy);
      // MUD: a move that comes to rest ON mud costs an extra tick (slow).
      if (!this.dead && this._mud.has(K(this.agent))) this.t += 1;
      return event;
    }
    _slide(dx, dy) {
      // Hybrid ice slide: keep moving in (dx,dy) while on ice; stop on the first
      // non-ice walkable cell, or the last ice cell before a wall/box/closed-door/
      // edge. Resolves tile effects per cell; a slid-into hazard kills; teleport ends.
      for (;;) {
        const cur = this.agent;
        const nxt = [cur[0] + dx, cur[1] + dy];
        const boxSet = new Set(this.boxes.map(K));
        const blockedDoor = this._doorAt.has(K(nxt)) && !this.doors_open.has(this._doorAt.get(K(nxt)));
        if (!inb(nxt, this.level.width, this.level.height) || this._walls.has(K(nxt))
          || boxSet.has(K(nxt)) || blockedDoor) return "slide";   // blocked ahead -> stop here
        if (this._hazards.has(K(nxt))) { this.agent = nxt; this.dead = true; return "die_hazard"; }
        this.agent = nxt;
        this._enterEffects(nxt);
        if (K(this.agent) !== K(nxt) || !this._ice.has(K(nxt))) return "slide"; // teleported OR solid ground
      }
    }
    _enterEffects(cell, allowTeleport) {
      if (allowTeleport === undefined) allowTeleport = true;
      let event = "move";
      if (this._keyAt.has(K(cell))) { const ki = this._keyAt.get(K(cell)); if (!this.keys_collected.has(ki)) { this.keys_collected.add(ki); event = "collect_key"; } }
      if (this._pickupAt.has(K(cell))) { const pi = this._pickupAt.get(K(cell)); if (!this.pickups_collected.has(pi)) { this.pickups_collected.add(pi); event = "collect_pickup"; } }
      if (this._buttonAt.has(K(cell))) {
        const newly = []; this.level.doors.forEach((d, i) => { if (d.button_controlled) newly.push(i); });
        if (!newly.every((i) => this.doors_open.has(i))) { newly.forEach((i) => this.doors_open.add(i)); event = "press_button"; }
      }
      if (this.item_pos !== null && !this.item_placed) {
        if (!this.holding_item && K(cell) === K(this.item_pos)) { this.holding_item = true; event = "pick_item"; }
      }
      if (this.holding_item) {
        this.item_pos = cell.slice();
        if (this.level.target !== null && K(cell) === K(this.level.target)) { this.holding_item = false; this.item_placed = true; event = "place_item"; }
      }
      if (allowTeleport && this._tpDest.has(K(cell))) {
        const dest = this._tpDest.get(K(cell)); const boxSet = new Set(this.boxes.map(K));
        if (!this._walls.has(K(dest)) && !boxSet.has(K(dest))) { this.agent = dest.slice(); this._enterEffects(dest, false); event = "teleport"; }
      }
      return event;
    }

    // ---------------------------------------------------------------------- //
    // aim-and-shoot (mouse-delta channel)                                     //
    // ---------------------------------------------------------------------- //
    _nudgeAim(action) {
      let [dx, dy] = this.aim;
      if (action === "aim_left") dx -= 1;
      else if (action === "aim_right") dx += 1;
      else if (action === "aim_up") dy -= 1;
      else if (action === "aim_down") dy += 1;
      const k = this._aimMax;
      this.aim = [clamp(dx, -k, k), clamp(dy, -k, k)];
    }
    _targetCells() {
      // live shootable cells right now (switches + guards not yet neutralised)
      const cells = new Set();
      this._switchAt.forEach((i, posKey) => { if (!this.neutralized.has("s:" + i)) cells.add(posKey); });
      if (this.level.shoot_enemies) {
        const epos = this.enemyPositions(this.t);
        for (let i = 0; i < epos.length; i++) if (!this.neutralized.has("e:" + i)) cells.add(K(epos[i]));
      }
      return cells;
    }
    _fire() {
      const hit = raycast(this.agent, this.aim, this._walls, this._targetCells(), this.level.width, this.level.height);
      if (hit === null) return "wait";                 // spent shot (missed) — a dead end
      const hk = K(hit);
      if (this._switchAt.has(hk)) {
        const si = this._switchAt.get(hk), tag = "s:" + si;
        if (!this.neutralized.has(tag)) {
          this.neutralized.add(tag);
          const ref = this.level.switches[si].ref;      // open every matching switch-door
          this.level.doors.forEach((d, i) => { if (d.switch_controlled && d.color === ref) this.doors_open.add(i); });
        }
        return "shoot";
      }
      const epos = this.enemyPositions(this.t);          // else a live guard
      for (let i = 0; i < epos.length; i++) {
        if (K(epos[i]) === hk && !this.neutralized.has("e:" + i)) { this.neutralized.add("e:" + i); break; }
      }
      return "shoot";
    }
    _bestHittingAim(tcell, live) {
      // hitting aim with the SMALLEST dial cost from the current aim, tie-broken lexically
      const k = this._aimMax, w = this.level.width, h = this.level.height;
      const cx = this.aim[0], cy = this.aim[1], tk = K(tcell);
      let best = null, bestCost = null;
      for (let ay = -k; ay <= k; ay++) for (let ax = -k; ax <= k; ax++) {
        if (ax === 0 && ay === 0) continue;
        const hit = raycast(this.agent, [ax, ay], this._walls, live, w, h);
        if (hit !== null && K(hit) === tk) {
          const cost = Math.abs(ax - cx) + Math.abs(ay - cy);
          if (bestCost === null || cost < bestCost ||
            (cost === bestCost && (ax < best[0] || (ax === best[0] && ay < best[1])))) { best = [ax, ay]; bestCost = cost; }
        }
      }
      return best;
    }
    _dialSeq(cur, tgt) {
      const seq = [], cx = cur[0], cy = cur[1], tx = tgt[0], ty = tgt[1];
      for (let i = 0; i < Math.max(0, tx - cx); i++) seq.push("aim_right");
      for (let i = 0; i < Math.max(0, cx - tx); i++) seq.push("aim_left");
      for (let i = 0; i < Math.max(0, ty - cy); i++) seq.push("aim_down");
      for (let i = 0; i < Math.max(0, cy - ty); i++) seq.push("aim_up");
      return seq;
    }
    _patrolPos(e, t) { return e.path[(t + e.offset) % e.path.length]; }
    _fireTargetCells() {
      // target cells as _fire sees them at the FIRE tick (t+1): a patrol has moved to
      // position_at(t+1); a chaser resolves before it advances; switch/immobile fixed.
      const cells = new Set();
      this._switchAt.forEach((i, posKey) => { if (!this.neutralized.has("s:" + i)) cells.add(posKey); });
      if (this.level.shoot_enemies) {
        this.level.enemies.forEach((e, i) => {
          if (this.neutralized.has("e:" + i)) return;
          if (e.mode === "chase") cells.add(K(this.chase_pos[this._chaseIdx.indexOf(i)]));
          else cells.add(K(this._patrolPos(e, this.t + 1)));
        });
      }
      return cells;
    }
    _shotMacros() {
      // atomic macros: [dial aim (FREE)] + [FIRE (1 tick)] for each live target with a
      // clear line at the fire tick. aiming is FREE, so no leading/timing is needed.
      const fireLive = this._fireTargetCells();
      const macros = [];
      this.level.switches.forEach((s, i) => {
        if (this.neutralized.has("s:" + i)) return;
        const aim = this._bestHittingAim(s.pos, fireLive);
        if (aim !== null) macros.push(["shoot:s" + i, this._dialSeq(this.aim, aim).concat(["fire"])]);
      });
      if (this.level.shoot_enemies) {
        this.level.enemies.forEach((e, i) => {
          if (this.neutralized.has("e:" + i)) return;
          const cell = e.mode === "chase" ? this.chase_pos[this._chaseIdx.indexOf(i)] : this._patrolPos(e, this.t + 1);
          const aim = this._bestHittingAim(cell, fireLive);
          if (aim !== null) macros.push(["shoot:e" + i, this._dialSeq(this.aim, aim).concat(["fire"])]);
        });
      }
      return macros;
    }
    oracleTransitions() {
      // non-ranged => null (oracle uses default single-verb action_space, byte-identical);
      // ranged => grid moves + atomic shot MACROS (aim is FREE, so a shot is one FIRE tick).
      if (!this._hasRanged) return null;
      return ACTIONS.map((a) => [a, [a]]).concat(this._shotMacros());
    }

    _result(event, reward) {
      let truncated = this.t >= this.level.horizon && !this.isTerminal();
      if (truncated && event !== "win") event = "timeout";
      return {
        obs: this.state(), reward, terminated: this.isTerminal(), truncated, event,
        info: { success: this.won, dead: this.dead, t: this.t },
        get done() { return this.terminated || this.truncated; },
        get success() { return this.info.success; },
      };
    }
    snapshot() {
      return {
        t: this.t, agent: this.agent.slice(),
        keys: [...this.keys_collected].sort((a, b) => a - b),
        doors: [...this.doors_open].sort((a, b) => a - b),
        pickups: [...this.pickups_collected].sort((a, b) => a - b),
        boxes: this.boxes.map((b) => b.slice()),
        holding: this.holding_item, item: this.item_pos ? this.item_pos.slice() : null,
        placed: this.item_placed, dead: this.dead, won: this.won, stage: this.stage,
        chase: this.chase_pos.map((c) => c.slice()),
        // ranged: genuine state (neutralized, deduped) + the real aim (restorable,
        // EXCLUDED from dedup_key). Non-ranged levels never read these back in dedupKey.
        neutralized: [...this.neutralized].sort(), aim: this.aim.slice(),
      };
    }
    restore(s) {
      this.t = s.t; this.agent = s.agent.slice();
      this.keys_collected = new Set(s.keys); this.doors_open = new Set(s.doors);
      this.pickups_collected = new Set(s.pickups); this.boxes = s.boxes.map((b) => b.slice());
      this.holding_item = s.holding; this.item_pos = s.item ? s.item.slice() : null;
      this.item_placed = s.placed; this.dead = s.dead; this.won = s.won; this.stage = s.stage;
      this.chase_pos = s.chase.map((c) => c.slice());
      this.neutralized = new Set(s.neutralized || []);
      this.aim = s.aim ? s.aim.slice() : AIM0.slice();
    }
    dedupKey() {
      const s = this.snapshot();
      const base = [this.t % this._P, s.agent, s.keys, s.doors, s.pickups, s.boxes, s.holding, s.item, s.placed, s.dead, s.won, s.stage, s.chase];
      if (this._hasRanged) base.push(s.neutralized);   // KEEP neutralized; DROP aim
      return JSON.stringify(base);
    }
    _leafTarget(leaf) {
      const o = leaf.type;
      if (o === OBJ.REACH_GOAL) return this.level.goal;
      if (o === OBJ.PICK_AND_PLACE) return this.holding_item ? this.level.target : this.item_pos;
      if (o === OBJ.COLLECT_ALL) {
        const rem = this.level.pickups.filter((p, i) => !this.pickups_collected.has(i));
        if (!rem.length) return null;
        return rem.reduce((best, p) => manh(p, this.agent) < manh(best, this.agent) ? p : best);
      }
      if (o === OBJ.COLLECT_KEY) { for (let i = 0; i < this.level.keys.length; i++) if (this.level.keys[i].color === leaf.ref && !this.keys_collected.has(i)) return this.level.keys[i].pos; return null; }
      if (o === OBJ.PRESS_BUTTON) { if (!this.level.buttons.length) return null; return this.level.buttons.reduce((best, p) => manh(p, this.agent) < manh(best, this.agent) ? p : best); }
      return null;
    }
    _stageGoalsObs() {
      if (this.stage >= this._stages.length) return [];
      return this._stages[this.stage].map((leaf) => {
        const g = { type: leaf.type, count: leaf.count, ref: leaf.ref, done: this._leafSatisfied(leaf) };
        const tgt = this._leafTarget(leaf); if (tgt !== null) g.target = tgt.slice();
        return g;
      });
    }
    state() {
      const lv = this.level;
      return {
        grid_size: [lv.width, lv.height], agent: this.agent.slice(),
        goal: lv.goal ? lv.goal.slice() : null,
        walls: lv.walls, hazards: lv.hazards, buttons: lv.buttons, boxes: this.boxes.map((b) => b.slice()),
        ice: lv.ice || [], mud: lv.mud || [],
        keys: lv.keys.map((k, i) => ({ pos: k.pos, color: k.color, collected: this.keys_collected.has(i) })),
        doors: lv.doors.map((d, i) => ({ pos: d.pos, color: d.color, button: d.button_controlled, switch: !!d.switch_controlled, open: this.doors_open.has(i) })),
        switches: (lv.switches || []).map((s, i) => ({ pos: s.pos, ref: s.ref, down: this.neutralized.has("s:" + i) })),
        aim: this.aim.slice(), aim_max: this._hasRanged ? this._aimMax : null,
        pickups: lv.pickups.map((p, i) => ({ pos: p, collected: this.pickups_collected.has(i) })),
        item: this.item_pos !== null || this.item_placed ? { pos: this.item_pos, held: this.holding_item, placed: this.item_placed } : null,
        target: lv.target ? lv.target.slice() : null,
        enemies: this.enemyPositions().filter((e, i) => !this.neutralized.has("e:" + i)),
        inventory: { key_colors: [...this._heldColors()].sort((a, b) => a - b), holding_item: this.holding_item },
        objective: lv.objective.type,
        stage: this.stage, n_stages: this._stages.length, stage_goals: this._stageGoalsObs(),
        t: this.t, horizon: lv.horizon, legal_actions: this.actionSpace(),
      };
    }
  }

  // ─────────────────────────────────────────────────────────────────────────
  // static invariants  (dsl/validators.py)
  // ─────────────────────────────────────────────────────────────────────────
  function validateLevel(level) {
    const reasons = []; const W = level.width, H = level.height;
    if (W < 2 || H < 2) reasons.push(`grid too small: ${W}x${H}`);
    if (level.horizon <= 0) reasons.push(`horizon must be positive, got ${level.horizon}`);
    const walls = new Set(level.walls.map(K)), hazards = new Set(level.hazards.map(K));
    const a = level.agent_start;
    if (!inb(a, W, H)) reasons.push(`agent_start out of bounds`);
    if (walls.has(K(a))) reasons.push(`agent_start inside a wall`);
    if (hazards.has(K(a))) reasons.push(`agent_start on a hazard`);
    const checkCell = (p, name, allowHaz) => {
      if (p === null || p === undefined) return;
      if (!inb(p, W, H)) reasons.push(`${name} out of bounds`);
      else if (walls.has(K(p))) reasons.push(`${name} inside a wall (unreachable)`);
      else if (hazards.has(K(p)) && !allowHaz) reasons.push(`${name} is on a hazard`);
    };
    level.keys.forEach((k) => checkCell(k.pos, "key"));
    level.doors.forEach((d) => checkCell(d.pos, "door"));
    level.buttons.forEach((b) => checkCell(b, "button"));
    level.pickups.forEach((p) => checkCell(p, "pickup"));
    level.boxes.forEach((b) => checkCell(b, "box"));
    level.teleporters.forEach((tp) => { checkCell(tp.a, "teleporter"); checkCell(tp.b, "teleporter"); if (K(tp.a) === K(tp.b)) reasons.push(`teleporter endpoints coincide`); });
    level.enemies.forEach((e) => { if (e.mode === "chase") { if (!e.start) reasons.push("chase enemy has no start cell"); else checkCell(e.start, "chase enemy start"); } });
    // switches are SHOT, never walked onto — they may be walk-unreachable and may sit on
    // lava (the ray crosses it); only reject a switch out of bounds or buried in a wall.
    (level.switches || []).forEach((s) => {
      if (!inb(s.pos, W, H)) reasons.push(`switch ${K(s.pos)} out of bounds`);
      else if (walls.has(K(s.pos))) reasons.push(`switch ${K(s.pos)} is inside a wall`);
    });
    const checkLeaf = (leaf) => {
      const o = leaf.type;
      if (o === OBJ.REACH_GOAL) { if (level.goal === null) reasons.push("reach_goal objective but no goal tile"); else checkCell(level.goal, "goal"); }
      else if (o === OBJ.COLLECT_ALL) { if (!level.pickups.length) reasons.push("collect_all objective but zero pickups"); const c = leaf.count; if (c != null && (c < 1 || c > level.pickups.length)) reasons.push("collect_all count invalid"); }
      else if (o === OBJ.PICK_AND_PLACE) { if (level.item === null || level.target === null) reasons.push("pick_and_place objective but missing item and/or target"); else { checkCell(level.item, "item"); checkCell(level.target, "target"); if (K(level.item) === K(level.target)) reasons.push("pick_and_place item and target on same tile"); } }
      else if (o === OBJ.COLLECT_KEY) { if (!level.keys.some((k) => k.color === leaf.ref)) reasons.push(`collect_key objective but no key of color ${leaf.ref}`); }
      else if (o === OBJ.PRESS_BUTTON) { if (!level.buttons.length) reasons.push("press_button objective but no button"); if (!level.doors.some((d) => d.button_controlled)) reasons.push("press_button objective but no button-controlled door"); }
      else if (o === OBJ.SHOOT_TARGET) { if (!(level.switches || []).length && !(level.shoot_enemies && level.enemies.length)) reasons.push("shoot_target objective but no shootable switch/guard"); }
    };
    for (const stage of resolvedStages(level)) {
      if (stage.filter((l) => l.type === OBJ.REACH_GOAL).length > 1) reasons.push("a stage has >1 reach_goal leaf");
      for (const leaf of stage) checkLeaf(leaf);
    }
    const keyColors = new Set(level.keys.map((k) => k.color));
    const switchRefs = new Set((level.switches || []).map((s) => s.ref));
    for (const d of level.doors) if (!d.button_controlled && !d.switch_controlled && !keyColors.has(d.color)) reasons.push(`door needs key color ${d.color} but no such key exists`);
    if (level.doors.some((d) => d.button_controlled) && !level.buttons.length) reasons.push("button-controlled door exists but no button");
    for (const d of level.doors) if (d.switch_controlled && !switchRefs.has(d.color)) reasons.push(`switch-controlled door at ${K(d.pos)} has no matching switch (ref ${d.color})`);
    return reasons;
  }

  // ─────────────────────────────────────────────────────────────────────────
  // 4. GridBFSOracle — complete BFS  (oracle/grid_bfs.py)
  // ─────────────────────────────────────────────────────────────────────────
  function oracleSolve(engine, budget) {
    engine.reset();
    if (engine.isSuccess()) return { status: "solvable", witness: [], expanded: 0, complete: true, notes: "already solved at t=0" };
    const depthCap = Math.min(engine.level.horizon, budget.max_depth);
    // Each transition is a (label, [actions...]) SEQUENCE. Non-ranged engines return
    // null from oracleTransitions() => classic single-verb action_space. Ranged engines
    // return grid moves + shot MACROS, so aim is resolved analytically (never enters
    // the visited-set). Transitions depend on state, so they're recomputed per node.
    const defaultTrans = engine.actionSpace().map((a) => [a, [a]]);
    const startKey = engine.dedupKey();
    const visited = new Set([startKey]);
    const parent = new Map([[startKey, [null, null]]]);   // key -> [parentKey, actionSeq]
    const snapOf = new Map([[startKey, engine.snapshot()]]);
    const frontier = [[startKey, 0]]; let head = 0;
    let expanded = 0;
    while (head < frontier.length) {
      const [key, depth] = frontier[head++];
      if (depth >= depthCap) continue;
      expanded++;
      if (expanded > budget.max_expansions) return { status: "unknown", witness: null, expanded, complete: true, notes: `expansion budget ${budget.max_expansions} exhausted` };
      const snap = snapOf.get(key);
      engine.restore(snap);
      const trans = engine.oracleTransitions() || defaultTrans;
      for (const [, seq] of trans) {
        engine.restore(snap);
        let sr = null, used = seq;
        for (let j = 0; j < seq.length; j++) {
          sr = engine.step(seq[j]);
          if (sr.terminated) { used = seq.slice(0, j + 1); break; }
        }
        if (sr === null || (sr.terminated && !sr.success)) continue;   // dead end
        if (sr.truncated) continue;                                    // past horizon in TICKS
        const nkey = engine.dedupKey();
        if (visited.has(nkey)) continue;
        visited.add(nkey);
        parent.set(nkey, [key, used]);
        if (sr.success) return witnessOf(parent, nkey, expanded);
        snapOf.set(nkey, engine.snapshot());
        frontier.push([nkey, depth + 1]);
      }
    }
    return { status: "unsolvable", witness: null, expanded, complete: true, notes: "reachable state set exhausted within horizon" };
  }
  function witnessOf(parent, goalKey, expanded) {
    const seqs = []; let cur = goalKey;
    for (;;) { const [prev, seq] = parent.get(cur); if (prev === null) break; seqs.push(seq); cur = prev; }
    seqs.reverse();
    const actions = [].concat(...seqs);
    return { status: "solvable", witness: actions, expanded, depth: actions.length, complete: true, notes: `shortest solution: ${actions.length} steps` };
  }

  // ─────────────────────────────────────────────────────────────────────────
  // 5. certify — the gate  (checks/pipeline.py)
  // ─────────────────────────────────────────────────────────────────────────
  function replay(level, witness) {
    const eng = new GridEngine(level); eng.reset();
    for (let i = 0; i < witness.length; i++) {
      const sr = eng.step(witness[i]);
      if (sr.terminated && sr.success) return [true, i + 1, ""];
      if (sr.terminated && !sr.success) return [false, i + 1, "witness led to a non-winning terminal (death) state"];
      if (sr.truncated) return [false, i + 1, "witness hit horizon without winning"];
    }
    return [false, witness.length, "witness exhausted without reaching goal"];
  }
  function certify(level, budget) {
    budget = budget || BUDGET;
    const stages = []; let rejectStage = null, rejectReason = "";
    let witness = null, oracleResult = null;
    const record = (stage, passed, detail, t0) => {
      stages.push({ stage, passed, detail: detail || {}, cost_ms: Math.round((performance.now() - t0) * 10) / 10 });
      if (!passed && rejectStage === null) { rejectStage = stage; rejectReason = (detail && detail.reason) || stage; }
      return passed;
    };
    let t0 = performance.now();
    const reasons = GridEngine.validate(level);
    if (!record("static", reasons.length === 0, { reason: reasons.join("; ") }, t0)) return done(false);

    t0 = performance.now(); let engine, ok, detail;
    try { engine = GridEngine.instantiate(level); engine.reset(); engine.state(); engine.isSuccess(); ok = true; detail = {}; }
    catch (e) { ok = false; detail = { reason: "instantiate/reset raised: " + e }; }
    if (!record("instantiate", ok, detail, t0)) return done(false);

    t0 = performance.now();
    engine.reset(); const solved0 = engine.isSuccess();
    if (!record("degeneracy_pre", !solved0, solved0 ? { reason: "goal already satisfied at t=0" } : {}, t0)) return done(false);

    t0 = performance.now();
    engine.reset(); const ores = oracleSolve(engine, budget); oracleResult = ores;
    ok = ores.status === "solvable" && ores.witness !== null;
    detail = { status: ores.status, expanded: ores.expanded, notes: ores.notes };
    if (!ok) detail.reason = `oracle ${ores.status} (expanded ${ores.expanded}): ${ores.notes}`;
    if (!record("oracle", ok, detail, t0)) return done(false);

    t0 = performance.now();
    const [replayOk, replayLen, why] = replay(level, ores.witness);
    if (!record("witness_replay", replayOk, { len: replayLen, reason: why }, t0)) return done(false);
    witness = ores.witness.slice(0, replayLen);

    t0 = performance.now();
    const nStages = resolvedStages(level).length;
    const minLen = MIN_SOLUTION_LEN * nStages;
    const trivial = replayLen < minLen;
    if (!record("degeneracy_post", !trivial, trivial ? { reason: `trivial: solved in ${replayLen} < ${minLen} steps` } : { len: replayLen }, t0)) return done(false);

    return done(true);

    function done(shipped) {
      return { shipped, level, stages, witness, oracleResult, rejectStage, rejectReason, solutionLen: witness ? witness.length : 0 };
    }
  }

  // repair loop: offline, "repair" = re-materialize from a bumped seed and re-certify
  function generateAndCertify(command, seed, maxRepairs) {
    maxRepairs = maxRepairs == null ? 3 : maxRepairs;
    let attempts = 0, last = null;
    for (let i = 0; i <= maxRepairs; i++) {
      const spec = mockSpec(command, (seed | 0) + i);
      const level = materialize(spec);
      const cert = certify(level);
      last = { spec, level, cert, attempts: i };
      if (cert.shipped) { last.attempts = i; return last; }
      attempts = i + 1;
    }
    last.attempts = attempts;
    return last;
  }

  // ─────────────────────────────────────────────────────────────────────────
  // 6. GreedyPolicy — oracle-independent reactive agent  (agent/policy.py)
  // ─────────────────────────────────────────────────────────────────────────
  const MOVES = [["up", [0, -1]], ["down", [0, 1]], ["left", [-1, 0]], ["right", [1, 0]]];
  const DELTA_TO_ACTION = new Map(MOVES.map(([a, d]) => [d[0] + "," + d[1], a]));
  class GreedyPolicy {
    act(state) { try { return this._act(state); } catch (e) { return "wait"; } }
    _act(state) {
      const [W, H] = state.grid_size || [0, 0];
      const agent = this._cell(state.agent);
      if (!agent || W <= 0 || H <= 0) return "wait";
      const keyColors = new Set((state.inventory && state.inventory.key_colors) || []);
      const holdingItem = !!(state.inventory && state.inventory.holding_item);
      const blocked = this._blocked(state, keyColors);
      const [prev, dist] = this._bfs(agent, blocked, W, H);
      const subgoals = this._subgoals(state, holdingItem);
      let target = this._nearest(subgoals, dist);
      if (target) return this._firstStep(prev, agent, target);
      const keyCells = this._usefulKeys(state, keyColors);
      const keyTarget = this._nearest(keyCells, dist);
      if (keyTarget) return this._firstStep(prev, agent, keyTarget);
      return "wait";
    }
    _subgoals(state, holdingItem) {
      const sg = state.stage_goals;
      if (sg && sg.length) {
        const cells = [];
        for (const leaf of sg) {
          if (!leaf || leaf.done) continue;
          if (leaf.type === "collect_all") {
            for (const pk of state.pickups || []) if (pk && !pk.collected) { const c = this._cell(pk.pos); if (c) cells.push(c); }
          } else { const c = this._cell(leaf.target); if (c) cells.push(c); }
        }
        if (cells.length) return cells;
      }
      const objective = state.objective;
      if (objective === "pick_and_place" && !holdingItem) { const it = state.item || {}; const p = this._cell(it.pos); return p ? [p] : []; }
      if (objective === "collect_all") { const cells = []; for (const pk of state.pickups || []) if (pk && !pk.collected) { const c = this._cell(pk.pos); if (c) cells.push(c); } return cells; }
      if (objective === "pick_and_place" && holdingItem) { const t = this._cell(state.target); return t ? [t] : []; }
      const g = this._cell(state.goal); return g ? [g] : [];
    }
    _usefulKeys(state, keyColors) {
      const needed = new Set();
      for (const d of state.doors || []) { if (!d || d.open || d.button) continue; needed.add(d.color); }
      if (!needed.size) return [];
      const cells = [];
      for (const k of state.keys || []) { if (!k || k.collected) continue; if (keyColors.has(k.color)) continue; if (!needed.has(k.color)) continue; const c = this._cell(k.pos); if (c) cells.push(c); }
      return cells;
    }
    _blocked(state, keyColors) {
      const blocked = new Set();
      for (const w of state.walls || []) blocked.add(K(w));
      for (const h of state.hazards || []) blocked.add(K(h));
      for (const b of state.boxes || []) blocked.add(K(b));
      for (const e of state.enemies || []) blocked.add(K(e));
      for (const d of state.doors || []) {
        if (!d) continue; const c = this._cell(d.pos); if (!c) continue;
        if (d.open) continue;
        if (d.button) blocked.add(K(c));
        else if (keyColors.has(d.color)) continue;
        else blocked.add(K(c));
      }
      return blocked;
    }
    _bfs(start, blocked, W, H) {
      const prev = new Map([[K(start), null]]), dist = new Map([[K(start), 0]]);
      const q = [start]; let head = 0;
      while (head < q.length) {
        const c = q[head++];
        for (const [, [dx, dy]] of MOVES) {
          const n = [c[0] + dx, c[1] + dy];
          if (!inb(n, W, H)) continue; const nk = K(n);
          if (prev.has(nk) || blocked.has(nk)) continue;
          prev.set(nk, c); dist.set(nk, dist.get(K(c)) + 1); q.push(n);
        }
      }
      return [prev, dist];
    }
    _nearest(cells, dist) {
      let best = null, bestD = null;
      for (const c of cells) { const d = dist.get(K(c)); if (d == null) continue; if (bestD === null || d < bestD || (d === bestD && K(c) < K(best))) { bestD = d; best = c; } }
      return best;
    }
    _firstStep(prev, start, goal) {
      if (K(goal) === K(start)) return "wait";
      let cur = goal, parent = prev.get(K(cur));
      while (parent !== null && parent !== undefined && K(parent) !== K(start)) { cur = parent; parent = prev.get(K(cur)); }
      if (!parent || K(parent) !== K(start)) return "wait";
      return DELTA_TO_ACTION.get((cur[0] - start[0]) + "," + (cur[1] - start[1])) || "wait";
    }
    _cell(v) { if (!v) return null; try { return [v[0] | 0, v[1] | 0]; } catch (e) { return null; } }
  }

  // ─────────────────────────────────────────────────────────────────────────
  // 7. renderFrame — semantic-icon raster to a canvas ctx  (engine/grid/render.py)
  // ─────────────────────────────────────────────────────────────────────────
  const COLORS = {
    floor: "#eeeeea", grid: "#d6d6d0", wall: "#363c46", goal: "#4abb6a", key: "#f0bf4a",
    door: "#966034", door_open: "#ceb296", button: "#9660be", box: "#b0763c", target: "#46aa60",
    item: "#ce5cb4", enemy: "#96202 8".replace(" ", ""), teleport: "#5676dc", agent: "#3460d2",
  };
  COLORS.enemy = "#962028";
  function rgb(arr) { return `rgb(${arr[0]},${arr[1]},${arr[2]})`; }
  function shade(hex, k) {
    const r = parseInt(hex.slice(1, 3), 16), g = parseInt(hex.slice(3, 5), 16), b = parseInt(hex.slice(5, 7), 16);
    const shift = ((k * 47) % 120) - 60;
    const cl = (v) => Math.max(0, Math.min(255, v));
    return rgb([cl(r + shift), cl(g - shift), b]);
  }
  function renderFrame(ctx, engine, S) {
    S = S || 32;
    const lv = engine.level, W = lv.width * S, Hh = lv.height * S;
    const org = (p) => [p[0] * S, p[1] * S];
    ctx.fillStyle = COLORS.floor; ctx.fillRect(0, 0, W, Hh);
    ctx.strokeStyle = COLORS.grid; ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = 0; x <= lv.width; x++) { ctx.moveTo(x * S + 0.5, 0); ctx.lineTo(x * S + 0.5, Hh); }
    for (let y = 0; y <= lv.height; y++) { ctx.moveTo(0, y * S + 0.5); ctx.lineTo(W, y * S + 0.5); }
    ctx.stroke();
    const rectF = (x0, y0, x1, y1, c) => { ctx.fillStyle = c; ctx.fillRect(x0, y0, x1 - x0 + 1, y1 - y0 + 1); };
    const rectO = (x0, y0, x1, y1, c, w) => { ctx.strokeStyle = c; ctx.lineWidth = w || 1; ctx.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0, y1 - y0); };
    const line = (x0, y0, x1, y1, c, w) => { ctx.strokeStyle = c; ctx.lineWidth = w || 1; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); };
    const ell = (cx, cy, rx, ry, fill, stroke, w) => { ctx.beginPath(); ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2); if (fill) { ctx.fillStyle = fill; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = w || 1; ctx.stroke(); } };
    const poly = (pts, c) => { ctx.fillStyle = c; ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]); for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]); ctx.closePath(); ctx.fill(); };
    const lw = Math.max(2, S / 12 | 0);

    // floor family (terrain overlays) — drawn UNDER everything else.
    for (const c of (lv.ice || [])) { const [ox, oy] = org(c); rectF(ox + 1, oy + 1, ox + S - 2, oy + S - 2, "#bfe0ef"); line(ox + S * 0.2, oy + S * 0.35, ox + S * 0.8, oy + S * 0.35, "#8fc3dc", 1); line(ox + S * 0.2, oy + S * 0.65, ox + S * 0.8, oy + S * 0.65, "#8fc3dc", 1); }
    for (const c of (lv.mud || [])) { const [ox, oy] = org(c); rectF(ox + 1, oy + 1, ox + S - 2, oy + S - 2, "#8a6b45"); for (const [fx, fy] of [[0.34, 0.4], [0.62, 0.58], [0.46, 0.72]]) ell(ox + S * fx, oy + S * fy, S * 0.1, S * 0.07, "#6f5436"); }
    for (const w of lv.walls) { const [ox, oy] = org(w); rectF(ox, oy, ox + S - 1, oy + S - 1, COLORS.wall); const seam = "#4a525e"; line(ox, oy + S / 2, ox + S, oy + S / 2, seam); line(ox + S / 2, oy, ox + S / 2, oy + S / 2, seam); line(ox + S / 3, oy + S / 2, ox + S / 3, oy + S, seam); }
    for (const h of lv.hazards) {
      const [ox, oy] = org(h); rectF(ox + 1, oy + 1, ox + S - 2, oy + S - 2, "#be2d19");
      for (const [fx, fy, fr] of [[0.32, 0.34, 0.15], [0.66, 0.52, 0.20], [0.44, 0.74, 0.12]]) {
        const cx = ox + S * fx, cy = oy + S * fy, r = S * fr;
        ell(cx, cy, r, r, "#ff8c23"); ell(cx - r * 0.1, cy - r * 0.1, r * 0.4, r * 0.4, "#ffe278");
      }
      line(ox + 1, oy + 3, ox + S - 2, oy + 3, "#78160a", 2);
    }
    for (const tp of lv.teleporters) { for (const p of [tp.a, tp.b]) { const [ox, oy] = org(p); const cx = ox + S * 0.5, cy = oy + S * 0.5; [0.34, 0.23, 0.12].forEach((fr, i) => ell(cx, cy, S * fr, S * fr, null, i % 2 === 0 ? COLORS.teleport : "#9c7ee8", 2)); } }
    if (lv.goal) { const [ox, oy] = org(lv.goal); const px = ox + S * 0.32; line(px, oy + S * 0.18, px, oy + S * 0.86, "#5c4834", lw); poly([[px, oy + S * 0.2], [px, oy + S * 0.52], [ox + S * 0.8, oy + S * 0.36]], COLORS.goal); }
    if (lv.target) { const [ox, oy] = org(lv.target); const cx = ox + S * 0.5, cy = oy + S * 0.5, r = S * 0.3; ell(cx, cy, r, r, null, COLORS.target, 2); line(cx - r, cy, cx + r, cy, COLORS.target); line(cx, cy - r, cx, cy + r, COLORS.target); }
    lv.keys.forEach((k, i) => { if (engine.keys_collected.has(i)) return; const [ox, oy] = org(k.pos); const col = shade(COLORS.key, k.color); const r = S * 0.17, cx = ox + S * 0.33, cy = oy + S * 0.5; ell(cx, cy, r, r, null, col, lw); line(cx + r * 0.6, cy, ox + S * 0.82, cy, col, lw); line(ox + S * 0.68, cy, ox + S * 0.68, cy + S * 0.16, col, lw); line(ox + S * 0.82, cy, ox + S * 0.82, cy + S * 0.16, col, lw); });
    lv.doors.forEach((dr, i) => { const [ox, oy] = org(dr.pos); const isOpen = engine.doors_open.has(i); if (isOpen) { rectO(ox + 3, oy + 2, ox + S - 4, oy + S - 3, COLORS.door_open, 2); line(ox + S - 8, oy + 3, ox + S - 8, oy + S - 4, COLORS.door_open, 2); return; } const col = shade(COLORS.door, dr.color); rectF(ox + 3, oy + 2, ox + S - 4, oy + S - 2, col); rectO(ox + 6, oy + 5, ox + S - 7, oy + S - 5, "#1c1208", 1); const ky = oy + S * 0.5; ell(ox + S - 9, ky, 2, 2, "#f4de78"); });
    for (const b of lv.buttons) { const [ox, oy] = org(b); rectF(ox + 4, oy + 4, ox + S - 5, oy + S - 5, "#5c5c70"); ell(ox + S * 0.5, oy + S * 0.5, S * 0.22, S * 0.22, COLORS.button); }
    lv.pickups.forEach((p, i) => { if (engine.pickups_collected.has(i)) return; const [ox, oy] = org(p); const cx = ox + S * 0.5, cy = oy + S * 0.5, r = S * 0.28; ell(cx, cy, r, r, "#f2c642", "#b68e28", 2); ell(cx, cy, r * 0.55, r * 0.55, null, "#b68e28", 1); });
    for (const bx of engine.boxes) { const [ox, oy] = org(bx); rectF(ox + 3, oy + 3, ox + S - 4, oy + S - 4, COLORS.box); rectO(ox + 3, oy + 3, ox + S - 4, oy + S - 4, "#784e24", 2); line(ox + 3, oy + 3, ox + S - 4, oy + S - 4, "#784e24", 2); line(ox + S - 4, oy + 3, ox + 3, oy + S - 4, "#784e24", 2); }
    if (engine.item_pos !== null && !engine.item_placed) { const [ox, oy] = org(engine.item_pos); rectF(ox + 5, oy + 5, ox + S - 6, oy + S - 6, COLORS.item); line(ox + S * 0.5, oy + 5, ox + S * 0.5, oy + S - 6, "#ffdef2", 2); line(ox + 5, oy + S * 0.5, ox + S - 6, oy + S * 0.5, "#ffdef2", 2); }
    engine.enemyPositions().forEach((e, i) => {
      const [ox, oy] = org(e);
      if (engine.neutralized && engine.neutralized.has("e:" + i)) {   // downed guard: faded X
        rectO(ox + 4, oy + 4, ox + S - 5, oy + S - 5, "#8a8a8a", 1);
        line(ox + 6, oy + 6, ox + S - 6, oy + S - 6, "#8a8a8a", 2); line(ox + S - 6, oy + 6, ox + 6, oy + S - 6, "#8a8a8a", 2); return;
      }
      ell(ox + S * 0.5, oy + S * 0.55, S * 0.42, S * 0.42, COLORS.enemy); for (const fx of [0.32, 0.5, 0.68]) poly([[ox + S * (fx - 0.09), oy + 8], [ox + S * fx, oy + 1], [ox + S * (fx + 0.09), oy + 8]], COLORS.enemy); for (const ex of [0.38, 0.62]) { ell(ox + S * ex, oy + S * 0.46, 3, 3, "#fff"); ell(ox + S * ex, oy + S * 0.46, 1, 1, "#000"); }
    });
    // aim-and-shoot: remote switches, the aim reticle, and the fired ray.
    (lv.switches || []).forEach((s, i) => {
      const [ox, oy] = org(s.pos); const cx = ox + S * 0.5, cy = oy + S * 0.5;
      const down = engine.neutralized && engine.neutralized.has("s:" + i);
      rectF(ox + 4, oy + 4, ox + S - 5, oy + S - 5, down ? "#3d5a3d" : "#6b3d3d");
      ell(cx, cy, S * 0.2, S * 0.2, down ? "#66c266" : "#e05a5a", "#201010", 2);
    });
    if (engine._hasRanged) {
      const [ax, ay] = engine.aim; const [gx, gy] = org(engine.agent);
      const acx = gx + S * 0.5, acy = gy + S * 0.5;
      // the fired ray: raycast along the current aim to the first target/wall/edge.
      const hit = raycast(engine.agent, engine.aim, engine._walls, engine._targetCells(), lv.width, lv.height);
      const g = gcd(Math.abs(ax), Math.abs(ay)) || 1; const rx = ax / g, ry = ay / g;
      let end;
      if (hit) end = [hit[0] * S + S * 0.5, hit[1] * S + S * 0.5];
      else end = [acx + rx * S * 1.4, acy + ry * S * 1.4];
      line(acx, acy, end[0], end[1], "rgba(230,90,90,0.65)", 2);        // aim ray
      ell(end[0], end[1], S * 0.14, S * 0.14, null, "rgba(230,90,90,0.9)", 2);  // reticle
    }
    { const [ox, oy] = org(engine.agent); const cx = ox + S * 0.5, cy = oy + S * 0.5, r = S * 0.32; ell(cx, cy, r, r, COLORS.agent, "#14286e", 2); for (const ex of [0.4, 0.6]) { ell(ox + S * ex, oy + S * 0.44, 3, 3, "#fff"); ell(ox + S * ex, oy + S * 0.44, 1, 1, "#141e3c"); } if (engine.holding_item) rectF(cx - 4, cy + 3, cx + 4, cy + 10, COLORS.item); }
  }

  window.CG = {
    OBJ, TPL, ACTIONS, DELTA, BUDGET,
    mockSpec, materialize, deriveMechanics, resolvedStages,
    GridEngine, validateLevel, oracleSolve, certify, generateAndCertify,
    GreedyPolicy, renderFrame, RNG, stableSeed,
    aimFromDelta, aimVerbsTo,
  };
})();

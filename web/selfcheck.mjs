// selfcheck.mjs — headless parity check for web/certgym.js (no rendering).
// Run: node web/selfcheck.mjs   (from repo root)
//
// Loads the browser IIFE under a minimal shim, then for each prompt over
// seeds 0..5 builds+certifies an env and asserts the witness replays to a win
// on a FRESH GridEngine. Prints a per-prompt PASS/FAIL table.
import { readFileSync } from "node:fs";
import { performance } from "node:perf_hooks";

globalThis.window = globalThis;
globalThis.performance = performance;
const src = readFileSync(new URL("./certgym.js", import.meta.url), "utf8");
(0, eval)(src); // indirect eval -> runs in global scope -> window.CG = {...}
const CG = globalThis.CG;
if (!CG) throw new Error("certgym.js did not define window.CG");

const SEEDS = [0, 1, 2, 3, 4, 5];

// prompt, isClassic(regression) vs mechanic(headline), and a "must contain" mechanic tag
const PROMPTS = [
  ["a twisty maze to the exit", "classic", null],
  ["find the key to unlock the door then reach the exit", "classic", "doors_keys"],
  ["step on the button to open the gate then reach the exit", "classic", "buttons"],
  ["push the crate box out of the way to reach the exit", "classic", "boxes"],
  ["dodge the deadly lava to reach the exit", "classic", "hazards"],
  ["collect all the gems then reach the exit", "classic", "pickups"],
  ["carry the package to the drop point", "classic", "carry"],
  ["use the teleporter portal to reach the exit", "classic", "teleporters"],
  ["sneak past the patrolling guard to the exit", "classic", "enemies"],
  ["a hunter chases you to the exit", "classic", "chaser"],
  ["cross the icy slippery frozen ice to the exit", "ice", "ice"],
  ["slog through the muddy swamp bog to the exit", "mud", "mud"],
  ["shoot the switch then reach the exit", "aim-shoot", "switch"],
  ["shoot the guard then reach the exit", "aim-shoot", "guard"],
  ["shoot the patrolling guard then reach the exit", "aim-shoot", "guard"],
];

function replayWins(level, witness) {
  const eng = new CG.GridEngine(level);
  eng.reset();
  for (const a of witness) {
    const sr = eng.step(a);
    if (sr.terminated && sr.success) return true;
    if (sr.terminated && !sr.success) return false;
    if (sr.truncated) return false;
  }
  return false;
}

let allPass = true;
const rows = [];
for (const [prompt, kind, mech] of PROMPTS) {
  let shipped = 0, replayed = 0, tried = 0;
  let sampleLen = null, sampleMech = null, err = null;
  for (const seed of SEEDS) {
    tried++;
    try {
      const r = CG.generateAndCertify(prompt, seed, 3);
      if (r.cert.shipped) {
        shipped++;
        const ok = replayWins(r.cert.level, r.cert.witness);
        if (ok) {
          replayed++;
          if (sampleLen === null) {
            sampleLen = r.cert.witness.length;
            sampleMech = CG.deriveMechanics(r.cert.level).join(",");
          }
        }
      }
    } catch (e) {
      err = String(e && e.stack ? e.stack.split("\n").slice(0, 3).join(" | ") : e);
    }
  }
  // a prompt PASSES if >=1 tried seed both ships and replays; mechanic prompts
  // must additionally show their tag in the shipped level's mechanics.
  const mechOk = mech == null || (sampleMech != null && sampleMech.split(",").some((m) =>
    m === mech || (mech === "switch" && (m === "ranged" || m === "switch")) ||
    (mech === "guard" && (m === "shoot_guard" || m === "ranged" || m === "enemies" || m === "chaser"))));
  const pass = replayed >= 1 && mechOk;
  if (!pass) allPass = false;
  rows.push({ prompt, kind, shipped, replayed, tried, sampleLen, sampleMech, mechOk, pass, err });
}

// soundness: an already-solved construction returns SOLVABLE with an empty witness;
// an unhittable ranged construction (target boxed off) returns UNSOLVABLE.
let soundNotes = [];
try {
  // agent already on goal -> degeneracy_pre should reject, oracle would say solved@0
  const lvSolved = {
    width: 6, height: 6, agent_start: [1, 1], walls: [], hazards: [], goal: [1, 1],
    keys: [], doors: [], buttons: [], pickups: [], item: null, target: null,
    boxes: [], enemies: [], teleporters: [], ice: [], mud: [], switches: [],
    shoot_enemies: false, aim_max: 5,
    objective: { type: "reach_goal", count: null, ref: null }, stages: [],
    reward: { sparse_goal_value: 1.0, hazard_penalty: -1.0, step_penalty: -0.01, progress_weight: 0.1 },
    horizon: 100, seed: 0,
  };
  const eng = new CG.GridEngine(lvSolved);
  const res = CG.oracleSolve(eng, CG.BUDGET);
  soundNotes.push(`already-solved -> ${res.status} (witness len ${res.witness ? res.witness.length : "n/a"})`);
  if (res.status !== "solvable" || (res.witness && res.witness.length !== 0)) allPass = false;

  // unhittable switch: a switch walled in on all 8 neighbors -> no ray reaches it
  // (any ray must enter via an adjacent wall) -> SHOOT_TARGET stage impossible -> UNSOLVABLE.
  const walls = [];
  for (let x = 0; x < 7; x++) for (let y = 0; y < 7; y++) if (x === 0 || y === 0 || x === 6 || y === 6) walls.push([x, y]);
  for (const c of [[2, 2], [3, 2], [4, 2], [2, 3], [4, 3], [2, 4], [3, 4], [4, 4]]) walls.push(c);
  const lvUnhit = {
    width: 7, height: 7, agent_start: [1, 1], walls, hazards: [], goal: [5, 5],
    keys: [], doors: [{ pos: [1, 3], color: 0, button_controlled: false, switch_controlled: true }],
    buttons: [], pickups: [], item: null, target: null, boxes: [], enemies: [],
    teleporters: [], ice: [], mud: [], switches: [{ pos: [3, 3], ref: 0 }],
    shoot_enemies: false, aim_max: 5,
    objective: { type: "reach_goal", count: null, ref: null },
    stages: [[{ type: "shoot_target", count: null, ref: 0 }], [{ type: "reach_goal", count: null, ref: null }]],
    reward: { sparse_goal_value: 1.0, hazard_penalty: -1.0, step_penalty: -0.01, progress_weight: 0.1 },
    horizon: 200, seed: 0,
  };
  const eng2 = new CG.GridEngine(lvUnhit);
  const res2 = CG.oracleSolve(eng2, CG.BUDGET);
  soundNotes.push(`walled-in switch -> ${res2.status}`);
  if (res2.status !== "unsolvable") allPass = false;
} catch (e) {
  soundNotes.push("SOUNDNESS THREW: " + e);
  allPass = false;
}

// ── aim suite: the mouse-delta channel, HUMAN side ────────────────────────
// The page maps a cursor to an integer aim and dials it with free aim_* verbs. That math
// lives in certgym.js precisely so it can be proven HERE, against the real engine, with
// no DOM. If it's wrong, clicking a switch silently shoots somewhere else.
const aimRows = [];
function aimCheck(name, fn) {
  let ok = false, note = "";
  try { note = fn() || ""; ok = true; } catch (e) { note = String(e && e.message || e); }
  if (!ok) allPass = false;
  aimRows.push({ name, ok, note });
}
const K = 5;
const eq = (a, b) => a && b && a[0] === b[0] && a[1] === b[1];
const must = (c, m) => { if (!c) throw new Error(m); };

aimCheck("cardinals + diagonal", () => {
  must(eq(CG.aimFromDelta([4, 4], [9.5, 4.5], K), [5, 0]), "right");
  must(eq(CG.aimFromDelta([4, 4], [4.5, -0.5], K), [0, -5]), "up");
  must(eq(CG.aimFromDelta([4, 4], [-0.5, 4.5], K), [-5, 0]), "left");
  must(eq(CG.aimFromDelta([4, 4], [4.5, 9.5], K), [0, 5]), "down");
  must(eq(CG.aimFromDelta([4, 4], [9.5, 9.5], K), [5, 5]), "down-right");
  return "N/E/S/W + diagonal exact";
});

aimCheck("dead-zone -> null (never [0,0])", () => {
  must(CG.aimFromDelta([4, 4], [4.5, 4.5], K) === null, "cursor on agent must yield null");
  return "cursor on the agent holds the current aim";
});

aimCheck("ring invariant over 360 angles", () => {
  for (let d = 0; d < 360; d++) {
    const r = (d * Math.PI) / 180;
    const a = CG.aimFromDelta([6, 6], [6.5 + 3 * Math.cos(r), 6.5 + 3 * Math.sin(r)], K);
    must(a !== null, `null at ${d}deg`);
    must(!(a[0] === 0 && a[1] === 0), `[0,0] at ${d}deg — raycast would reject it`);
    must(Math.max(Math.abs(a[0]), Math.abs(a[1])) === K, `off-ring at ${d}deg: ${a}`);
  }
  return "every angle lands on the ring of radius " + K;
});

aimCheck("aimVerbsTo: no-op + bounded", () => {
  must(CG.aimVerbsTo([1, 0], [1, 0], K).length === 0, "same aim must emit nothing");
  for (let x = -K; x <= K; x++) for (let y = -K; y <= K; y++) {
    must(CG.aimVerbsTo([-K, -K], [x, y], K).length <= 4 * K, "unbounded dial");
  }
  return "no traffic when already aimed; <= 4*aimMax verbs";
});

// The money test: drive the REAL engine with the dialled verbs.
const rangedLv = {
  width: 9, height: 9, agent_start: [1, 1],
  walls: (() => { const w = []; for (let x = 0; x < 9; x++) for (let y = 0; y < 9; y++) if (x === 0 || y === 0 || x === 8 || y === 8) w.push([x, y]); return w; })(),
  hazards: [], goal: [7, 7], keys: [], doors: [], buttons: [], pickups: [], item: null,
  target: null, boxes: [], enemies: [], teleporters: [], ice: [], mud: [],
  switches: [{ pos: [5, 3], ref: 0 }], shoot_enemies: false, aim_max: K,
  objective: { type: "reach_goal", count: null, ref: null }, stages: [],
  reward: { sparse_goal_value: 1.0, hazard_penalty: -1.0, step_penalty: -0.01, progress_weight: 0.1 },
  horizon: 200, seed: 0,
};

aimCheck("dial round-trip vs the real engine (aim is FREE)", () => {
  let n = 0;
  for (let cx = -K; cx <= K; cx++) for (let cy = -K; cy <= K; cy++) {
    if (cx === 0 && cy === 0) continue;
    const e = new CG.GridEngine(rangedLv); e.reset();
    CG.aimVerbsTo(e.aim, [cx, cy], K).forEach((v) => e.step(v));   // dial to an arbitrary cur
    for (let tx = -K; tx <= K; tx += 2) for (let ty = -K; ty <= K; ty += 2) {
      if (tx === 0 && ty === 0) continue;
      const t0 = e.t;
      const verbs = CG.aimVerbsTo(e.aim, [tx, ty], K);
      verbs.forEach((v) => e.step(v));
      must(eq(e.aim, [tx, ty]), `dial landed on ${e.aim}, wanted ${[tx, ty]}`);
      must(e.t === t0, `aim cost ${e.t - t0} ticks — aim MUST be free`);
      n++;
    }
  }
  return n + " dials land exactly, zero ticks spent";
});

aimCheck("click-hits-what-you-see (mouse -> aim -> FIRE)", () => {
  const e = new CG.GridEngine(rangedLv); e.reset();
  // put the cursor on the switch's centre, exactly as the page does
  const aim = CG.aimFromDelta(e.agent, [5.5, 3.5], K);
  must(aim !== null, "no aim toward the switch");
  CG.aimVerbsTo(e.aim, aim, K).forEach((v) => e.step(v));
  const sr = e.step("fire");
  must(sr.event === "shoot", `FIRE at the switch produced '${sr.event}', not 'shoot'`);
  must(e.neutralized.has("s:0"), "the switch survived a shot aimed straight at it");
  return "aiming at the switch and firing HITS the switch";
});

aimCheck("B1: fire on a NON-ranged level cannot throw", () => {
  const plain = { ...rangedLv, switches: [], shoot_enemies: false };
  const e = new CG.GridEngine(plain); e.reset();
  must(e.actionSpace().indexOf("fire") === -1, "non-ranged must not advertise fire");
  const sr = e.step("fire");           // pre-fix: TypeError on DELTA['fire']
  must(sr.event === "wait", `expected a no-op 'wait', got '${sr.event}'`);
  return "illegal verb is a no-op, matching Python's Action.delta -> (0,0)";
});

// ---- print table ----
const pad = (s, n) => String(s).padEnd(n);
console.log("\n" + pad("PROMPT", 52) + pad("KIND", 11) + pad("SHIP", 7) + pad("REPLAY", 8) + pad("LEN", 6) + "MECHANICS");
console.log("-".repeat(120));
for (const r of rows) {
  const flag = r.pass ? "PASS " : "FAIL ";
  console.log(
    flag + pad(r.prompt.slice(0, 46), 47) +
    pad(r.kind, 11) + pad(`${r.shipped}/${r.tried}`, 7) +
    pad(`${r.replayed}/${r.tried}`, 8) + pad(r.sampleLen == null ? "-" : r.sampleLen, 6) +
    (r.sampleMech || (r.err ? "ERR:" + r.err : "(none shipped)"))
  );
}
console.log("-".repeat(120));
console.log("Soundness:");
for (const n of soundNotes) console.log("  - " + n);
console.log("-".repeat(120));
console.log("Aim (mouse-delta, human side):");
for (const r of aimRows) console.log(`  ${r.ok ? "PASS" : "FAIL"}  ${pad(r.name, 46)} ${r.note}`);
console.log("-".repeat(120));
console.log(allPass ? "RESULT: ALL-PASS" : "RESULT: FAIL");
process.exit(allPass ? 0 : 1);

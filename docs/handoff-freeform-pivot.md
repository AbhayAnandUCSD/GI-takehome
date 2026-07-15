# Handoff — the freeform pivot (what's done, what's next)

**Decision (measured):** LLM **freeform** generation (the model draws the ASCII level + a conversational
verify loop against the certify gate) is now the **default/main generator** — it beat the knob path
**97% vs 73% coherent** on the same 30 prompts / same model (gpt-5.6-terra). The knob path loses because
the LLM drops mechanics when translating a prompt into typed knobs; freeform draws the mechanic directly
so it can't "forget" it.

## ✅ Done (this branch, uncommitted)
- `web/server.py::generate` **dispatches**: `offline:false` → `generate_and_certify_freeform`
  (default model `gpt-5.6-terra`, `OPENAI_MODEL` overrides); `offline:true` → the deterministic knob path
  (`_generate_offline`, kept for endpoint tests + no-key fallback). Frontend (`web/index.html`) auto-sends
  `offline:false` and defaults the engine to the LLM path when `/api/health` reports a key.
  **`python -m certgym.web` → http://127.0.0.1:8000 works end-to-end.**
- `cli.py::run_single` (`--command`, `--repl`) → freeform; `--offline`/no-key prints a clear error (no
  offline path for the CLI). The knob-only flags (`--batch --sweep-budget --bakeoff --vision-eval
  --hybrid-analysis --demo`) still dispatch to their pipelines for now (archive them in #2 below).
- **Turret aim-tool** (`freeform.py::_verify_ranged`): runs the deterministic ray/LOS solver and feeds a
  *specific* critique ("switch at r,c can't be shot — a wall blocks every line; open a clear sight-lane")
  into the verify loop. Shooting *variety* (snipe/turret/shoot-guard) went flaky → **3/3**. Realness
  guidance added to `FREEFORM_SYSTEM` (no key-next-to-door, boxes must push).

---

## #1 — Make the requirement extractor LLM-based (the one architectural fix)

**Why:** the coherence gate proves each *requested* mechanic is load-bearing. Its answer-key —
"what did the user ask for?" — comes from `requirements/extract.py`, which is **keyword/substring based**
and misreads nuance (e.g. *"a switch sealed behind lava opens the gate"* → it extracts `button_gates_door`
+ `hazard_present` instead of `shoot_target`, so it rejects a *correct* shoot-switch level). This is the
last brittle keyword parser, and it lives in the part we keep (the gate), so it bites freeform too.

**The split to preserve (this is the whole point):**
| step | who | note |
|---|---|---|
| command → typed requirement list | **LLM** (new) | intent understanding |
| PROOF each requirement is load-bearing (ablate the Level, re-run the complete BFS oracle) | **deterministic** (unchanged) | `checks/coherence.py::audit_coherence` — do **not** touch |

The LLM only decides **what** to check; the certification rigor (BFS ablation) stays deterministic.

**Interface to keep identical** (so `checks/coherence.py` is untouched):
- `extract(command: str, substrate=Substrate.GRID) -> RequirementDAG`
- `RequirementDAG.requirements: List[Requirement]`; `Requirement(kind: RequirementKind, load_bearing: bool,
  unsatisfiable: bool, count: Optional[int], note: str)`.
- `RequirementKind` values: `SHOOT_TARGET, BUTTON_GATES_DOOR, KEY_GATES_DOOR, BOX_PUSH, HAZARD_PRESENT,
  CHASE_ENEMY, PATROL_ENEMY, TELEPORTER_USED, ICE_PRESENT, MUD_PRESENT, COLLECT_N, CARRY_ITEM, MULTI_ROOM,
  REACH_GOAL`.

**Implementation sketch:** in `extract()`, when a key is available, call `LLMClient.structured(...)` with a
JSON schema whose `requirements[].kind` is an **enum of the RequirementKind values** + booleans
`load_bearing`, `unsatisfiable`, optional `count`. Low temp for near-determinism. Map the JSON straight
onto `Requirement`/`RequirementDAG`. Give the model the same domain notes the keyword version encodes
(e.g. "a *switch* is shot, not pressed; 'cross the lava' = wanting to walk on lava = `unsatisfiable`;
lava that only *seals* a switch is part of `shoot_target`, not a separate `hazard_present`").

**⚠️ Gotcha — keep the keyword extractor as the OFFLINE FALLBACK, do NOT archive it.** The certify gate
(hence the extractor) runs in the **test suite with no key**. So `extract()` must fall back to the current
keyword logic when `not client.available`. Rename the current body to `_extract_keyword(...)` and dispatch:
LLM when online, keyword when offline. Cache per command (a dict) so repeated calls in the verify loop
don't re-hit the API. Add a test that a few nuanced prompts extract the right kinds (mock the LLM).

---

## #2 — Archive the knob/mock path (execution plan)

**KEEP — substrate freeform + the gate depend on:** `engine/` (incl. `grid/generators.py` — freeform
reuses ~10 geometry helpers — and `compose.py::materialize`, used by core-test fixtures), `checks/`,
`oracle/`, `dsl/`, `requirements/extract.py` (keyword = offline fallback, see #1), `recording/`, `metrics/`,
`theme/`, `config.py`, `generation/{freeform,llm_client,feedback,usage}.py`.

**ARCHIVE → gitignored `/archive/knob-path/`:**
- `generation/generator.py` (LLM→typed-knobs — freeform replaces it).
- knob-metrics/experiment pipelines: `pipeline/{run_batch,sweep,library_sweep,vision_eval,report,freeform_bakeoff}.py`
  (their metrics — `coverage`, `spec_distance`, budget sweep — are **spec-based**, measuring the retired path).
- scripts: `scripts/{build_gold,build_artifact,knob_showcase}.py`.
- tests of the archived code: `tests/{test_generation_coherence,test_library_sweep,test_report}.py`.

**⚠️ OPEN DECISION — `generation/mock.py` + `repair.py`.** They're the deterministic **offline** path.
`server.py::_generate_offline` + `tests/test_web.py` + 5 tests in `tests/test_core.py` (the `mock_spec`
ones) depend on them, and they let `pytest` run with **no API key**. **Recommended:** *keep* `mock.py` +
`materialize` + `repair.py` as the demoted offline/test substrate (not user-facing — CLI/web default is
freeform). If you insist on archiving them: also (a) delete `server.py::_generate_offline` + rewrite
`test_web.py` to test freeform with a mocked LLM, and (b) remove the 5 `mock_spec` tests from `test_core.py`.

**Coupling knots to untie before/with the move:**
1. `cli.py::main()` lazy-imports the knob pipelines in the `--batch/--sweep-budget/--bakeoff/--vision-eval/
   --hybrid-analysis/--demo` branches → drop those flags+branches (or repoint `--batch` at a small freeform
   batch). `commands.txt` can stay.
2. `pipeline/vision_eval.py` imports `_slug` from `freeform_bakeoff.py` — both archived together, fine.
3. `scripts/build_gold.py`/`build_artifact.py` import `library_sweep`/`report` — archived together, fine.

**Safe order:** untie the cli branches (1) → `git mv` the ARCHIVE list into `/archive/knob-path/` →
run `pytest -q` → fix any red (should only be the KEEP-vs-archive `mock` decision above) → update
`README.md` + `CLAUDE.md` command examples to freeform-first. **`pytest -q` green is the gate.**

## #3 remaining — after the archive
Rewrite `README.md` around freeform-first (text → the model draws → 8-stage certify+coherence gate →
play), note the demo is **localhost-only** (`python -m certgym.web`, needs a key), and clean the PR.

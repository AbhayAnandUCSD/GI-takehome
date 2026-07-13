# Environment library

Two things live here, per the design: a curated **gold set** (one demoable exemplar
per mechanic type) and the full **random sweep** (kept in `outputs/`, git-ignored
because it's ~400 folders).

## `gold/` — the curated gold set (one per type)

Each subfolder is one **LLM-generated, certified, coherence-*enforced*** env — the
coherence gate is on, so every one of these **honors its prompt** (each requested
mechanic is load-bearing, proven by ablation). Open any folder:

```
gold/<slug>__seed<N>/
  spec.json        the EnvSpec (intent)
  level.txt/png    the materialized world (ASCII + rendered frame)
  witness.json     the oracle's proof solution
  coherence.json   requirement DAG + per-requirement load-bearing verdict
  play.gif         side-by-side: oracle proof | agent
  README.md        prompt · the HYPOTHESIS it tests · theme skin · verdict table
```

Spans the fixes (`keydoor-maze`, `push-box-exit`, `dodge-lava`, `two-gate-quest`,
`teleporter-exit`, `avoid-guards`, `collect-gems`, `carry-package`, staged quests)
and all three substrates (grid / heading / platformer).

## The full random sweep

`python scripts/llm_sweep.py outputs/library_gated gpt-4.1-mini 25 2` regenerates
the ~458-env random sweep with the gate enforced (100% of shipped grid envs
coherent, 0 cosmetic mechanics). Regenerate the gold set with
`python scripts/gif_library.py`, and the dashboard with
`python scripts/build_artifact.py library/gold docs/coherence_report.html outputs/library_gated outputs/library_llm_baseline`.

See `docs/coherence_findings.md` for the aggregate numbers and
`docs/superpowers/specs/2026-07-13-coherence-audit-design.md` for the design.

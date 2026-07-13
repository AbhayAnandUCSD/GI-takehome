# Environment library (curated, demoable)

Each subfolder is one **LLM-generated, certified** environment. It is the full
provenance of a single world — you can open any folder and see what was asked,
what was built, the oracle's proof, the agent playing it, and **whether each
requested mechanic is actually load-bearing**.

```
<slug>__seed<N>/
  spec.json        the EnvSpec the LLM emitted (intent)
  level.txt/png    the materialized world (ASCII + rendered frame)
  witness.json     the oracle's proof solution (action list)
  coherence.json   requirement DAG + per-requirement load-bearing verdict
  play.gif         side-by-side: oracle proof (left) | agent (right)
  README.md        prompt · the HYPOTHESIS it tests · theme skin · verdict table
```

This is a **curated** set spanning the fix win (`keydoor-maze` — the key is now
required), the honest remaining bugs (`push-box-exit`, `robber-chase`,
`avoid-guards` — cosmetic), and all three substrates (grid / heading / platformer).
Regenerate or scale it with:

```bash
python scripts/gif_library.py                                  # this curated set
python scripts/llm_sweep.py outputs/lib gpt-4.1-mini 40 2      # the full corpus sweep
python scripts/build_artifact.py library docs/report.html outputs/lib  # the HTML dashboard
```

See `docs/coherence_findings.md` for the aggregate findings and
`docs/superpowers/specs/2026-07-13-coherence-audit-design.md` for the design.

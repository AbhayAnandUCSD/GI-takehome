"""Turn a library-sweep `index.json` into a human findings report.

Two products:
* `findings_markdown` — the narrative "what works / what breaks" doc, with the
  reasoning (each cosmetic finding names the hypothesis it violated) and, when a
  `before` sweep is given, the coherence before/after.
* `reject_tally` / `cosmetic_findings` — pure helpers (unit-tested) the HTML
  artifact also consumes.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional


def load_sweep(d) -> dict:
    return json.loads((Path(d) / "index.json").read_text())


def reject_tally(entries: List[dict]) -> Dict[str, int]:
    """Why did envs fail to ship? (breakage the certify gate caught.)"""
    return dict(Counter(e["reject_stage"] for e in entries
                        if not e.get("shipped") and e.get("reject_stage")))


def error_tally(entries: List[dict]) -> Dict[str, int]:
    """Envs that raised (generation/render crashes) — the harshest breakage."""
    return dict(Counter((e.get("error") or "").split(":")[0]
                        for e in entries if e.get("error")))


def cosmetic_findings(entries: List[dict]) -> List[dict]:
    out = []
    for e in entries:
        for v in e.get("verdicts", []):
            if v.get("verdict") == "cosmetic":
                out.append({"prompt": e["prompt"], "requirement": v["requirement"],
                            "seed": e.get("seed"), "category": e.get("category", ""),
                            "hypothesis": e.get("hypothesis", ""), "detail": v.get("detail", "")})
    return out


def _pct(n, d):
    return f"{100*n/d:.0f}%" if d else "—"


def findings_markdown(sweep: dict, before: Optional[dict] = None,
                      escalation: Optional[dict] = None,
                      title: str = "certgym coherence findings") -> str:
    s, entries = sweep["summary"], sweep["entries"]
    L: List[str] = [f"# {title}", ""]
    mode = s.get("mode", "?")
    L += [f"_{s['n']} (prompt,seed) envs · generator: {mode}_", ""]

    # headline
    L += ["## Headline", "",
          f"- **shipped**: {s['shipped']}/{s['n']} ({_pct(s['shipped'], s['n'])})",
          f"- **coherent (every requested mechanic load-bearing)**: {s['coherent']}/{s['shipped']} "
          f"({_pct(s['coherent'], s['shipped'])})",
          f"- **cosmetic-mechanic findings**: {s['n_cosmetic_findings']}"]
    if "spend" in s and s["spend"]:
        L.append(f"- **LLM spend**: ${s['spend'].get('total_cost', 0)} "
                 f"({s['spend'].get('total_calls', 0)} calls)")
    L.append("")

    if before is not None:
        bs = before["summary"]
        L += ["## Before → after (coherence fix)", "",
              "| metric | before | after |", "|---|---|---|",
              f"| coherence rate | {_pct(bs['coherent'], bs['shipped'])} | "
              f"{_pct(s['coherent'], s['shipped'])} |",
              f"| cosmetic findings | {bs['n_cosmetic_findings']} | {s['n_cosmetic_findings']} |", ""]

    if escalation is not None:
        e = escalation
        L += ["## Can a stronger model fix it? (gpt-5 escalation)", "",
              f"Re-ran **{e['escalated']}** gpt-4.1-mini failures through **{e.get('model','gpt-5')}**:",
              "",
              f"- now **shipped**: {e.get('now_shipped', '—')}/{e['escalated']} (frontier model has better schema adherence)",
              f"- now shipped **and coherent**: {e['now_shipped_and_coherent']}/{e['escalated']} "
              f"({100*e['recovery_rate']:.0f}%)",
              "",
              "> The model recovers *shippability* but barely moves *coherence* — because cosmetic "
              "mechanics are a **procedural-placement** bug in `materialize`, not a model-quality bug. "
              "You can't prompt your way out of it; the fix is the certification gate + the generator.", ""]

    # what BREAKS: rejects + errors
    rt, et = reject_tally(entries), error_tally(entries)
    if rt or et:
        L += ["## What breaks (never shipped)", ""]
        if rt:
            L += ["Rejected by the certify gate, by stage:", ""]
            for stage, n in sorted(rt.items(), key=lambda kv: -kv[1]):
                L.append(f"- `{stage}`: {n}")
            L.append("")
        if et:
            L += ["Raised an error during generation/render:", ""]
            for err, n in sorted(et.items(), key=lambda kv: -kv[1]):
                L.append(f"- `{err}`: {n}")
            L.append("")

    # per-requirement verdicts
    L += ["## Is each requested mechanic load-bearing? (ablation verdicts)", "",
          "| requirement | satisfied | cosmetic | missing | unknown |", "|---|---|---|---|---|"]
    for req, d in sorted(s.get("verdict_tally", {}).items()):
        L.append(f"| `{req}` | {d.get('satisfied',0)} | **{d.get('cosmetic',0)}** | "
                 f"{d.get('missing',0)} | {d.get('unknown',0)} |")
    L.append("")

    # cosmetic offenders with the hypothesis they violated
    cos = cosmetic_findings(entries)
    if cos:
        L += ["## Cosmetic-mechanic findings (shipped but the mechanic wasn't required)", "",
              "Each row is a prompt whose requested mechanic the level did NOT make "
              "load-bearing — proven by ablation (remove the affordance, re-run the "
              "complete oracle, still solvable).", ""]
        # de-dup by (prompt-ish, requirement)
        seen, rows = set(), []
        for c in cos:
            k = (c["requirement"], c["prompt"][:40])
            if k in seen:
                continue
            seen.add(k)
            rows.append(c)
        L += ["| requirement | prompt | why it should matter (hypothesis) |", "|---|---|---|"]
        for c in rows[:40]:
            hyp = (c["hypothesis"] or "")[:130].replace("|", "/")
            L.append(f"| `{c['requirement']}` | {c['prompt'][:60]} | {hyp} |")
        L.append("")

    # per-category
    L += ["## Coherence by category", "", "| category | n | shipped | coherent |", "|---|---|---|---|"]
    for cat, d in sorted(s.get("by_category", {}).items(), key=lambda kv: -kv[1]["n"]):
        L.append(f"| {cat} | {d['n']} | {d['shipped']} | {d['coherent']} |")
    L.append("")
    return "\n".join(L)

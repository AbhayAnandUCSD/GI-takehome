"""Render certification metrics as clean GitHub-flavoured markdown.

Pure formatting: takes the already-computed FunnelStats + coverage/distance dicts
+ agent stats and returns a single markdown string (a report you can paste into a
PR, an issue, or a README).
"""

from __future__ import annotations

from typing import Dict, Optional

from .funnel import STAGE_ORDER, FunnelStats


def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def render_markdown(
    funnel: FunnelStats,
    cov: Dict[str, object],
    dist: Dict[str, float],
    agent_stats: Optional[Dict[str, object]] = None,
    repair: Optional[Dict[str, float]] = None,
    title: str = "Certification Metrics",
) -> str:
    lines = []
    lines.append(f"# {title}")
    lines.append("")

    # -- summary line -------------------------------------------------------- #
    ship_rate = funnel.rates.get("ship_rate", 0.0)
    solvable_rate = funnel.rates.get("solvable_rate", 0.0)
    summary = (
        f"**{funnel.shipped}/{funnel.total} shipped** "
        f"(ship rate {_pct(ship_rate)}) · solvable rate {_pct(solvable_rate)}"
    )
    if repair is not None:
        summary += (
            f" · repair lift {_pct(repair.get('lift', 0.0))} "
            f"(first-try {_pct(repair.get('first_try_rate', 0.0))} "
            f"→ final {_pct(repair.get('final_rate', 0.0))})"
        )
    lines.append(summary)
    lines.append("")

    # -- funnel table -------------------------------------------------------- #
    lines.append("## Funnel")
    lines.append("")
    lines.append("| stage | reached | passed | pass% |")
    lines.append("| --- | ---: | ---: | ---: |")
    for stage in STAGE_ORDER:
        reached = funnel.reached.get(stage, 0)
        passed = funnel.passed.get(stage, 0)
        rate = funnel.rates.get(f"pass_rate.{stage}", 0.0)
        lines.append(f"| {stage} | {reached} | {passed} | {_pct(rate)} |")
    lines.append(f"| **shipped** | | **{funnel.shipped}** | {_pct(ship_rate)} |")
    lines.append("")

    # -- reject breakdown (only stages that actually rejected something) ------ #
    rejects = {s: c for s, c in funnel.reject_by_stage.items() if c}
    if rejects:
        lines.append("**Rejects by stage:** "
                     + ", ".join(f"{s} ({c})" for s, c in
                                 sorted(rejects.items(), key=lambda kv: -kv[1])))
        lines.append("")

    # -- agent table (omitted entirely when no policy was run) ---------------- #
    if agent_stats:
        attempted = int(agent_stats.get("attempted", 0))
        solved = int(agent_stats.get("solved", 0))
        rate = float(agent_stats.get("rate", 0.0))
        lines.append("## Agent")
        lines.append("")
        lines.append("| attempted | solved | success rate |")
        lines.append("| ---: | ---: | ---: |")
        lines.append(f"| {attempted} | {solved} | {_pct(rate)} |")
        lines.append("")

    # -- diversity ----------------------------------------------------------- #
    lines.append("## Diversity")
    lines.append("")

    mech_usage = cov.get("mechanic_usage", {}) or {}
    lines.append("### Mechanic usage")
    lines.append("")
    lines.append("| mechanic | usage |")
    lines.append("| --- | ---: |")
    for name in sorted(mech_usage, key=lambda k: -mech_usage[k]):
        lines.append(f"| {name} | {_pct(mech_usage[name])} |")
    lines.append("")

    obj_dist = cov.get("objective_dist", {}) or {}
    tmpl_dist = cov.get("template_dist", {}) or {}
    lines.append("### Objective distribution")
    lines.append("")
    lines.append(_dist_inline(obj_dist))
    lines.append("")
    lines.append("### Template distribution")
    lines.append("")
    lines.append(_dist_inline(tmpl_dist))
    lines.append("")

    evenness = float(cov.get("mechanic_evenness", 0.0))
    combos = int(cov.get("distinct_mechanic_combos", 0))
    mean_pw = float(dist.get("mean_pairwise", 0.0))
    min_pw = float(dist.get("min_pairwise", 0.0))
    n = int(dist.get("n", 0))
    lines.append("### Spread")
    lines.append("")
    lines.append(f"- **Mechanic evenness:** {evenness:.3f} (normalized Shannon entropy, 0–1)")
    lines.append(f"- **Distinct mechanic combos:** {combos}")
    lines.append(f"- **Spec distance:** mean pairwise {mean_pw:.3f}, "
                 f"min pairwise {min_pw:.3f} (n={n})")
    lines.append("")

    return "\n".join(lines)


def _dist_inline(d: Dict[str, float]) -> str:
    if not d:
        return "_(none)_"
    parts = [f"`{k}` {_pct(v)}" for k, v in d.items()]
    return " · ".join(parts)

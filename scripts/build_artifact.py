"""Build the demoable coherence-audit HTML artifact from a library sweep.

Reads a sweep's index.json + selected per-env folders (embedding play.gif /
level.png as data URIs) and renders a single self-contained page: the before/
after thesis, the per-mechanic load-bearing matrix, the browsable env gallery
(each card carries the HYPOTHESIS it tests + the ablation verdict), and what
still breaks.

Usage: python scripts/build_artifact.py <library_dir> <out.html> [gif_dir]
  gif_dir: optional second library dir (play=True) to source GIFs from.
"""
import base64
import html
import json
import sys
from pathlib import Path

VERDICT = {  # verdict -> (label, css-class)
    "satisfied": ("load-bearing", "v-load"),
    "cosmetic": ("cosmetic", "v-cos"),
    "missing": ("missing", "v-miss"),
    "unknown": ("necessity unknown", "v-unk"),
    "warn_semantics": ("semantic mismatch", "v-warn"),
}


def _data_uri(path: Path, mime: str):
    if not path.exists():
        return None
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def _card(entry, lib: Path, gif_lib: Path):
    d = entry.get("directory")
    folder = None
    for base in (gif_lib, lib):
        if d and base and (base / d).exists():
            folder = base / d
            break
    gif = _data_uri(folder / "play.gif", "image/gif") if folder else None
    png = _data_uri(folder / "level.png", "image/png") if folder else None
    ascii_map = ""
    if folder and (folder / "level.txt").exists():
        ascii_map = (folder / "level.txt").read_text()
    media = (f'<img class="shot" loading="lazy" src="{gif}" alt="oracle vs agent">' if gif
             else (f'<img class="shot" loading="lazy" src="{png}" alt="level">' if png
                   else '<div class="shot shot-none">no render</div>'))
    chips = "".join(
        f'<span class="chip {VERDICT.get(v["verdict"],("?","v-unk"))[1]}">'
        f'{html.escape(v["requirement"])} · {VERDICT.get(v["verdict"],(v["verdict"],""))[0]}</span>'
        for v in entry.get("verdicts", []))
    ok = entry.get("coherence_ok")
    badge = ('<span class="badge b-ok">coherent</span>' if ok
             else '<span class="badge b-bad">incoherent</span>' if ok is False
             else '<span class="badge b-unk">—</span>')
    agent = entry.get("agent_success")
    agent_txt = ("agent solved" if agent else "agent failed" if agent is False else "not played")
    ascii_block = (f'<details class="ascii"><summary>layout</summary><pre>{html.escape(ascii_map)}</pre></details>'
                   if ascii_map else "")
    hyp = html.escape(entry.get("hypothesis", "") or "")
    return f"""
    <article class="card">
      <div class="media">{media}</div>
      <div class="body">
        <div class="cardhead">
          <span class="sub">{html.escape(entry.get('substrate','?'))} · {html.escape(entry.get('category','') or '—')}</span>
          {badge}
        </div>
        <h3>{html.escape(entry.get('prompt',''))}</h3>
        {f'<p class="hyp"><span class="hyp-k">tests</span> {hyp}</p>' if hyp else ''}
        <div class="chips">{chips}</div>
        <div class="meta"><span>{agent_txt}</span><span>oracle proof · {entry.get('solution_len',0)} steps</span></div>
        {ascii_block}
      </div>
    </article>"""


def _matrix(tally):
    rows = ""
    order = ["satisfied", "cosmetic", "missing", "unknown", "warn_semantics"]
    for req, d in sorted(tally.items(), key=lambda kv: -sum(kv[1].values())):
        total = sum(d.values()) or 1
        bar = "".join(
            f'<span class="seg {VERDICT.get(k,("?","v-unk"))[1]}" style="flex:{d.get(k,0)}" '
            f'title="{VERDICT.get(k,(k,""))[0]}: {d.get(k,0)}"></span>'
            for k in order if d.get(k, 0))
        n_cos = d.get("cosmetic", 0)
        rows += f"""
        <div class="mrow">
          <code class="mname">{html.escape(req)}</code>
          <div class="mbar">{bar}</div>
          <span class="mnum {'hot' if n_cos else ''}">{d.get('satisfied',0)}✓ {n_cos}✗</span>
        </div>"""
    return rows


def _tile(k, v, note=""):
    return f'<div class="tile"><div class="tk">{k}</div><div class="tv">{v}</div>' \
           f'{f"<div class=tn>{note}</div>" if note else ""}</div>'


def _cos_count(idx, req="key_gates_door"):
    return idx["summary"].get("verdict_tally", {}).get(req, {}).get("cosmetic", 0)


def build(gallery_dir, out_html, agg_dir=None, before_dir=None):
    """gallery_dir: curated library (play=True, has GIFs) → the gallery cards.
    agg_dir: the full sweep → the aggregate tiles + matrix (defaults to gallery).
    before_dir: pre-fix sweep → the before/after callout."""
    gal = Path(gallery_dir)
    gidx = json.loads((gal / "index.json").read_text())
    agg = json.loads((Path(agg_dir) / "index.json").read_text()) if agg_dir else gidx
    s = agg["summary"]

    # gallery: incoherent first (the honest bugs), then coherent; every card has a gif
    shipped = [e for e in gidx["entries"] if e.get("shipped")]
    ordered = ([e for e in shipped if e.get("coherence_ok") is False]
               + [e for e in shipped if e.get("coherence_ok")])
    cards = "".join(_card(e, gal, gal) for e in ordered[:24])

    matrix = _matrix(s.get("verdict_tally", {}))
    n, sh, co = s["n"], s["shipped"], s["coherent"]
    spend = s.get("spend", {}).get("total_cost")
    tiles = "".join([
        _tile("envs generated", n, s.get("mode", "")),
        _tile("shipped", f"{sh}", f"{100*sh//max(n,1)}% cleared the certify gate"),
        _tile("coherent", f"{co}/{sh}", "every requested mechanic load-bearing"),
        _tile("cosmetic findings", s.get("n_cosmetic_findings", 0), "requested-but-ignorable mechanics"),
    ] + ([_tile("llm spend", f"${spend}", f"{s['spend'].get('total_calls','?')} calls")] if spend else []))

    # before/after callout for the door fix
    delta = ""
    if before_dir:
        bidx = json.loads((Path(before_dir) / "index.json").read_text())
        before_cos, after_cos = _cos_count(bidx), _cos_count(agg)
        delta = DELTA.format(before=before_cos, after=after_cos)

    known = "".join(f"<li>{html.escape(x)}</li>" for x in KNOWN_BUGS)
    return PAGE.format(tiles=tiles, matrix=matrix, cards=cards, known=known,
                       n_gallery=len(ordered[:24]), delta=delta)


DELTA = """
  <section class="delta">
    <div class="delta-k">the fix · load-bearing by construction</div>
    <div class="delta-body">
      <p>Grid doors sat on <em>one</em> shortest path with no cut-vertex check, so alternate routes
      bypassed them — the key was cosmetic. Now placement prefers a natural graph cut, else carves a
      verified BFS-shell chokepoint. Across the LLM sweep, <code>key_gates_door</code> cosmetic dropped:</p>
      <div class="delta-nums">
        <span class="dn dn-before">{before}<small>cosmetic keys · before</small></span>
        <span class="dn-arrow">→</span>
        <span class="dn dn-after">{after}<small>cosmetic keys · after</small></span>
      </div>
    </div>
  </section>
"""

KNOWN_BUGS = [
    "grid boxes are placed OFF the solution path → sokoban pushing is never required (cosmetic by construction).",
    "grid hazards are placed off the reserved spine → 'lava you must cross' is always avoidable, and lethal hazards can't be 'crossed' at all (semantic mismatch).",
    "grid patrol/chase enemies rarely intersect the optimal path in space-time → the guard seldom threatens the solution.",
    "grid teleporters are decorative in a connected grid (usually not the shortest route).",
    "grid buttons open ALL button-doors at once (one press) → multiple buttons are degenerate.",
    "platformer lava sits only inside gaps that already kill by fall-out → lava only re-kills an already-dead agent (inert).",
    "heading 'hit the bullseye over the wall' materializes no wall (side-view/loft hardcode no obstacles).",
]

PAGE = """<title>certgym · coherence audit</title>
<style>
:root {{
  --ground:#f6f8fc; --panel:#ffffff; --panel2:#eef2f9; --ink:#12151d; --ink2:#4a5468;
  --line:#d9dfec; --accent:#0b6ec9; --accent-ink:#0b6ec9;
  --load:#1a9e6f; --cos:#d9541f; --miss:#b23c78; --unk:#66708a; --warn:#b07d17;
  --shadow:0 1px 2px rgba(20,30,60,.06),0 8px 24px rgba(20,30,60,.06);
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --ground:#0d0f15; --panel:#151925; --panel2:#1b2130; --ink:#e9edf6; --ink2:#9aa5bd;
    --line:#262d3d; --accent:#4db6ff; --accent-ink:#8fd0ff;
    --load:#3fc98f; --cos:#f2743b; --miss:#e072ac; --unk:#7f8aa6; --warn:#e0b23c;
    --shadow:0 1px 2px rgba(0,0,0,.4),0 12px 32px rgba(0,0,0,.4);
  }}
}}
:root[data-theme="light"] {{
  --ground:#f6f8fc; --panel:#ffffff; --panel2:#eef2f9; --ink:#12151d; --ink2:#4a5468;
  --line:#d9dfec; --accent:#0b6ec9; --accent-ink:#0b6ec9;
  --load:#1a9e6f; --cos:#d9541f; --miss:#b23c78; --unk:#66708a; --warn:#b07d17;
}}
:root[data-theme="dark"] {{
  --ground:#0d0f15; --panel:#151925; --panel2:#1b2130; --ink:#e9edf6; --ink2:#9aa5bd;
  --line:#262d3d; --accent:#4db6ff; --accent-ink:#8fd0ff;
  --load:#3fc98f; --cos:#f2743b; --miss:#e072ac; --unk:#7f8aa6; --warn:#e0b23c;
}}
* {{ box-sizing:border-box; }}
html {{ -webkit-text-size-adjust:100%; }}
body {{
  margin:0; background:var(--ground); color:var(--ink);
  font-family:system-ui,-apple-system,"Segoe UI",sans-serif; line-height:1.55;
  font-feature-settings:"kern"; -webkit-font-smoothing:antialiased;
}}
.mono {{ font-family:ui-monospace,"SF Mono",Menlo,Consolas,monospace; }}
.wrap {{ max-width:1180px; margin:0 auto; padding:clamp(20px,4vw,56px); }}
.eyebrow {{ font-family:ui-monospace,Menlo,monospace; font-size:12px; letter-spacing:.22em;
  text-transform:uppercase; color:var(--accent-ink); }}
h1 {{ font-size:clamp(30px,5.2vw,52px); line-height:1.04; letter-spacing:-.02em;
  margin:.3em 0 .2em; text-wrap:balance; font-weight:760; }}
h1 .hl {{ color:var(--accent); }}
.lede {{ font-size:clamp(16px,1.9vw,20px); color:var(--ink2); max-width:64ch; text-wrap:pretty; }}
h2 {{ font-size:clamp(20px,2.6vw,27px); letter-spacing:-.01em; margin:0 0 .1em; }}
.section {{ margin-top:clamp(40px,7vw,80px); }}
.section > .lede {{ margin-top:.35em; }}
.rule {{ height:1px; background:var(--line); border:0; margin:0; }}
/* tiles */
.tiles {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:14px; margin-top:28px; }}
.tile {{ background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:18px 18px 16px;
  box-shadow:var(--shadow); }}
.tk {{ font-family:ui-monospace,Menlo,monospace; font-size:11px; letter-spacing:.14em; text-transform:uppercase;
  color:var(--ink2); }}
.tv {{ font-size:34px; font-weight:740; letter-spacing:-.02em; margin-top:6px; font-variant-numeric:tabular-nums; }}
.tn {{ font-size:12.5px; color:var(--ink2); margin-top:2px; }}
/* delta callout */
.delta {{ margin-top:clamp(28px,4vw,44px); background:var(--panel); border:1px solid var(--line);
  border-left:3px solid var(--load); border-radius:14px; padding:20px 22px; box-shadow:var(--shadow); }}
.delta-k {{ font-family:ui-monospace,Menlo,monospace; font-size:11px; letter-spacing:.14em; text-transform:uppercase;
  color:var(--load); }}
.delta-body p {{ margin:.5em 0 0; max-width:70ch; color:var(--ink); }}
.delta-body code {{ font-family:ui-monospace,Menlo,monospace; font-size:.9em; color:var(--accent-ink); }}
.delta-nums {{ display:flex; align-items:center; gap:18px; margin-top:14px; flex-wrap:wrap; }}
.dn {{ display:flex; flex-direction:column; font-size:38px; font-weight:760; line-height:1;
  font-variant-numeric:tabular-nums; }}
.dn small {{ font-size:11px; font-weight:600; letter-spacing:.06em; text-transform:uppercase; color:var(--ink2);
  margin-top:6px; }}
.dn-before {{ color:var(--cos); }} .dn-after {{ color:var(--load); }}
.dn-arrow {{ font-size:26px; color:var(--ink2); }}
/* matrix */
.matrix {{ margin-top:24px; display:flex; flex-direction:column; gap:9px; }}
.mrow {{ display:grid; grid-template-columns:190px 1fr 74px; align-items:center; gap:14px; }}
.mname {{ font-size:13px; color:var(--ink); }}
.mbar {{ display:flex; height:16px; border-radius:6px; overflow:hidden; background:var(--panel2);
  border:1px solid var(--line); }}
.seg {{ min-width:3px; }}
.mnum {{ font-family:ui-monospace,Menlo,monospace; font-size:12.5px; color:var(--ink2); text-align:right;
  font-variant-numeric:tabular-nums; }}
.mnum.hot {{ color:var(--cos); font-weight:700; }}
.v-load {{ background:var(--load); }} .v-cos {{ background:var(--cos); }}
.v-miss {{ background:var(--miss); }} .v-unk {{ background:var(--unk); }} .v-warn {{ background:var(--warn); }}
/* gallery */
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(320px,1fr)); gap:18px; margin-top:26px; }}
.card {{ background:var(--panel); border:1px solid var(--line); border-radius:16px; overflow:hidden;
  box-shadow:var(--shadow); display:flex; flex-direction:column; }}
.media {{ background:var(--panel2); border-bottom:1px solid var(--line); display:flex; justify-content:center;
  align-items:center; min-height:120px; }}
.shot {{ width:100%; height:auto; display:block; image-rendering:pixelated; }}
.shot-none {{ color:var(--ink2); font-family:ui-monospace,monospace; font-size:12px; padding:36px; }}
.body {{ padding:15px 16px 16px; display:flex; flex-direction:column; gap:9px; }}
.cardhead {{ display:flex; justify-content:space-between; align-items:center; gap:8px; }}
.sub {{ font-family:ui-monospace,Menlo,monospace; font-size:10.5px; letter-spacing:.1em; text-transform:uppercase;
  color:var(--ink2); }}
.card h3 {{ font-size:16px; line-height:1.28; margin:0; font-weight:640; text-wrap:pretty; }}
.hyp {{ font-size:13px; color:var(--ink2); margin:0; }}
.hyp-k {{ font-family:ui-monospace,Menlo,monospace; font-size:10px; letter-spacing:.12em; text-transform:uppercase;
  color:var(--accent-ink); margin-right:6px; }}
.chips {{ display:flex; flex-wrap:wrap; gap:6px; }}
.chip {{ font-family:ui-monospace,Menlo,monospace; font-size:11px; padding:3px 8px; border-radius:999px;
  color:#fff; white-space:nowrap; }}
.badge {{ font-family:ui-monospace,Menlo,monospace; font-size:10.5px; letter-spacing:.08em; text-transform:uppercase;
  padding:3px 9px; border-radius:999px; border:1px solid var(--line); }}
.b-ok {{ color:var(--load); border-color:color-mix(in srgb,var(--load) 45%,transparent); }}
.b-bad {{ color:var(--cos); border-color:color-mix(in srgb,var(--cos) 45%,transparent); }}
.b-unk {{ color:var(--ink2); }}
.meta {{ display:flex; justify-content:space-between; font-family:ui-monospace,Menlo,monospace;
  font-size:11px; color:var(--ink2); font-variant-numeric:tabular-nums; }}
.ascii summary {{ cursor:pointer; font-family:ui-monospace,Menlo,monospace; font-size:11px; color:var(--accent-ink);
  letter-spacing:.06em; }}
.ascii pre {{ font-family:ui-monospace,Menlo,monospace; font-size:11px; line-height:1.15; overflow-x:auto;
  background:var(--panel2); border:1px solid var(--line); border-radius:8px; padding:10px; margin:8px 0 0; color:var(--ink); }}
.breaks {{ margin-top:22px; background:var(--panel); border:1px solid var(--line); border-radius:16px;
  padding:8px 24px; box-shadow:var(--shadow); }}
.breaks li {{ margin:14px 0; color:var(--ink); }}
.breaks li::marker {{ color:var(--cos); }}
footer {{ margin-top:60px; padding-top:22px; border-top:1px solid var(--line); color:var(--ink2); font-size:13.5px; }}
footer code {{ font-family:ui-monospace,Menlo,monospace; color:var(--accent-ink); }}
@media (max-width:560px) {{ .mrow {{ grid-template-columns:120px 1fr 60px; gap:8px; }} }}
</style>

<div class="wrap">
  <header>
    <div class="eyebrow">certgym · coherence audit</div>
    <h1>Every generated env is solvable.<br>Is the <span class="hl">key</span> actually needed?</h1>
    <p class="lede">certify already proves each env is solvable and non-trivial. It never asked
    whether a <em>requested</em> mechanic is <strong>load-bearing</strong>. This audit removes each
    affordance and re-runs the complete oracle: still solvable ⇒ the mechanic was cosmetic (a proof),
    unsolvable ⇒ it was genuinely required.</p>
    <div class="tiles">{tiles}</div>
  </header>

  {delta}

  <section class="section">
    <h2>Is each requested mechanic load-bearing?</h2>
    <p class="lede">Per requirement across every shipped env — green is proven-necessary, orange is
    proven-cosmetic (present but ignorable).</p>
    <div class="matrix">{matrix}</div>
  </section>

  <section class="section">
    <h2>The environment library</h2>
    <p class="lede">{n_gallery} generated worlds — left frame is the oracle's proof solution, right is
    the agent. Each card carries the hypothesis it was built to test.</p>
    <div class="grid">{cards}</div>
  </section>

  <section class="section">
    <h2>What still breaks</h2>
    <p class="lede">Coherence gaps the audit surfaced that the generator does not yet fix — documented
    honestly, each with a proof or a mechanism.</p>
    <ul class="breaks">{known}</ul>
  </section>

  <footer>
    Method: <code>requirements.extract</code> parses the prompt into a required-mechanic DAG;
    <code>checks.coherence</code> ablates each affordance and re-runs <code>GridBFSOracle</code>
    (complete → verdicts are proofs). Positive-only substrates (platformer/heading) report necessity
    as <em>unknown</em> rather than claim a false proof. Generated on the <code>feat/coherence-audit</code> branch.
  </footer>
</div>

<script>
(function(){{
  // respect an explicit toggle if the host stamps data-theme; otherwise follow OS.
}})();
</script>
"""


if __name__ == "__main__":
    gallery = sys.argv[1]
    out = sys.argv[2]
    agg = sys.argv[3] if len(sys.argv) > 3 else None
    before = sys.argv[4] if len(sys.argv) > 4 else None
    Path(out).write_text(build(gallery, out, agg, before))
    print("wrote", out, f"({len(Path(out).read_text())//1024} KB)")

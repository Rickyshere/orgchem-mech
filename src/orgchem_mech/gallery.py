"""Standalone printable HTML gallery builder for curated undergraduate mechanisms."""

from __future__ import annotations

import html
from pathlib import Path

from .presets.undergrad_library import list_presets
from .renderer.svg_composer import render_mechanism_svg
from .schema import MechanismTrace
from .validator.gates import validate_mechanism


def build_gallery(output_dir: str | Path) -> tuple[Path, list[tuple[str, MechanismTrace]]]:
    """Validate and render all curated undergraduate presets into SVGs + HTML gallery."""
    out_root = Path(output_dir)
    svg_dir = out_root / "svgs"
    svg_dir.mkdir(parents=True, exist_ok=True)

    results: list[tuple[str, MechanismTrace]] = []
    cards_html: list[str] = []
    chapters: list[str] = []

    for spec in list_presets():
        trace = validate_mechanism(spec, run_visual_gate=True)
        svg_text, _ = render_mechanism_svg(spec, trace=trace)
        svg_path = svg_dir / f"{spec.id}.svg"
        svg_path.write_text(svg_text, encoding="utf-8")
        results.append((spec.id, trace))

        if spec.chapter not in chapters:
            chapters.append(spec.chapter)

        q_scores = " · ".join(f"{k}:{v:.2f}" for k, v in trace.quality_v2.items())
        status_cls = "ok" if trace.valid and not trace.blocked_for_publication else "fail"
        status_txt = (
            "VERIFIED 6/6"
            if trace.valid and not trace.blocked_for_publication
            else ("BLOCKED" if trace.blocked_for_publication else "FAILED")
        )
        # Embed clean relative SVG <object>/<img> or inline <svg> directly for print-readiness
        svg_inline = svg_text.split("?>", 1)[-1].strip()
        cards_html.append(
            f"""
            <article class="mech-card" data-chapter="{html.escape(spec.chapter)}">
              <div class="card-meta">
                <div>
                  <span class="chapter-pill">{html.escape(spec.chapter)}</span>
                  <h2>{html.escape(spec.name)}</h2>
                  <p class="summary">{html.escape(spec.summary)}</p>
                </div>
                <span class="status-pill {status_cls}">{status_txt}</span>
              </div>
              <div class="svg-wrap">{svg_inline}</div>
              <div class="card-footer">
                <span>id: <code>{html.escape(spec.id)}</code></span>
                <span>steps: {len(spec.steps)}</span>
                <span>proton_net: {trace.net_proton_residual:+d}</span>
                <span>{html.escape(q_scores)}</span>
              </div>
            </article>
            """
        )

    chapter_options = "\n".join(
        f'<option value="{html.escape(ch)}">{html.escape(ch)}</option>'
        for ch in chapters
    )
    total = len(results)
    passed = sum(1 for _, tr in results if tr.valid and not tr.blocked_for_publication)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Undergraduate Organic Chemistry Arrow-Pushing Gallery ({passed}/{total} Verified)</title>
<style>
  :root {{
    --bg: #f1f5f9;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --border: #cbd5e1;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--ink);
  }}
  header.topbar {{
    max-width: 1120px; margin: 0 auto 20px auto;
    background: #0f172a; color: #f8fafc;
    padding: 20px 24px; border-radius: 12px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 16px;
  }}
  header.topbar h1 {{ margin: 0 0 4px 0; font-size: 20px; }}
  header.topbar p {{ margin: 0; color: #94a3b8; font-size: 13px; }}
  .controls {{ display: flex; gap: 10px; align-items: center; }}
  select, input {{
    padding: 8px 12px; border-radius: 8px; border: 1px solid #334155;
    background: #1e293b; color: #f8fafc; font-size: 13px;
  }}
  main {{ max-width: 1120px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; }}
  .mech-card {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: 12px; padding: 18px; page-break-inside: avoid;
  }}
  .card-meta {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 12px; }}
  .card-meta h2 {{ margin: 6px 0 4px 0; font-size: 17px; }}
  .summary {{ margin: 0; font-size: 13px; color: var(--muted); }}
  .chapter-pill {{
    display: inline-block; font-size: 11px; font-weight: 600;
    background: #e2e8f0; color: #1e293b; padding: 3px 8px; border-radius: 999px;
  }}
  .status-pill {{
    font-size: 11px; font-weight: 700; padding: 5px 10px; border-radius: 999px; white-space: nowrap;
  }}
  .status-pill.ok {{ background: #dcfce7; color: #166534; }}
  .status-pill.fail {{ background: #fee2e2; color: #991b1b; }}
  .svg-wrap {{ overflow-x: auto; }}
  .svg-wrap svg {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
  .card-footer {{
    margin-top: 10px; padding-top: 8px; border-top: 1px solid #e2e8f0;
    display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted);
  }}
  @media print {{
    body {{ background: #ffffff; padding: 0; }}
    .controls {{ display: none; }}
    .mech-card {{ border: 1px solid #cbd5e1; margin-bottom: 14px; }}
  }}
</style>
</head>
<body>
  <header class="topbar">
    <div>
      <h1>Undergraduate Organic Chemistry · Verified Arrow-Pushing Mechanisms</h1>
      <p>{passed}/{total} mechanisms verified across 6 deterministic gates (Lewis-Labeled Graph + BE-Matrix + Collision-Free SVG)</p>
    </div>
    <div class="controls">
      <select id="chapterFilter" onchange="filterCards()">
        <option value="">All Chapters ({total})</option>
        {chapter_options}
      </select>
      <input id="searchBox" type="search" placeholder="Search mechanism..." oninput="filterCards()" />
    </div>
  </header>
  <main id="cards">
    {''.join(cards_html)}
  </main>
  <script>
    function filterCards() {{
      const ch = document.getElementById('chapterFilter').value;
      const q = document.getElementById('searchBox').value.trim().toLowerCase();
      document.querySelectorAll('.mech-card').forEach(el => {{
        const matchCh = !ch || el.dataset.chapter === ch;
        const matchQ = !q || el.textContent.toLowerCase().includes(q);
        el.style.display = (matchCh && matchQ) ? '' : 'none';
      }});
    }}
  </script>
</body>
</html>
"""
    html_path = out_root / "undergrad_organic_gallery.html"
    html_path.write_text(html_doc, encoding="utf-8")
    return html_path, results

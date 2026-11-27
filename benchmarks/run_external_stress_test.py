"""Full external non-preset stress test across FukuyamaBench (319), SynEPD (1926), and HumanBenchmark (350)."""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from orgchem_mech.chem.arrow_infer import infer_arrows_from_mapped_rxn
from orgchem_mech.importers.fukuyama import (
    load_fukuyama_mechanisms,
    load_human_benchmark_mechanisms,
)
from orgchem_mech.importers.synepd import (
    load_synepd_polar,
    synepd_record_to_mechanism_partitioned,
)
from orgchem_mech.renderer.svg_composer import render_mechanism_svg
from orgchem_mech.schema import MechanismSpec, StepSpec
from orgchem_mech.validator import validate_mechanism, validate_step


# Pass 1 baseline numbers recorded before Step 1 engine hardening
PASS1_BASELINE = {
    "track1_fukuyamabench": {
        "in_scope_steps_validated": 1675,
        "in_scope_steps_passed": 1657,
        "in_scope_steps_failed": 18,
        "infer_failed_steps": 90,
        "mechanisms_passed_gates_1_to_5_and_audit": 178,
    },
    "track2_synepd": {
        "total_records": 1926,
        "gates_1_to_5_passed": 1627,
        "gates_1_to_5_pass_rate": 0.8448,
        "visual_sample_20_passed": 12,
        "visual_sample_20_pass_rate": 0.60,
    },
}


def run_track1_fukuyama(repo_root: Path) -> dict[str, Any]:
    mechs = load_fukuyama_mechanisms(repo_root)
    step_status = Counter()
    step_gate_pass = 0
    step_gate_fail = 0
    step_err_codes = Counter()
    infer_fail_examples: list[dict[str, str]] = []
    step_gate_fail_examples: list[dict[str, str]] = []

    mech_total = len(mechs)
    mech_by_part = Counter()
    mech_all_in_scope = 0
    mech_6gate_pass = 0
    mech_visual_pass = 0
    mech_audit_fail = Counter()
    mech_pass_ids_by_part: dict[str, list[str]] = defaultdict(list)
    verified_mech_specs: list[MechanismSpec] = []

    for m_idx, m in enumerate(mechs, start=1):
        cid = m["id"]
        part = m["partition"]
        mech_by_part[part] += 1
        raw_steps = m["steps"]
        inferred_steps: list[StepSpec] = []
        statuses_this_mech: list[str] = []

        for idx, st in enumerate(raw_steps, start=1):
            mapped = st.get("mapped_rxn") or ""
            res = infer_arrows_from_mapped_rxn(
                mapped,
                step_index=idx,
                title=f"{cid} Step {idx}",
                conditions=m["conditions"] if idx == 1 else "",
            )
            step_status[res.status] += 1
            statuses_this_mech.append(res.status)

            if res.status == "IN_SCOPE" and res.step_spec is not None:
                st_trace = validate_step(
                    res.step_spec, balance_mode="strict", run_visual_gate=False
                )
                if st_trace.valid:
                    step_gate_pass += 1
                    inferred_steps.append(res.step_spec)
                else:
                    step_gate_fail += 1
                    for d in st_trace.diagnostics:
                        step_err_codes[d.code] += 1
                    if len(step_gate_fail_examples) < 15:
                        step_gate_fail_examples.append(
                            {
                                "id": f"{cid}_step{idx}",
                                "mapped_rxn": mapped[:200],
                                "errs": "; ".join(
                                    f"{d.code}:{d.message}" for d in st_trace.diagnostics
                                ),
                            }
                        )
            elif res.status == "INFER_FAILED" and len(infer_fail_examples) < 20:
                infer_fail_examples.append(
                    {
                        "id": f"{cid}_step{idx}",
                        "mapped_rxn": mapped[:220],
                        "reason": res.reason,
                    }
                )

        if raw_steps and all(s == "IN_SCOPE" for s in statuses_this_mech) and len(inferred_steps) == len(raw_steps):
            mech_all_in_scope += 1
            spec = MechanismSpec(
                id=f"fukuyama_{cid}",
                name=f"FukuyamaBench {cid} ({m['conditions'] or 'Multi-Step Mechanism'})",
                chapter=f"FukuyamaBench Set {part}",
                summary=f"External FukuyamaBench multi-step mechanism {cid} ({len(inferred_steps)} steps)",
                balance_mode="strict",
                steps=inferred_steps,
            )
            tr_nogate6 = validate_mechanism(spec, run_visual_gate=False)
            if tr_nogate6.valid:
                mech_6gate_pass += 1
                tr_vis = validate_mechanism(spec, run_visual_gate=True)
                if tr_vis.valid and not tr_vis.blocked_for_publication:
                    mech_visual_pass += 1
                    mech_pass_ids_by_part[part].append(cid)
                    verified_mech_specs.append(spec)
                else:
                    for d in [d for st in tr_vis.step_traces for d in st.diagnostics] + tr_vis.diagnostics:
                        mech_audit_fail[f"vis:{d.code}"] += 1
            else:
                for d in [d for st in tr_nogate6.step_traces for d in st.diagnostics] + tr_nogate6.diagnostics:
                    mech_audit_fail[d.code] += 1

        if m_idx % 80 == 0 or m_idx == mech_total:
            print(
                f"  [Track 1] {m_idx}/{mech_total} mechs | steps_in_scope={step_gate_pass}/{step_gate_pass + step_gate_fail} | "
                f"full_mechs_vis={mech_visual_pass}/{mech_all_in_scope}",
                flush=True,
            )

    return {
        "total_mechanisms": mech_total,
        "by_partition": dict(mech_by_part),
        "total_steps": sum(step_status.values()),
        "step_status_counts": dict(step_status),
        "in_scope_steps_validated": step_gate_pass + step_gate_fail,
        "in_scope_steps_passed": step_gate_pass,
        "in_scope_steps_failed": step_gate_fail,
        "in_scope_step_pass_rate": round(step_gate_pass / max(1, step_gate_pass + step_gate_fail), 4),
        "step_err_codes": dict(step_err_codes),
        "mechanisms_all_steps_in_scope": mech_all_in_scope,
        "mechanisms_passed_gates_1_to_5_and_audit": mech_6gate_pass,
        "mechanisms_passed_all_6_gates_and_svg": mech_visual_pass,
        "mechanisms_visual_pass_rate_of_in_scope": round(mech_visual_pass / max(1, mech_all_in_scope), 4),
        "mechanisms_passed_by_partition": {k: len(v) for k, v in mech_pass_ids_by_part.items()},
        "mech_audit_or_visual_fail_codes": dict(mech_audit_fail),
        "infer_fail_examples": infer_fail_examples,
        "step_gate_fail_examples": step_gate_fail_examples,
        "verified_specs": verified_mech_specs,
    }


def run_track2_synepd(polar_json: Path, visual_sample_target: int = 560) -> dict[str, Any]:
    records = load_synepd_polar(polar_json)
    cat_counts = Counter()
    fail_examples: list[dict[str, str]] = []
    valid_specs: list[tuple[dict[str, Any], str, MechanismSpec]] = []

    for r_idx, rec in enumerate(records, start=1):
        spec, tag, err = synepd_record_to_mechanism_partitioned(rec)
        cat_counts[tag] += 1
        if spec is not None:
            valid_specs.append((rec, tag, spec))
        elif tag not in ("TRANSITION_METAL_PHASE3",) and len(fail_examples) < 20:
            fail_examples.append(
                {
                    "id": str(rec.get("id")),
                    "tag": tag,
                    "name": str(rec.get("reaction_name")),
                    "rsmi": str(rec.get("rsmi"))[:200],
                    "epd": str(rec.get("epd")),
                    "errs": err[:300],
                }
            )
        if r_idx % 400 == 0 or r_idx == len(records):
            print(
                f"  [Track 2 G1-5] {r_idx}/{len(records)} | valid_mechs={len(valid_specs)} ({dict(cat_counts)})",
                flush=True,
            )

    in_scope_total = len(records) - cat_counts["TRANSITION_METAL_PHASE3"]
    g15_passed = len(valid_specs)

    # Stratified visual Gate 6 + SVG check over >= 550 records across tax codes
    stride = max(1, len(valid_specs) // visual_sample_target)
    sample = valid_specs[::stride][:visual_sample_target]
    vis_pass = 0
    vis_fail = 0
    vis_err_codes = Counter()
    vis_fail_examples: list[dict[str, str]] = []
    vis_passed_specs: list[MechanismSpec] = []

    for s_idx, (rec, tag, spec) in enumerate(sample, start=1):
        tr = validate_mechanism(spec, run_visual_gate=True)
        if tr.valid and not tr.blocked_for_publication:
            vis_pass += 1
            vis_passed_specs.append(spec)
        else:
            vis_fail += 1
            for d in [d for st in tr.step_traces for d in st.diagnostics] + tr.diagnostics:
                vis_err_codes[d.code] += 1
            if len(vis_fail_examples) < 15:
                diags = [d for st in tr.step_traces for d in st.diagnostics] + tr.diagnostics
                vis_fail_examples.append(
                    {
                        "id": str(rec.get("id")),
                        "tag": tag,
                        "name": str(rec.get("reaction_name")),
                        "rsmi": str(rec.get("rsmi"))[:180],
                        "errs": "; ".join(f"{d.code}:{d.message}" for d in diags[:3]),
                    }
                )
        if s_idx % 140 == 0 or s_idx == len(sample):
            print(
                f"  [Track 2 G6 Vis] {s_idx}/{len(sample)} | vis_pass={vis_pass}",
                flush=True,
            )

    return {
        "total_records": len(records),
        "category_counts": dict(cat_counts),
        "in_scope_main_group_records": in_scope_total,
        "gates_1_to_5_passed": g15_passed,
        "raw_pass_rate": round(g15_passed / max(1, len(records)), 4),
        "in_scope_main_group_pass_rate": round(g15_passed / max(1, in_scope_total), 4),
        "fail_examples": fail_examples,
        "visual_sample_tested": len(sample),
        "visual_sample_passed": vis_pass,
        "visual_sample_failed": vis_fail,
        "visual_sample_pass_rate": round(vis_pass / max(1, len(sample)), 4),
        "vis_err_codes": dict(vis_err_codes),
        "vis_fail_examples": vis_fail_examples,
        "vis_passed_specs": vis_passed_specs,
    }


def run_track3_human_benchmark(repo_root: Path) -> dict[str, Any]:
    mechs = load_human_benchmark_mechanisms(repo_root)
    step_status = Counter()
    step_gate_pass = 0
    step_gate_fail = 0
    mech_all_in_scope = 0
    mech_6gate_pass = 0

    for m_idx, m in enumerate(mechs, start=1):
        cid = m["id"]
        inferred_steps: list[StepSpec] = []
        statuses: list[str] = []
        for idx, st in enumerate(m["steps"], start=1):
            res = infer_arrows_from_mapped_rxn(
                st.get("mapped_rxn", ""),
                step_index=idx,
                title=f"{cid} Step {idx}",
            )
            step_status[res.status] += 1
            statuses.append(res.status)
            if res.status == "IN_SCOPE" and res.step_spec is not None:
                tr = validate_step(res.step_spec, balance_mode="strict", run_visual_gate=False)
                if tr.valid:
                    step_gate_pass += 1
                    inferred_steps.append(res.step_spec)
                else:
                    step_gate_fail += 1

        if m["steps"] and all(s == "IN_SCOPE" for s in statuses) and len(inferred_steps) == len(m["steps"]):
            mech_all_in_scope += 1
            spec = MechanismSpec(
                id=f"hb_{cid}",
                name=f"HumanBenchmark {cid}",
                chapter="Clayden/JACS HumanBenchmark",
                steps=inferred_steps,
            )
            tr = validate_mechanism(spec, run_visual_gate=False)
            if tr.valid:
                mech_6gate_pass += 1

        if m_idx % 100 == 0 or m_idx == len(mechs):
            print(
                f"  [Track 3] {m_idx}/{len(mechs)} | in_scope_steps_ok={step_gate_pass}/{step_gate_pass + step_gate_fail}",
                flush=True,
            )

    return {
        "total_mechanisms": len(mechs),
        "total_steps": sum(step_status.values()),
        "step_status_counts": dict(step_status),
        "in_scope_steps_passed": step_gate_pass,
        "in_scope_steps_failed": step_gate_fail,
        "in_scope_step_pass_rate": round(step_gate_pass / max(1, step_gate_pass + step_gate_fail), 4),
        "mechanisms_all_steps_in_scope": mech_all_in_scope,
        "mechanisms_passed_gates_1_to_5_and_audit": mech_6gate_pass,
    }


def _select_showcase_specs(
    fukuyama_specs: list[MechanismSpec],
    synepd_specs: list[MechanismSpec],
) -> list[MechanismSpec]:
    """Select >= 20 diverse Fukuyama multi-step mechanisms (Sets A/B/C) + 10 SynEPD mechanisms."""
    by_part: dict[str, list[MechanismSpec]] = defaultdict(list)
    for s in fukuyama_specs:
        part = s.id.replace("fukuyama_", "")[:1]
        by_part[part].append(s)

    selected: list[MechanismSpec] = []
    # Pick 8 from A, 8 from B, 8 from C (preferring 2-7 step mechanisms for richness)
    for part in ("A", "B", "C"):
        pool = sorted(
            by_part.get(part, []),
            key=lambda s: (0 if 2 <= len(s.steps) <= 7 else 1, -len(s.steps), s.id),
        )
        selected.extend(pool[:8])

    # Add 10 diverse SynEPD mechanisms (preferring multi-step partitioned ones too)
    multi_syn = [s for s in synepd_specs if len(s.steps) >= 2]
    single_syn = [s for s in synepd_specs if len(s.steps) == 1]
    selected.extend(multi_syn[:5])
    stride_s = max(1, len(single_syn) // 5)
    selected.extend(single_syn[::stride_s][:5])
    return selected


def build_showcase(
    out_dir: Path,
    showcase_specs: list[MechanismSpec],
) -> Path:
    import html

    svg_dir = out_dir / "svgs"
    svg_dir.mkdir(parents=True, exist_ok=True)
    cards: list[str] = []

    for spec in showcase_specs:
        tr = validate_mechanism(spec, run_visual_gate=True)
        svg_text, _ = render_mechanism_svg(spec, trace=tr)
        (svg_dir / f"{spec.id}.svg").write_text(svg_text, encoding="utf-8")
        svg_inline = svg_text.split("?>", 1)[-1].strip()
        q_scores = " · ".join(f"{k}:{v:.2f}" for k, v in tr.quality_v2.items())
        cards.append(
            f"""
            <article class="mech-card">
              <div class="card-meta">
                <div>
                  <span class="chapter-pill">{html.escape(spec.chapter)}</span>
                  <h2>{html.escape(spec.name)}</h2>
                  <p class="summary">{html.escape(spec.summary)}</p>
                </div>
                <span class="status-pill ok">VERIFIED 6/6</span>
              </div>
              <div class="svg-wrap">{svg_inline}</div>
              <div class="card-footer">
                <span>id: <code>{html.escape(spec.id)}</code></span>
                <span>steps: {len(spec.steps)}</span>
                <span>{html.escape(q_scores)}</span>
              </div>
            </article>
            """
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>External Stress-Test Showcase: FukuyamaBench &amp; SynEPD ({len(showcase_specs)} Verified)</title>
<style>
  body {{ margin: 0; padding: 24px; font-family: system-ui, -apple-system, sans-serif; background: #f1f5f9; color: #0f172a; }}
  header {{ max-width: 1120px; margin: 0 auto 20px auto; background: #0f172a; color: #f8fafc; padding: 20px 24px; border-radius: 12px; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 20px; }}
  header p {{ margin: 0; color: #94a3b8; font-size: 13px; }}
  main {{ max-width: 1120px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; }}
  .mech-card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 12px; padding: 18px; page-break-inside: avoid; }}
  .card-meta {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 12px; }}
  .card-meta h2 {{ margin: 6px 0 4px 0; font-size: 17px; }}
  .summary {{ margin: 0; font-size: 13px; color: #475569; }}
  .chapter-pill {{ display: inline-block; font-size: 11px; font-weight: 600; background: #e2e8f0; color: #1e293b; padding: 3px 8px; border-radius: 999px; }}
  .status-pill.ok {{ background: #dcfce7; color: #166534; font-size: 11px; font-weight: 700; padding: 5px 10px; border-radius: 999px; white-space: nowrap; }}
  .svg-wrap {{ overflow-x: auto; }}
  .svg-wrap svg {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
  .card-footer {{ margin-top: 10px; padding-top: 8px; border-top: 1px solid #e2e8f0; display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: #475569; }}
</style>
</head>
<body>
  <header>
    <h1>External Non-Preset Showcase · FukuyamaBench (Sets A/B/C) &amp; SynEPD</h1>
    <p>{len(showcase_specs)} verified multi-step &amp; single-step real external mechanisms rendered through all 6 gates</p>
  </header>
  <main>{''.join(cards)}</main>
</body>
</html>
"""
    out_html = out_dir / "fukuyama_showcase.html"
    out_html.write_text(html_doc, encoding="utf-8")
    return out_html


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    repo_root = root / "data" / "external" / "ReactionMechanismReasoning"
    polar_json = root / "data" / "external" / "synepd" / "polar.json"

    print("Running Track 1: FukuyamaBench (319 mechanisms)...", flush=True)
    t1 = run_track1_fukuyama(repo_root)
    verified_fukuyama = t1.pop("verified_specs")

    print("\nRunning Track 2: SynEPD polar.json (1,926 mechanisms + 560 visual)...", flush=True)
    t2 = run_track2_synepd(polar_json, visual_sample_target=560)
    vis_passed_synepd = t2.pop("vis_passed_specs")

    print("\nRunning Track 3: Clayden/JACS HumanBenchmark (350 mechanisms)...", flush=True)
    t3 = run_track3_human_benchmark(repo_root)

    out_dir = root / "out" / "stress_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    showcase_specs = _select_showcase_specs(verified_fukuyama, vis_passed_synepd)
    showcase_html = build_showcase(out_dir, showcase_specs)
    print(f"\nShowcase built ({len(showcase_specs)} SVGs) -> {showcase_html}", flush=True)

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "elapsed_seconds": elapsed,
        "pass1_baseline": PASS1_BASELINE,
        "track1_fukuyamabench": t1,
        "track2_synepd": t2,
        "track3_human_benchmark": t3,
        "verified_fukuyama_ids": [s.id for s in verified_fukuyama],
        "showcase_ids": [s.id for s in showcase_specs],
    }
    (out_dir / "stress_test_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Completed all 3 tracks in {elapsed}s -> {out_dir / 'stress_test_summary.json'}", flush=True)


if __name__ == "__main__":
    main()

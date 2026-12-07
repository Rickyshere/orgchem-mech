"""Full 82-Problem Organic Synthesis & Mechanism Stress Test on 合成题集.md using Magpie zcode/GLM-5.3.

Phases:
  - Phase 1: All 82 multi-step synthesis problems (>=3 steps each) via plan_synthesis_with_llm (force_llm=True)
             with strict RDKit graph continuity verification & SVG intermediate rendering.
  - Phase 2: Representative Zero-RAG 6-Gate curved-arrow mechanism derivation across all 82 problems
             (1 key reaction step per problem, use_rag_prompt=False, allow_rag_fallback=False).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import html
import json
import os
from pathlib import Path
import re
import statistics
import threading
import time
from typing import Any

from orgchem_mech.api.knowledge_base import resolve_compound
from orgchem_mech.api.llm_engine import (
    generate_mechanism_with_llm,
    plan_synthesis_with_llm,
)
from orgchem_mech.api.providers import PROVIDER_REGISTRY

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MD_PATH = Path(
    os.environ.get(
        "ORGCHEM_SYNTHESIS_82_MD",
        str(ROOT / "data" / "external" / "合成题集.md"),
    )
)


def parse_82_problems(md_path: Path) -> list[dict[str, Any]]:
    text = md_path.read_text(encoding="utf-8")
    # Track section headings
    current_section = ""
    section_by_pos: list[tuple[int, str]] = []
    for m in re.finditer(r"^##\s+(.+)$", text, flags=re.M):
        section_by_pos.append((m.start(), m.group(1).strip()))

    def _section_at(pos: int) -> str:
        sec = ""
        for p, s in section_by_pos:
            if p <= pos:
                sec = s
            else:
                break
        return sec

    problems: list[dict[str, Any]] = []
    for m in re.finditer(r"^### 第 (\d+) 题\s+(.+?)→(.+)$", text, flags=re.M):
        pnum = int(m.group(1))
        s_raw = m.group(2).strip()
        t_raw = m.group(3).strip()
        start_pos = m.start()
        next_m = re.search(r"^### 第 \d+ 题|^## 附：", text[m.end() :], flags=re.M)
        block = text[start_pos : (m.end() + next_m.start()) if next_m else len(text)]

        s_clean = re.sub(r"（[^）]*）$", "", s_raw).strip()
        t_clean = re.sub(r"（[^）]*）$", "", t_raw).strip()
        # Special normalizations matching exact compounds stated in 题目
        if pnum == 41:
            t_clean = "2-甲氧基-1-苯乙醇"
        elif pnum == 55:
            s_clean = "三油酸甘油酯"
        elif pnum == 74:
            s_clean = "戊聚糖"
        elif pnum == 82:
            t_clean = "7,8-二甲基双环[2.2.2]辛烷-2,3-二甲酸酐"

        prompt_line = ""
        for line in block.splitlines():
            if line.startswith("**题目**"):
                prompt_line = re.sub(r"^\*\*题目\*\*[:：]\s*", "", line).strip()
                break

        ref_steps: list[dict[str, str]] = []
        for line in block.splitlines():
            rm = re.match(
                r"^\|\s*(\d+)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|$",
                line,
            )
            if rm:
                ref_steps.append(
                    {
                        "step": rm.group(1),
                        "reactant": rm.group(2),
                        "reagents": rm.group(3),
                        "product": rm.group(4),
                        "code": rm.group(5),
                    }
                )

        problems.append(
            {
                "num": pnum,
                "section": _section_at(start_pos),
                "header": f"第 {pnum} 题 {s_raw} → {t_raw}",
                "start": s_clean,
                "target": t_clean,
                "prompt": prompt_line,
                "ref_steps": ref_steps,
                "max_steps": max(4, min(8, len(ref_steps) + 1)),
            }
        )
    return problems


def _pick_representative_step(prob: dict[str, Any]) -> dict[str, str]:
    """Pick the most chemically characteristic step from a problem (preferring organic named/C-C/rearrangement steps over simple H2/Ni or Fe/HCl)."""
    steps = prob["ref_steps"]
    if not steps:
        return {"step": "1", "reactant": prob["start"], "reagents": "", "product": prob["target"], "code": ""}
    metal_re = re.compile(r"H₂\s*/\s*(?:Ni|Pd|Pt|Lindlar)|Fe\s*/\s*HCl|Sn\s*/\s*HCl|SnCl₂|LiAlH₄|NaBH₄|KMnO₄|K₂Cr₂O₇|CrO₃|Ag₂O|Ag\(NH₃\)|Cu|HgSO₄|Mg，|Zn\s*/|Co 盐")
    # Prefer a pure organic/polar/pericyclic/named step, preferring the latest characteristic step
    non_metal = [(i, st) for i, st in enumerate(steps) if not metal_re.search(st["reagents"])]
    chosen_i, chosen = non_metal[-1] if non_metal else (len(steps) - 1, steps[-1])
    chosen = dict(chosen)
    # Resolve generic back-references like "上步产物", "重氮盐", "酰氯", "二取代物" using previous step's product
    generic_refs = {"上步产物", "重氮盐", "酰氯", "酸酐", "邻二醇", "二取代物", "环状二酯", "环氧羧酸", "二溴代酸", "保护二肽", "全甲基化苷", "羟基酮", "亚砜", "吡啶二酯", "取代乙酰乙酸乙酯", "取代丙二酸", "加成物", "α-溴代酸", "γ-羟基酸", "另一份重氮盐 + 苯酚"}
    if chosen_i > 0 and (chosen["reactant"] in generic_refs or chosen["reactant"].startswith("上步")):
        prev_prod = steps[chosen_i - 1]["product"]
        if prev_prod and prev_prod not in chosen["reactant"]:
            chosen["reactant"] = f"{chosen['reactant']}（即 {prev_prod}）"
    return chosen


def run_phase1_synthesis(
    problems: list[dict[str, Any]],
    *,
    workers: int,
    max_rounds: int,
    out_json: Path,
    resume: bool = False,
) -> dict[str, Any]:
    results_by_num: dict[int, dict[str, Any]] = {}
    if resume and out_json.exists():
        try:
            prev = json.loads(out_json.read_text(encoding="utf-8"))
            prev_rows = prev.get("phase1_checkpoint") or (prev.get("phase1_synthesis_82") or {}).get("cases") or []
            for r in prev_rows:
                if isinstance(r, dict) and r.get("num") and r.get("found"):
                    results_by_num[int(r["num"])] = r
        except Exception:
            pass

    todo = [p for p in problems if p["num"] not in results_by_num]
    print(
        f"\n=== Phase 1: All {len(problems)} Synthesis Problems (plan_synthesis_with_llm, workers={workers}, "
        f"max_rounds={max_rounds}, resumed={len(results_by_num)}, todo={len(todo)}) ===",
        flush=True,
    )
    lock = threading.Lock()
    t_phase = time.perf_counter()

    def _run_one(prob: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            res = plan_synthesis_with_llm(
                prob["start"],
                prob["target"],
                max_steps=prob["max_steps"],
                constraints=["textbook_only"],
                free_text_constraints=prob["prompt"],
                max_rounds=max_rounds,
            )
            dt = round(time.perf_counter() - t0, 2)
            found = bool(res.get("found"))
            steps = res.get("steps") or []
            row = {
                "num": prob["num"],
                "section": prob["section"],
                "header": prob["header"],
                "start": prob["start"],
                "target": prob["target"],
                "ref_step_count": len(prob["ref_steps"]),
                "max_steps": prob["max_steps"],
                "found": found,
                "planned_step_count": len(steps),
                "rounds_used": res.get("rounds_used", 0),
                "elapsed_s": dt,
                "summary_zh": res.get("summary_zh", ""),
                "error_zh": res.get("error_zh", ""),
                "step_titles": [s.get("title_zh", "") for s in steps],
                "step_reagents": [s.get("reagents", "") for s in steps],
                "step_smiles": [
                    f"{s.get('reactant_smiles','')}>>{s.get('product_smiles','')}" for s in steps
                ],
                "last_errors": list(res.get("_last_errors") or [])[:3],
            }
        except Exception as exc:
            dt = round(time.perf_counter() - t0, 2)
            row = {
                "num": prob["num"],
                "section": prob["section"],
                "header": prob["header"],
                "start": prob["start"],
                "target": prob["target"],
                "ref_step_count": len(prob["ref_steps"]),
                "max_steps": prob["max_steps"],
                "found": False,
                "planned_step_count": 0,
                "elapsed_s": dt,
                "error_zh": f"EXC: {exc}",
            }

        with lock:
            results_by_num[prob["num"]] = row
            done = len(results_by_num)
            passed = sum(1 for r in results_by_num.values() if r["found"])
            tag = "PASS" if row["found"] else "FAIL"
            print(
                f"  [{done:2d}/{len(problems)}] {tag} | #{prob['num']:02d} | {prob['start']} -> {prob['target']} | "
                f"steps={row['planned_step_count']}/{prob['max_steps']} (ref={len(prob['ref_steps'])}) | "
                f"{row['elapsed_s']:5.1f}s | cum={passed}/{done} ({passed/done*100:.1f}%)",
                flush=True,
            )
            if not row["found"]:
                print(f"       ↳ {row.get('error_zh','')[:120]}", flush=True)
            # Incremental checkpoint after every completed problem
            ordered = [results_by_num[k] for k in sorted(results_by_num)]
            out_json.write_text(
                json.dumps({"phase1_checkpoint": ordered}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        return row

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one, p) for p in todo]
        for f in as_completed(futs):
            f.result()

    ordered = [results_by_num[k] for k in sorted(results_by_num)]
    passed = [r for r in ordered if r["found"]]
    lats = [r["elapsed_s"] for r in ordered]
    by_sec: dict[str, dict[str, int]] = {}
    for r in ordered:
        sec = r["section"] or "其他"
        d = by_sec.setdefault(sec, {"total": 0, "passed": 0})
        d["total"] += 1
        if r["found"]:
            d["passed"] += 1

    return {
        "total": len(ordered),
        "passed": len(passed),
        "pass_rate": round(len(passed) / max(1, len(ordered)), 4),
        "failed_nums": [r["num"] for r in ordered if not r["found"]],
        "wall_time_s": round(time.perf_counter() - t_phase, 2),
        "latency_s": {
            "mean": round(statistics.mean(lats), 2) if lats else 0.0,
            "p50": round(statistics.median(lats), 2) if lats else 0.0,
            "p95": round(sorted(lats)[int(0.95 * (len(lats) - 1))], 2) if lats else 0.0,
            "max": round(max(lats), 2) if lats else 0.0,
        },
        "by_section": by_sec,
        "cases": ordered,
    }


def run_phase2_mechanisms(
    problems: list[dict[str, Any]],
    *,
    workers: int,
    max_rounds: int,
    svg_dir: Path,
    out_json: Path,
    resume: bool = False,
    escalate_model: str | None = None,
    limit: int = 82,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    selected = problems[:limit]
    results_by_num: dict[int, dict[str, Any]] = {}
    cards_by_num: dict[int, dict[str, Any]] = {}
    ckpt_path = out_json.with_name(out_json.stem + "_p2ckpt.json")
    if resume and ckpt_path.exists():
        try:
            prev = json.loads(ckpt_path.read_text(encoding="utf-8"))
            for r in prev.get("phase2_checkpoint") or []:
                if isinstance(r, dict) and r.get("num") and r.get("ok"):
                    num = int(r["num"])
                    results_by_num[num] = r
                    svg_p = svg_dir / f"P{num:02d}_mech.svg"
                    if svg_p.exists():
                        cards_by_num[num] = {
                            "id": f"P{num:02d}",
                            "section": r.get("section", ""),
                            "code": r.get("step_code", ""),
                            "query": r.get("step_query", ""),
                            "title": r.get("name_zh") or r.get("step_query", ""),
                            "summary": "",
                            "svg": svg_p.read_text(encoding="utf-8"),
                            "steps": r.get("step_count", 0),
                            "elapsed_s": r.get("elapsed_s", 0.0),
                        }
        except Exception:
            pass

    todo = [p for p in selected if p["num"] not in results_by_num]
    print(
        f"\n=== Phase 2: {len(selected)} Zero-RAG Key-Step Mechanisms from 合成题集.md "
        f"(workers={workers}, max_rounds={max_rounds}, resumed={len(results_by_num)}, todo={len(todo)}, escalate={escalate_model or 'none'}) ===",
        flush=True,
    )
    lock = threading.Lock()
    t_phase = time.perf_counter()

    def _run_one(prob: dict[str, Any]) -> dict[str, Any]:
        st = _pick_representative_step(prob)
        query = f"{st['reactant']} 在 {st['reagents']} 条件下转化为 {st['product']}（教材总表 {st['code']}，来自第 {prob['num']} 题）"
        t0 = time.perf_counter()
        try:
            res = generate_mechanism_with_llm(
                query,
                max_rounds=max_rounds,
                use_rag_prompt=False,
                allow_rag_fallback=False,
                escalate_model=escalate_model,
            )
            dt = round(time.perf_counter() - t0, 2)
            verified = bool(res.get("verified"))
            degraded = bool(res.get("degraded"))
            ok = verified and not degraded
            row = {
                "num": prob["num"],
                "section": prob["section"],
                "step_code": st["code"],
                "step_query": f"{st['reactant']} + {st['reagents']} -> {st['product']}",
                "ok": ok,
                "verified": verified,
                "degraded": degraded,
                "source": res.get("source", ""),
                "step_count": len(res.get("steps") or []),
                "elapsed_s": dt,
                "name_zh": res.get("name_zh", ""),
                "last_errors": list(res.get("_last_errors") or [])[:2],
            }
            if ok and res.get("overview_svg"):
                (svg_dir / f"P{prob['num']:02d}_mech.svg").write_text(res["overview_svg"], encoding="utf-8")
                with lock:
                    cards_by_num[prob["num"]] = {
                        "id": f"P{prob['num']:02d}",
                        "section": prob["section"],
                        "code": st["code"],
                        "query": row["step_query"],
                        "title": res.get("name_zh") or row["step_query"],
                        "summary": res.get("summary_zh") or "",
                        "svg": res["overview_svg"],
                        "steps": row["step_count"],
                        "elapsed_s": dt,
                    }
        except Exception as exc:
            dt = round(time.perf_counter() - t0, 2)
            row = {
                "num": prob["num"],
                "section": prob["section"],
                "step_code": st["code"],
                "step_query": f"{st['reactant']} + {st['reagents']} -> {st['product']}",
                "ok": False,
                "verified": False,
                "degraded": False,
                "source": "exception",
                "step_count": 0,
                "elapsed_s": dt,
                "last_errors": [str(exc)],
            }

        with lock:
            results_by_num[prob["num"]] = row
            done = len(results_by_num)
            passed = sum(1 for r in results_by_num.values() if r["ok"])
            tag = "PASS" if row["ok"] else ("DEGR" if row["degraded"] else "FAIL")
            print(
                f"  [{done:2d}/{len(selected)}] {tag} | #P{prob['num']:02d} ({st['code']:8s}) | "
                f"steps={row['step_count']} | {row['elapsed_s']:5.1f}s | cum={passed}/{done} ({passed/done*100:.1f}%) | "
                f"{row['step_query'][:42]}",
                flush=True,
            )
            if not row["ok"] and row["last_errors"]:
                print(f"       ↳ {row['last_errors'][0][:130]}", flush=True)
            ordered_ckpt = [results_by_num[k] for k in sorted(results_by_num)]
            ckpt_path.write_text(
                json.dumps({"phase2_checkpoint": ordered_ckpt}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        return row

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one, p) for p in todo]
        for f in as_completed(futs):
            f.result()

    ordered = [results_by_num[k] for k in sorted(results_by_num)]
    passed = [r for r in ordered if r["ok"]]
    lats = [r["elapsed_s"] for r in ordered]
    cards = [cards_by_num[k] for k in sorted(cards_by_num)]

    return {
        "total": len(ordered),
        "verified_6gate_pass": len(passed),
        "pass_rate": round(len(passed) / max(1, len(ordered)), 4),
        "degraded_count": sum(1 for r in ordered if r["degraded"]),
        "exception_count": sum(1 for r in ordered if r["source"] == "exception"),
        "failed_nums": [r["num"] for r in ordered if not r["ok"]],
        "wall_time_s": round(time.perf_counter() - t_phase, 2),
        "latency_s": {
            "mean": round(statistics.mean(lats), 2) if lats else 0.0,
            "p50": round(statistics.median(lats), 2) if lats else 0.0,
            "p95": round(sorted(lats)[int(0.95 * (len(lats) - 1))], 2) if lats else 0.0,
            "max": round(max(lats), 2) if lats else 0.0,
        },
        "cases": ordered,
    }, cards


def write_showcase_html(out_html: Path, model: str, cards: list[dict[str, Any]]) -> None:
    blocks = []
    for c in cards:
        svg_inline = c["svg"].split("?>", 1)[-1].strip()
        blocks.append(
            f"""
            <article class="card">
              <div class="meta">
                <span class="pill">{html.escape(c['id'])} · {html.escape(c['code'])}</span>
                <span class="pill ok">6-Gate PASS · {c['elapsed_s']:.1f}s</span>
                <h2>{html.escape(c['title'])}</h2>
                <p><strong>题集步骤：</strong>{html.escape(c['query'])}</p>
                <p>{html.escape(c['summary'])}</p>
              </div>
              <div class="svg-wrap">{svg_inline}</div>
            </article>
            """
        )
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>82题合成题集 · Zero-RAG 机理压测图集 ({html.escape(model)})</title>
<style>
  body {{ margin: 0; padding: 24px; font-family: system-ui, -apple-system, 'Noto Sans SC', sans-serif; background: #f1f5f9; color: #0f172a; }}
  header {{ max-width: 1120px; margin: 0 auto 20px auto; background: #0f172a; color: #f8fafc; padding: 20px 24px; border-radius: 12px; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 20px; }}
  header p {{ margin: 0; color: #94a3b8; font-size: 13px; }}
  main {{ max-width: 1120px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }}
  .card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 12px; padding: 18px; }}
  .pill {{ display: inline-block; font-size: 11px; font-weight: 600; background: #e2e8f0; color: #1e293b; padding: 3px 8px; border-radius: 999px; margin-right: 6px; }}
  .pill.ok {{ background: #dcfce7; color: #166534; }}
  h2 {{ margin: 8px 0 4px 0; font-size: 17px; }}
  p {{ margin: 0 0 8px 0; font-size: 13px; color: #475569; }}
  .svg-wrap {{ overflow-x: auto; }}
  .svg-wrap svg {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
</style>
</head>
<body>
  <header>
    <h1>《有机合成题集（82题）》Zero-RAG 机理推导压测图集 · {html.escape(model)}</h1>
    <p>共 {len(cards)} 道来自 82 道教材合成题的关键基元步骤通过全部 6-Gate 电子守恒与排版校验</p>
  </header>
  <main>{''.join(blocks)}</main>
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--md", default=str(DEFAULT_MD_PATH), help="Path to 合成题集.md")
    parser.add_argument("--model", default="", help="Override Magpie model ID (default: .env)")
    parser.add_argument("--phases", default="1,2", help="Comma-separated phases: 1 (82 synthesis), 2 (82 key-step mechanisms)")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent workers against Magpie")
    parser.add_argument("--max-rounds-p1", type=int, default=3)
    parser.add_argument("--max-rounds-p2", type=int, default=4)
    parser.add_argument("--tag", default="zcode_glm53", help="Output filename tag")
    parser.add_argument("--resume", action="store_true", help="Resume Phase 1/2 from checkpoint JSON")
    parser.add_argument("--nums", default="", help="Optional comma-separated problem numbers to run")
    parser.add_argument("--escalate-model", default="", help="Optional stronger Magpie model for round>=3 retry escalation")
    args = parser.parse_args()

    PROVIDER_REGISTRY.reload_from_env()
    if args.model:
        PROVIDER_REGISTRY._config.mode = "llm_hybrid"
        PROVIDER_REGISTRY._config.base_url = "http://127.0.0.1:3425/v1"
        PROVIDER_REGISTRY._config.model = args.model
    cfg = PROVIDER_REGISTRY.get_config()

    problems = parse_82_problems(Path(args.md))
    if args.nums.strip():
        want = {int(x.strip()) for x in args.nums.split(",") if x.strip()}
        problems = [p for p in problems if p["num"] in want]
    # Verify compound resolution upfront
    unresolved = [
        (p["num"], p["start"], p["target"])
        for p in problems
        if resolve_compound(p["start"]) is None or resolve_compound(p["target"]) is None
    ]
    print(
        f"Loaded {len(problems)} synthesis problems ({sum(len(p['ref_steps']) for p in problems)} total ref steps) | "
        f"Resolved start+target: {len(problems) - len(unresolved)}/{len(problems)} | model={cfg.model}",
        flush=True,
    )
    if unresolved:
        print("UNRESOLVED:", unresolved, flush=True)

    root = Path(__file__).resolve().parents[1]
    out_dir = root / "out" / "stress_test"
    svg_dir = out_dir / f"synth82_{args.tag}_svgs"
    svg_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"synth82_{args.tag}_summary.json"

    phases = {p.strip() for p in args.phases.split(",") if p.strip()}
    t0 = time.perf_counter()
    summary: dict[str, Any] = {
        "source_md": str(args.md),
        "model": cfg.model,
        "base_url": cfg.base_url,
        "problem_count": len(problems),
        "resolved_count": len(problems) - len(unresolved),
    }

    if "1" in phases:
        summary["phase1_synthesis_82"] = run_phase1_synthesis(
            problems,
            workers=args.workers,
            max_rounds=args.max_rounds_p1,
            out_json=out_json,
            resume=args.resume,
        )

    if "2" in phases:
        p2_sum, cards = run_phase2_mechanisms(
            problems,
            workers=args.workers,
            max_rounds=args.max_rounds_p2,
            svg_dir=svg_dir,
            out_json=out_json,
            resume=args.resume,
            escalate_model=args.escalate_model.strip() or None,
            limit=len(problems),
        )
        summary["phase2_mechanisms_82"] = p2_sum
        if cards:
            out_html = out_dir / f"synth82_{args.tag}_showcase.html"
            write_showcase_html(out_html, cfg.model, cards)
            print(f"\nShowcase written ({len(cards)} SVGs) -> {out_html}", flush=True)

    summary["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Final 82-problem stress test summary -> {out_json} ({summary['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()

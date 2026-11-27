"""Neuro-Symbolic LLM Stress Test Suite (Magpie / zcode) across 4 tracks:
  - Track A: 20 diverse Zero-RAG OOD mechanisms (use_rag_prompt=False, allow_rag_fallback=False)
  - Track B: 10 exam-style production hybrid queries via FastAPI /api/mechanism/query & SSE stream
  - Track C: 8 multi-step synthesis planning tasks (force_llm=True) + lazy step-mechanism expansion
  - Track D: 4x concurrent burst stability & thread-safety test on FastAPI SSE endpoints
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import html
import json
from pathlib import Path
import statistics
import time
from typing import Any

from fastapi.testclient import TestClient

from orgchem_mech.api.app import create_app
from orgchem_mech.api.dev_trace import DEV_TRACE_STORE
from orgchem_mech.api.llm_engine import (
    expand_step_mechanism_with_llm,
    generate_mechanism_with_llm,
    plan_synthesis_with_llm,
)
from orgchem_mech.api.providers import PROVIDER_REGISTRY

# ---------------------------------------------------------------------------
# Track A: 20 Diverse Zero-RAG Out-of-Distribution Organic Mechanisms
# ---------------------------------------------------------------------------
TRACK_A_CASES: list[dict[str, str]] = [
    {"id": "A01_sn2_cn", "category": "SN2", "query": "1-溴丁烷与氰化钠在 DMSO 中发生 SN2 亲核取代生成戊腈"},
    {"id": "A02_e2_elim", "category": "E2", "query": "2-溴丙烷与乙醇钠发生 E2 消除反应生成丙烯"},
    {"id": "A03_alkene_hydr", "category": "AdE", "query": "丙烯在稀硫酸水溶液中发生酸催化亲电加成水合生成 2-丙醇"},
    {"id": "A04_epoxide_acid", "category": "Epoxide", "query": "环氧丙烷在酸催化甲醇中发生区域选择性开环生成 2-甲氧基-1-丙醇"},
    {"id": "A05_baeyer_villiger", "category": "Rearrangement", "query": "Baeyer-Villiger 氧化重排（环己酮与过氧乙酸反应生成 ε-己内酯）"},
    {"id": "A06_beckmann", "category": "Rearrangement", "query": "Beckmann 重排（环己酮肟在酸催化下重排生成 ε-己内酰胺）"},
    {"id": "A07_wittig", "category": "Carbonyl", "query": "Wittig 反应（三苯基亚甲基膦或三甲基亚甲基膦叶立德与苯甲醛反应生成苯乙烯）"},
    {"id": "A08_hofmann", "category": "Rearrangement", "query": "Hofmann 酰胺降解重排核心步（N-溴乙酰胺在碱作用下经异氰酸甲酯重排）"},
    {"id": "A09_pinacol", "category": "Rearrangement", "query": "Pinacol 重排（2,3-二甲基-2,3-丁二醇在酸催化下重排生成频哪酮）"},
    {"id": "A10_claisen", "category": "Enolate", "query": "Claisen 酯缩合（两分子乙酸乙酯在乙醇钠催化下缩合生成乙酰乙酸乙酯）"},
    {"id": "A11_michael", "category": "ConjugateAdd", "query": "Michael 1,4-共轭加成（丙二酸二甲酯碳负离子加成到丁烯酮）"},
    {"id": "A12_robinson", "category": "Enolate", "query": "Robinson 关环第一步（环己酮烯醇负离子对甲基乙烯基酮的 1,4-亲核加成）"},
    {"id": "A13_diels_alder", "category": "Pericyclic", "query": "Diels-Alder [4+2] 环加成反应（1,3-丁二烯与丙烯醛协同环化）"},
    {"id": "A14_sear_anisole", "category": "SEAr", "query": "苯甲醚的对位亲电硝化反应（硝酰阳离子进攻生成 σ-络合物并脱质子）"},
    {"id": "A15_snar_dncb", "category": "SNAr", "query": "2,4-二硝基氯苯与甲胺的亲核芳香取代（SNAr 加成-消除机理）"},
    {"id": "A16_cannizzaro", "category": "Redox", "query": "Cannizzaro 歧化反应关键步（苯甲醛在浓 NaOH 下经氢负离子分子间转移）"},
    {"id": "A17_gabriel", "category": "SN2_Hetero", "query": "Gabriel 伯胺合成关键步（邻苯二甲酰亚胺钾负离子与溴乙烷的 SN2 烷化）"},
    {"id": "A18_strecker", "category": "Carbonyl", "query": "Strecker 氨基酸合成关键步（乙醛亚胺离子与氰负离子的亲核加成）"},
    {"id": "A19_radical_cl", "category": "Radical", "query": "甲烷与氯自由基光照自由基链增长机理（夺氢与氯转移两步）"},
    {"id": "A20_hemiacetal_ring", "category": "Carbohydrate", "query": "5-羟基戊醛在酸催化下发生分子内环化形成六元环半缩醛"},
]

# ---------------------------------------------------------------------------
# Track B: 10 Exam-Style Natural Language Queries (Production Hybrid Mode, force_llm=True)
# ---------------------------------------------------------------------------
TRACK_B_CASES: list[dict[str, str]] = [
    {"id": "B01_exam_aldol", "query": "乙醛在稀氢氧化钠水溶液中加热发生羟醛缩合并脱水生成巴豆醛"},
    {"id": "B02_exam_fischer", "query": "乙酸与乙醇在浓硫酸催化下发生 Fischer 酯化反应的机理"},
    {"id": "B03_exam_friedel", "query": "苯与乙酰氯在无水三氯化铝催化下的 Friedel-Crafts 酰基化反应"},
    {"id": "B04_exam_grignard", "query": "甲基格氏试剂加成到丙酮生成叔丁醇的核心亲核加成机理"},
    {"id": "B05_exam_mannich", "query": "丙酮、甲醛与二甲胺在酸催化下发生 Mannich 反应的亚胺正离子进攻机理"},
    {"id": "B06_exam_haloform", "query": "苯乙酮在碱性碘溶液中的卤仿反应关键断键机理"},
    {"id": "B07_exam_reimer", "query": "苯酚与氯仿在强碱条件下的 Reimer-Tiemann 甲酰化核心步（二氯卡宾进攻酚氧负离子）"},
    {"id": "B08_exam_knoevenagel", "query": "苯甲醛与丙二酸二乙酯在哌啶催化下的 Knoevenagel 缩合机理"},
    {"id": "B09_exam_claisen_rearr", "query": "烯丙基苯基醚加热发生 [3,3]-σ 迁移 Claisen 重排反应"},
    {"id": "B10_exam_ester_hydro", "query": "乙酸甲酯在氢氧化钠水溶液中的皂化（碱性水解）机理"},
]

# ---------------------------------------------------------------------------
# Track C: 8 Multi-Step Synthesis Route Planning Cases (force_llm=True)
# ---------------------------------------------------------------------------
TRACK_C_CASES: list[dict[str, Any]] = [
    {"id": "C01_m_bromonitro", "start": "苯", "target": "间溴硝基苯", "max_steps": 3, "constraints": ["textbook_only"]},
    {"id": "C02_p_bromoaniline", "start": "苯", "target": "对溴苯胺", "max_steps": 4, "constraints": ["textbook_only"]},
    {"id": "C03_1_propanol", "start": "丙烯", "target": "1-丙醇", "max_steps": 2, "constraints": ["anti_markovnikov"]},
    {"id": "C04_butanal", "start": "乙醇", "target": "丁醛", "max_steps": 4, "constraints": []},
    {"id": "C05_propanoic", "start": "溴乙烷", "target": "丙酸", "max_steps": 3, "constraints": []},
    {"id": "C06_adipic", "start": "环己醇", "target": "己二酸", "max_steps": 3, "constraints": []},
    {"id": "C07_benzoic", "start": "苯", "target": "苯甲酸", "max_steps": 3, "constraints": []},
    {"id": "C08_p_nitrobenzoic", "start": "甲苯", "target": "对硝基苯甲酸", "max_steps": 3, "constraints": []},
]


def _classify_error(err: str) -> str:
    if "ERR_ARROW_COLLISION_BLOCKED" in err:
        return "gate6_arrow_collision"
    if "ERR_ARROW_SPAN_EXCEEDED" in err:
        return "gate6_arrow_span"
    if "Could not decompose Delta-B" in err or "无法推导电子箭头" in err:
        return "arrow_infer_decompose"
    if "价态/语法错误" in err or "Explicit valence" in err or "语法非法" in err:
        return "smiles_valence_syntax"
    if "不守恒" in err or "stoichiometry" in err:
        return "stoichiometry_unbalanced"
    if "JSON 解析" in err or "未找到完整的" in err or "finish_reason=length" in err:
        return "json_parse_or_truncation"
    if "HTTP " in err or "timeout" in err.lower() or "timed out" in err.lower():
        return "gateway_http_or_timeout"
    return "other"


def _collect_trace_stats(prev_len: int) -> dict[str, Any]:
    """Extract per-call metrics recorded in DEV_TRACE_STORE since prev_len."""
    all_traces = list(reversed(DEV_TRACE_STORE.list_traces(limit=200)))
    new_traces = all_traces[prev_len:] if prev_len < len(all_traces) else []
    llm_calls = [t for t in new_traces if t.get("kind") in ("llm_mechanism", "llm_synthesis")]
    gate_events = [t for t in new_traces if t.get("kind") in ("gate_verification", "synthesis_check")]

    llm_latencies = [int(t.get("latency_ms") or 0) for t in llm_calls]
    reasoning_lens = [int((t.get("raw_output") or {}).get("reasoning_len") or 0) for t in llm_calls]
    content_lens = [int((t.get("raw_output") or {}).get("content_len") or 0) for t in llm_calls]
    parse_errors = [t for t in llm_calls if t.get("status") != "ok"]

    retry_diagnostics: list[str] = []
    repairs: list[str] = []
    for g in gate_events:
        if g.get("status") == "retry":
            retry_diagnostics.extend(g.get("diagnostics") or [])
        if g.get("status") == "verified":
            po = g.get("parsed_output") or {}
            if isinstance(po.get("repairs"), list):
                repairs.extend(po["repairs"])

    return {
        "llm_rounds": len(llm_calls),
        "llm_latencies_ms": llm_latencies,
        "reasoning_lens": reasoning_lens,
        "content_lens": content_lens,
        "parse_errors": len(parse_errors),
        "retry_diagnostics": retry_diagnostics,
        "repairs": repairs,
    }


def run_track_a(max_rounds: int, svg_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    print(f"\n=== Track A: Zero-RAG OOD Mechanisms ({len(TRACK_A_CASES)} cases, max_rounds={max_rounds}) ===", flush=True)
    results: list[dict[str, Any]] = []
    showcase_cards: list[dict[str, Any]] = []
    err_taxonomy = Counter()
    repair_counter = Counter()

    for idx, case in enumerate(TRACK_A_CASES, 1):
        DEV_TRACE_STORE.clear()
        t0 = time.perf_counter()
        try:
            res = generate_mechanism_with_llm(
                case["query"],
                max_rounds=max_rounds,
                use_rag_prompt=False,
                allow_rag_fallback=False,
            )
            dt = round(time.perf_counter() - t0, 2)
            tr = _collect_trace_stats(0)
            verified = bool(res.get("verified"))
            degraded = bool(res.get("degraded"))
            src = str(res.get("source") or "")
            step_cnt = len(res.get("steps") or [])
            last_errs = list(res.get("_last_errors") or [])

            for e in tr["retry_diagnostics"] + last_errs:
                err_taxonomy[_classify_error(e)] += 1
            for r in tr["repairs"]:
                repair_counter[r.split(":", 1)[-1].strip()] += 1

            row = {
                "id": case["id"],
                "category": case["category"],
                "query": case["query"],
                "ok": verified and not degraded,
                "verified": verified,
                "degraded": degraded,
                "source": src,
                "step_count": step_cnt,
                "elapsed_s": dt,
                **tr,
                "last_errors": last_errs[:4],
                "name_zh": res.get("name_zh", ""),
            }
            results.append(row)

            if verified and not degraded and res.get("overview_svg"):
                svg_path = svg_dir / f"{case['id']}.svg"
                svg_path.write_text(res["overview_svg"], encoding="utf-8")
                showcase_cards.append(
                    {
                        "id": case["id"],
                        "track": "Track A (Zero-RAG)",
                        "badge": f"R{tr['llm_rounds']} · {dt:.1f}s",
                        "title": res.get("name_zh") or case["query"],
                        "summary": res.get("summary_zh") or "",
                        "svg": res["overview_svg"],
                        "steps": step_cnt,
                        "repairs": ", ".join(tr["repairs"]) or "direct",
                    }
                )

            status_tag = "PASS" if row["ok"] else ("DEGRADED" if degraded else "FAIL")
            print(
                f"  [{idx:2d}/{len(TRACK_A_CASES)}] {status_tag:8s} | {case['id']:18s} | R={tr['llm_rounds']} | "
                f"{dt:5.1f}s | steps={step_cnt} | reason={sum(tr['reasoning_lens']):5d} | {res.get('name_zh','')[:20]}",
                flush=True,
            )
            if not row["ok"] and last_errs:
                print(f"       ↳ {last_errs[0][:140]}", flush=True)
        except Exception as exc:
            dt = round(time.perf_counter() - t0, 2)
            tr = _collect_trace_stats(0)
            err_str = str(exc)
            err_taxonomy[_classify_error(err_str)] += 1
            results.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "query": case["query"],
                    "ok": False,
                    "verified": False,
                    "degraded": False,
                    "source": "exception",
                    "step_count": 0,
                    "elapsed_s": dt,
                    **tr,
                    "last_errors": [err_str],
                }
            )
            print(f"  [{idx:2d}/{len(TRACK_A_CASES)}] EXC      | {case['id']:18s} | {dt:5.1f}s | {err_str[:100]}", flush=True)

    passed = [r for r in results if r["ok"]]
    r1_passed = [r for r in passed if r["llm_rounds"] == 1]
    latencies = [r["elapsed_s"] for r in results]
    summary = {
        "total": len(results),
        "verified_6gate_pass": len(passed),
        "verified_pass_rate": round(len(passed) / max(1, len(results)), 4),
        "first_round_pass": len(r1_passed),
        "first_round_pass_rate": round(len(r1_passed) / max(1, len(results)), 4),
        "degraded_count": sum(1 for r in results if r["degraded"]),
        "exception_count": sum(1 for r in results if r["source"] == "exception"),
        "mean_rounds_on_pass": round(statistics.mean([r["llm_rounds"] for r in passed]), 2) if passed else 0.0,
        "latency_s": {
            "mean": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "p50": round(statistics.median(latencies), 2) if latencies else 0.0,
            "max": round(max(latencies), 2) if latencies else 0.0,
        },
        "retry_and_fail_taxonomy": dict(err_taxonomy),
        "symbolic_repair_methods": dict(repair_counter),
        "cases": results,
    }
    return summary, showcase_cards


def run_track_b(svg_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    print(f"\n=== Track B: Production Hybrid API (/api/mechanism/query, force_llm=True, {len(TRACK_B_CASES)} cases) ===", flush=True)
    app = create_app()
    client = TestClient(app)
    results: list[dict[str, Any]] = []
    showcase_cards: list[dict[str, Any]] = []
    src_counts = Counter()

    for idx, case in enumerate(TRACK_B_CASES, 1):
        DEV_TRACE_STORE.clear()
        t0 = time.perf_counter()
        use_sse = idx in (1, 5, 10)
        try:
            if use_sse:
                resp = client.post(
                    "/api/mechanism/query/stream",
                    json={"query": case["query"], "force_llm": True},
                )
                assert resp.status_code == 200, f"HTTP {resp.status_code}"
                body: dict[str, Any] = {}
                cur_ev = ""
                for line in resp.text.splitlines():
                    if line.startswith("event: "):
                        cur_ev = line[7:].strip()
                    elif line.startswith("data: ") and cur_ev == "result":
                        body = json.loads(line[6:])
                    elif line.startswith("data: ") and cur_ev == "error":
                        raise RuntimeError(json.loads(line[6:]).get("message_zh", "SSE error"))
            else:
                resp = client.post(
                    "/api/mechanism/query",
                    json={"query": case["query"], "force_llm": True},
                )
                assert resp.status_code == 200, f"HTTP {resp.status_code}"
                body = resp.json()

            dt = round(time.perf_counter() - t0, 2)
            tr = _collect_trace_stats(0)
            mech = body.get("mechanism") or {}
            verified = bool(body.get("matched")) and bool(mech.get("verified"))
            degraded = bool(mech.get("degraded"))
            src = str(mech.get("source") or "unmatched")
            src_counts[src] += 1
            step_cnt = len(mech.get("steps") or [])

            row = {
                "id": case["id"],
                "query": case["query"],
                "sse": use_sse,
                "ok": verified and not degraded,
                "verified": verified,
                "degraded": degraded,
                "source": src,
                "step_count": step_cnt,
                "elapsed_s": dt,
                **tr,
                "name_zh": mech.get("name_zh", ""),
            }
            results.append(row)

            if verified and not degraded and mech.get("overview_svg"):
                (svg_dir / f"{case['id']}.svg").write_text(mech["overview_svg"], encoding="utf-8")
                showcase_cards.append(
                    {
                        "id": case["id"],
                        "track": "Track B (Hybrid API)",
                        "badge": f"{src} · R{tr['llm_rounds']} · {dt:.1f}s",
                        "title": mech.get("name_zh") or case["query"],
                        "summary": mech.get("summary_zh") or "",
                        "svg": mech["overview_svg"],
                        "steps": step_cnt,
                        "repairs": ", ".join(tr["repairs"]) or "direct",
                    }
                )

            tag = "PASS" if row["ok"] else ("DEGRADED" if degraded else "FAIL")
            print(
                f"  [{idx:2d}/{len(TRACK_B_CASES)}] {tag:8s} | {case['id']:18s} | src={src:16s} | "
                f"R={tr['llm_rounds']} | {dt:5.1f}s | steps={step_cnt} {'[SSE]' if use_sse else ''}",
                flush=True,
            )
        except Exception as exc:
            dt = round(time.perf_counter() - t0, 2)
            src_counts["exception"] += 1
            results.append({"id": case["id"], "query": case["query"], "ok": False, "source": "exception", "elapsed_s": dt, "error": str(exc)})
            print(f"  [{idx:2d}/{len(TRACK_B_CASES)}] EXC      | {case['id']:18s} | {dt:5.1f}s | {exc}", flush=True)

    passed = [r for r in results if r["ok"]]
    latencies = [r["elapsed_s"] for r in results]
    return {
        "total": len(results),
        "verified_pass": len(passed),
        "verified_pass_rate": round(len(passed) / max(1, len(results)), 4),
        "by_source": dict(src_counts),
        "latency_s": {
            "mean": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "p50": round(statistics.median(latencies), 2) if latencies else 0.0,
            "max": round(max(latencies), 2) if latencies else 0.0,
        },
        "cases": results,
    }, showcase_cards


def run_track_c() -> dict[str, Any]:
    print(f"\n=== Track C: Multi-Step Synthesis Planning + Step Expansion ({len(TRACK_C_CASES)} routes) ===", flush=True)
    results: list[dict[str, Any]] = []
    expanded_tests: list[dict[str, Any]] = []

    for idx, case in enumerate(TRACK_C_CASES, 1):
        DEV_TRACE_STORE.clear()
        t0 = time.perf_counter()
        try:
            res = plan_synthesis_with_llm(
                case["start"],
                case["target"],
                max_steps=case["max_steps"],
                constraints=case["constraints"],
                max_rounds=3,
            )
            dt = round(time.perf_counter() - t0, 2)
            tr = _collect_trace_stats(0)
            found = bool(res.get("found"))
            steps = res.get("steps") or []
            row = {
                "id": case["id"],
                "route": f"{case['start']} -> {case['target']}",
                "max_steps": case["max_steps"],
                "constraints": case["constraints"],
                "found": found,
                "step_count": len(steps),
                "elapsed_s": dt,
                **tr,
                "step_titles": [s.get("title_zh") for s in steps],
                "error_zh": res.get("error_zh", ""),
            }
            results.append(row)
            tag = "PASS" if found else "FAIL"
            print(
                f"  [{idx:2d}/{len(TRACK_C_CASES)}] {tag:4s} | {case['id']:18s} | {case['start']}→{case['target']} | "
                f"steps={len(steps)}/{case['max_steps']} | R={tr['llm_rounds']} | {dt:5.1f}s",
                flush=True,
            )
            if not found and tr["retry_diagnostics"]:
                print(f"       ↳ {tr['retry_diagnostics'][-1][:130]}", flush=True)

            # Expand the first 3 found routes' Step 1 to stress-test lazy step-mechanism expansion
            if found and steps and len(expanded_tests) < 3:
                st = steps[0]
                t1 = time.perf_counter()
                exp = expand_step_mechanism_with_llm(
                    title_zh=st["title_zh"],
                    reactant_smiles=st["reactant_smiles"],
                    product_smiles=st["product_smiles"],
                    reagents=st.get("reagents", ""),
                    conditions=st.get("conditions", ""),
                )
                dt_e = round(time.perf_counter() - t1, 2)
                exp_ok = bool(exp.get("verified")) and not bool(exp.get("degraded"))
                expanded_tests.append(
                    {
                        "route_id": case["id"],
                        "step_title": st["title_zh"],
                        "rxn": f"{st['reactant_smiles']}>>{st['product_smiles']}",
                        "ok": exp_ok,
                        "source": exp.get("source"),
                        "elapsed_s": dt_e,
                    }
                )
                print(
                    f"       ↳ Expand Step 1 ({st['title_zh'][:18]}): {'PASS' if exp_ok else 'DEGRADED'} "
                    f"src={exp.get('source')} {dt_e:.1f}s",
                    flush=True,
                )
        except Exception as exc:
            dt = round(time.perf_counter() - t0, 2)
            results.append({"id": case["id"], "route": f"{case['start']} -> {case['target']}", "found": False, "elapsed_s": dt, "error": str(exc)})
            print(f"  [{idx:2d}/{len(TRACK_C_CASES)}] EXC  | {case['id']:18s} | {dt:5.1f}s | {exc}", flush=True)

    passed = [r for r in results if r.get("found")]
    latencies = [r["elapsed_s"] for r in results]
    return {
        "total": len(results),
        "routes_found_and_rdkit_continuous": len(passed),
        "route_pass_rate": round(len(passed) / max(1, len(results)), 4),
        "step_expansions_tested": len(expanded_tests),
        "step_expansions_verified": sum(1 for e in expanded_tests if e["ok"]),
        "step_expansions": expanded_tests,
        "latency_s": {
            "mean": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "p50": round(statistics.median(latencies), 2) if latencies else 0.0,
            "max": round(max(latencies), 2) if latencies else 0.0,
        },
        "cases": results,
    }


def run_track_d() -> dict[str, Any]:
    print("\n=== Track D: 4x Concurrent Burst Stability Test (FastAPI SSE + Magpie zcode) ===", flush=True)
    app = create_app()
    burst_queries = [
        "溴乙烷与氰化钠发生 SN2 取代生成丙腈",
        "丙酮与氰化氢碱催化加成生成丙酮氰醇",
        "1,3-丁二烯与乙烯的 Diels-Alder [4+2] 环加成",
        "苯与溴在三溴化铁催化下的亲电溴代机理",
    ]
    t0 = time.perf_counter()

    def _worker(q: str) -> dict[str, Any]:
        ts = time.perf_counter()
        local_client = TestClient(app)
        resp = local_client.post("/api/mechanism/query/stream", json={"query": q, "force_llm": True})
        dt = round(time.perf_counter() - ts, 2)
        if resp.status_code != 200:
            return {"query": q, "ok": False, "http": resp.status_code, "elapsed_s": dt}
        body: dict[str, Any] = {}
        cur_ev = ""
        for line in resp.text.splitlines():
            if line.startswith("event: "):
                cur_ev = line[7:].strip()
            elif line.startswith("data: ") and cur_ev == "result":
                body = json.loads(line[6:])
        mech = body.get("mechanism") or {}
        ok = bool(body.get("matched")) and bool(mech.get("verified")) and not bool(mech.get("degraded"))
        return {
            "query": q,
            "ok": ok,
            "http": resp.status_code,
            "source": mech.get("source"),
            "steps": len(mech.get("steps") or []),
            "elapsed_s": dt,
        }

    out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_worker, q) for q in burst_queries]
        for fut in as_completed(futs):
            item = fut.result()
            out.append(item)
            print(
                f"  [BURST] {'PASS' if item['ok'] else 'FAIL'} | {item['elapsed_s']:5.1f}s | "
                f"src={item.get('source')} | steps={item.get('steps')} | {item['query'][:24]}",
                flush=True,
            )

    wall_s = round(time.perf_counter() - t0, 2)
    return {
        "concurrency": 4,
        "wall_time_s": wall_s,
        "passed": sum(1 for x in out if x["ok"]),
        "total": len(out),
        "cases": out,
    }


def write_showcase_html(out_html: Path, model: str, cards: list[dict[str, Any]]) -> None:
    blocks = []
    for c in cards:
        svg_inline = c["svg"].split("?>", 1)[-1].strip()
        blocks.append(
            f"""
            <article class="card">
              <div class="meta">
                <div>
                  <span class="pill">{html.escape(c['track'])}</span>
                  <span class="pill ok">{html.escape(c['badge'])}</span>
                  <h2>{html.escape(c['title'])}</h2>
                  <p>{html.escape(c['summary'])}</p>
                </div>
              </div>
              <div class="svg-wrap">{svg_inline}</div>
              <div class="foot">
                <span>id: <code>{html.escape(c['id'])}</code></span>
                <span>steps: {c['steps']}</span>
                <span>repair: <code>{html.escape(c['repairs'])}</code></span>
              </div>
            </article>
            """
        )
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>LLM Neuro-Symbolic Stress Test Showcase ({html.escape(model)})</title>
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
  p {{ margin: 0 0 12px 0; font-size: 13px; color: #475569; }}
  .svg-wrap {{ overflow-x: auto; }}
  .svg-wrap svg {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
  .foot {{ margin-top: 10px; padding-top: 8px; border-top: 1px solid #e2e8f0; display: flex; gap: 16px; font-size: 12px; color: #475569; }}
</style>
</head>
<body>
  <header>
    <h1>Neuro-Symbolic LLM Stress Test · Magpie ({html.escape(model)})</h1>
    <p>{len(cards)} verified 6-Gate curved-arrow mechanisms generated live from natural-language prompts</p>
  </header>
  <main>{''.join(blocks)}</main>
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="", help="Override Magpie model ID (default: .env)")
    parser.add_argument("--tracks", default="A,B,C,D", help="Comma-separated tracks to run: A,B,C,D")
    parser.add_argument("--max-rounds", type=int, default=4, help="Max self-correction rounds for Track A")
    parser.add_argument("--tag", default="zcode_glm53", help="Output filename tag")
    args = parser.parse_args()

    PROVIDER_REGISTRY.reload_from_env()
    if args.model:
        PROVIDER_REGISTRY._config.mode = "llm_hybrid"
        PROVIDER_REGISTRY._config.base_url = "http://127.0.0.1:3425/v1"
        PROVIDER_REGISTRY._config.model = args.model

    cfg = PROVIDER_REGISTRY.get_config()
    print(f"Starting Neuro-Symbolic LLM Stress Test | base_url={cfg.base_url} | model={cfg.model}", flush=True)

    root = Path(__file__).resolve().parents[1]
    out_dir = root / "out" / "stress_test"
    svg_dir = out_dir / f"llm_{args.tag}_svgs"
    svg_dir.mkdir(parents=True, exist_ok=True)

    tracks = {t.strip().upper() for t in args.tracks.split(",") if t.strip()}
    t0 = time.perf_counter()
    summary: dict[str, Any] = {
        "model": cfg.model,
        "base_url": cfg.base_url,
        "tracks": sorted(tracks),
    }
    all_cards: list[dict[str, Any]] = []

    if "A" in tracks:
        a_sum, a_cards = run_track_a(max_rounds=args.max_rounds, svg_dir=svg_dir)
        summary["track_a_zero_rag"] = a_sum
        all_cards.extend(a_cards)

    if "B" in tracks:
        b_sum, b_cards = run_track_b(svg_dir=svg_dir)
        summary["track_b_hybrid_api"] = b_sum
        all_cards.extend(b_cards)

    if "C" in tracks:
        summary["track_c_synthesis"] = run_track_c()

    if "D" in tracks:
        summary["track_d_concurrency"] = run_track_d()

    summary["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_json = out_dir / f"llm_{args.tag}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if all_cards:
        out_html = out_dir / f"llm_{args.tag}_showcase.html"
        write_showcase_html(out_html, cfg.model, all_cards)
        print(f"\nShowcase written ({len(all_cards)} SVGs) -> {out_html}", flush=True)

    print(f"Summary written ({summary['total_elapsed_s']}s) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()

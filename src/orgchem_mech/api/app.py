"""FastAPI application for the organic chemistry mechanism & synthesis web platform."""

from __future__ import annotations

import json
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Iterator, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..chem.arrow_infer import infer_arrows_from_mapped_rxn
from ..chem.forward_predictor import (
    PredictedPathwayCandidate,
    predict_substrate_reaction_pathways,
)
from ..chem.mechanism_chain_validator import audit_predicted_pathway
from ..chem.quantum_eht import (
    compute_molecule_quantum_profile,
    format_quantum_priors_xml_for_llm,
)
from ..chem.symbolic_repair import repair_and_validate_step
from ..schema import MechanismSpec
from .dev_trace import DEV_TRACE_STORE
from .knowledge_base import (
    CATALOG_BY_ID,
    CATALOG_REACTIONS,
    CHAPTER_METADATA,
    get_mechanism_spec_for_entry,
    render_molecule_svg,
    render_verified_mechanism_response,
    resolve_compound,
    search_catalog_mechanism,
    suggest_compounds,
)
from .llm_engine import (
    expand_step_mechanism_with_llm,
    generate_mechanism_with_llm,
    generate_route_mechanisms_batch_with_llm,
    plan_synthesis_with_llm,
)
from .providers import (
    ConnectivityTestResult,
    PROVIDER_REGISTRY,
    ProviderConfig,
    ProviderConfigUpdate,
)
from .synthesis_engine import plan_synthesis_route


class MechanismQueryRequest(BaseModel):
    query: str = Field(default="")
    reactant: str = Field(default="")
    conditions: str = Field(default="")
    prediction_mode: Literal["curated", "pure_predict"] = Field(default="curated")
    force_llm: bool = False


class ReactionPredictRequest(BaseModel):
    reactant: str = Field(default="")
    conditions: str = Field(default="")
    query: str = Field(default="")
    prediction_mode: Literal["curated", "pure_predict"] = Field(default="curated")
    force_llm: bool = False


class SynthesisPlanRequest(BaseModel):
    starting_material: str = Field(..., min_length=1)
    target_product: str = Field(..., min_length=1)
    max_steps: int = Field(default=4, ge=1, le=10)
    constraints: list[str] = Field(default_factory=list)
    free_text_constraints: str = ""
    force_llm: bool = False
    include_mechanisms: bool = True


class StepMechanismExpandRequest(BaseModel):
    title_zh: str
    reactant_smiles: str
    product_smiles: str
    reagents: str = ""
    conditions: str = ""
    mechanism_id: str | None = None
    force_llm: bool = False


class MoleculePreviewRequest(BaseModel):
    query: str = ""


class ProviderTestRequest(BaseModel):
    base_url: str | None = None
    model: str | None = None
    api_key: str | None = None


def _resolve_frontend_dist() -> Path | None:
    """Locate built Vite frontend/dist directory if present."""
    candidates = [
        Path(__file__).resolve().parents[3] / "frontend" / "dist",
        Path.cwd() / "frontend" / "dist",
    ]
    for p in candidates:
        if p.exists() and (p / "index.html").exists():
            return p
    return None


def _sse_event(event_name: str, data: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _run_with_sse(worker: Callable[[Callable[[str, int, int], None]], dict[str, Any]]) -> StreamingResponse:
    """Execute a blocking neuro-symbolic task in a background thread and stream SSE progress/result."""
    q: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

    def progress_cb(stage: str, step: int, total: int) -> None:
        q.put(("progress", {"stage": stage, "step": step, "total": total}))

    def runner() -> None:
        try:
            res = worker(progress_cb)
            q.put(("result", res))
        except Exception as exc:
            q.put(("error", {"message_zh": str(exc)}))
        finally:
            q.put(None)

    threading.Thread(target=runner, daemon=True).start()

    def gen() -> Iterator[str]:
        while True:
            item = q.get()
            if item is None:
                break
            ev, payload = item
            yield _sse_event(ev, payload)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _summarize_for_trace(obj: Any) -> Any:
    """Replace bulky SVG markup with compact length tags so Developer Mode stays crisp and fast."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(v, str) and ("svg" in k.lower()) and len(v) > 200:
                out[k] = f"<svg ... ({len(v)} chars)>"
            else:
                out[k] = _summarize_for_trace(v)
        return out
    if isinstance(obj, list):
        return [_summarize_for_trace(x) for x in obj]
    return obj


def _canon_unmapped(smiles: str) -> str:
    from rdkit import Chem

    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return smiles
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)


def _format_molecule_summary(smiles: str) -> dict[str, str]:
    resolved = resolve_compound(smiles)
    if resolved is not None:
        canon, name_zh, formula = resolved
    else:
        canon, name_zh, formula = smiles, smiles, ""
    return {
        "smiles": canon,
        "name_zh": name_zh,
        "formula": formula,
        "svg": render_molecule_svg(canon, width=210, height=128),
    }


def _render_cascade_reaction_svg(rct_smiles: str, prd_smiles: str, cond_label: str) -> str:
    """Render a clean side-by-side 2D reaction scheme SVG for multi-step cascade predictions."""
    import html as _html

    from .knowledge_base import render_molecule_svg

    r_svg = render_molecule_svg(rct_smiles, width=250, height=150)
    p_svg = render_molecule_svg(prd_smiles, width=250, height=150)
    # Strip outer <svg ...> tags to embed cleanly as nested <g> or <svg>
    cond_esc = _html.escape(cond_label[:48])
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 180" width="680" height="180" '
        'style="background:#ffffff;border-radius:10px;">'
        f'<svg x="10" y="15" width="250" height="150">{r_svg}</svg>'
        '<line x1="278" y1="90" x2="392" y2="90" stroke="#1e293b" stroke-width="2.2" />'
        '<polygon points="392,84 404,90 392,96" fill="#1e293b" />'
        f'<text x="340" y="76" text-anchor="middle" font-size="12" fill="#334155" font-family="sans-serif">{cond_esc}</text>'
        f'<svg x="415" y="15" width="250" height="150">{p_svg}</svg>'
        "</svg>"
    )


def _render_predicted_pathway_payload(cand: PredictedPathwayCandidate) -> dict[str, Any]:
    if cand.verified_spec is not None and not cand.is_macro_only:
        mech_rendered = dict(render_verified_mechanism_response(cand.verified_spec))
    else:
        # A reaction scheme can pass product checks without a verified arrow mechanism.
        audit = audit_predicted_pathway(cand)
        step_title = cand.steps_raw[0][0] if cand.steps_raw and not cand.is_macro_only else cand.reaction_name_zh
        step_cond = cand.steps_raw[0][1] if cand.steps_raw else cand.reagents_display
        step_expl = cand.steps_raw[0][3] if cand.steps_raw else cand.selectivity_rationale_zh
        scheme_svg = _render_cascade_reaction_svg(
            cand.reactant_smiles, cand.major_product_smiles, step_cond
        )
        mech_rendered = {
            "id": f"pred_{cand.pathway_id}",
            "code": "",
            "overview_svg": scheme_svg,
            "overall_svg": scheme_svg,
            "steps": [
                {
                    "step_index": 1,
                    "title": step_title,
                    "conditions": step_cond,
                    "explanation_zh": step_expl,
                    "description": step_expl,
                    "rxn_smiles": cand.overall_rxn_smiles,
                    "svg": scheme_svg,
                    "arrows": [],
                }
            ],
            "verified": False,
            "pathway_audit": {
                "passed_strict_gate": audit.passed_strict_gate,
                "issues": audit.issues,
                "macro_conservation_ok": audit.macro_conservation_ok,
                "macro_conservation_issues": audit.macro_conservation_issues,
            },
            "validation": {
                "valid": False,
                "blocked_for_publication": True,
                "gates": [],
            },
        }
    mech_rendered.update(
        {
            "is_macro_only": cand.is_macro_only,
            "is_astar_unfolded": cand.is_astar_unfolded,
            "name_zh": cand.reaction_name_zh,
            "name_en": cand.reaction_name_en,
            "chapter": cand.chapter,
            "family": cand.family,
            "reagents": cand.reagents_display,
            "summary_zh": cand.selectivity_rationale_zh,
            "key_points": [
                f"选择性判据：{cand.selectivity_type}",
                cand.selectivity_rationale_zh,
                f"Klopman-Salem 量子摄动评分：{cand.klopman_salem_score:+.2f}（静电荷项 {cand.quantum_score_breakdown.get('coulomb_charge_term', 0):+.2f}，前线轨道 FMO 项 {cand.quantum_score_breakdown.get('fmo_orbital_term', 0):+.2f}）",
            ],
            "source": "qem_forward_predicted",
            "degraded": False,
        }
    )
    prd_info = _format_molecule_summary(cand.major_product_smiles)
    return {
        "pathway_id": cand.pathway_id,
        "is_macro_only": cand.is_macro_only,
        "is_astar_unfolded": cand.is_astar_unfolded,
        "is_primary": cand.is_primary,
        "reaction_name_zh": cand.reaction_name_zh,
        "reaction_name_en": cand.reaction_name_en,
        "chapter": cand.chapter,
        "family": cand.family,
        "reagents": cand.reagents_display,
        "klopman_salem_score": cand.klopman_salem_score,
        "selectivity_type": cand.selectivity_type,
        "selectivity_rationale_zh": cand.selectivity_rationale_zh,
        "major_product": prd_info,
        "byproducts": cand.byproduct_smiles,
        "quantum_score_breakdown": cand.quantum_score_breakdown,
        "mechanism": mech_rendered,
    }


def _split_one_line_reactant_and_conditions(q: str) -> tuple[str, str] | None:
    """If a single-line query looks like 'Reactant + Reagent / Conditions' (without '->' or '>>'),
    extract (reactant_part, conditions_part) when the first token resolves to an organic substrate.
    """
    if ">>" in q or "->" in q or "⟶" in q or "→" in q:
        return None
    # Split on first ' + ' or '，' or ',' or ' / '
    import re

    m = re.split(r"\s+\+\s+|\s*[,，]\s*", q, maxsplit=1)
    if len(m) == 2:
        cand_rct, cand_cond = m[0].strip(), m[1].strip()
        if resolve_compound(cand_rct) is not None:
            return cand_rct, cand_cond
    # Or whole query is just a compound name/SMILES (e.g. "环己酮肟", "1-甲基环己烯")
    if resolve_compound(q) is not None:
        return q, ""
    return None


PURE_PREDICT_WARNING_ZH = (
    "由于技术限制，纯预测模式目前正确率较低，不建议用于考试以及作业。"
)


def _execute_mechanism_query(
    q: str = "",
    *,
    reactant: str = "",
    conditions: str = "",
    prediction_mode: str = "curated",
    force_llm: bool = False,
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> dict[str, Any]:
    q = q.strip()
    rct_in = reactant.strip()
    cond_in = conditions.strip()
    mode_norm = "pure_predict" if prediction_mode == "pure_predict" else "curated"
    beam_search_only = mode_norm == "pure_predict"

    if not q and not rct_in:
        raise ValueError("请输入反应物与条件，或输入反应名称/反应式。")

    if not q and rct_in:
        q = f"{rct_in} + {cond_in}" if cond_in else rct_in

    t0 = time.perf_counter()
    req_in = {
        "query": q,
        "reactant": rct_in,
        "conditions": cond_in,
        "prediction_mode": mode_norm,
        "force_llm": force_llm,
    }

    def _finish(result: dict[str, Any], *, status: str, source: str) -> dict[str, Any]:
        DEV_TRACE_STORE.record(
            kind="api_mechanism",
            title=f"反应与机理预测 · {q[:32]}",
            status=status,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            endpoint="/api/mechanism/query/stream",
            model=PROVIDER_REGISTRY.get_config().model if source.startswith("llm") else "qem_flow_local",
            input_payload=req_in,
            parsed_output=_summarize_for_trace(result),
            meta={"source": source, "matched": result.get("matched")},
        )
        return result

    # 0. Forward Reaction & Mechanism Prediction when user provides Reactant (+ Conditions)
    parsed_pair = (rct_in, cond_in) if rct_in else _split_one_line_reactant_and_conditions(q)
    q_profiles_for_llm: list[Any] = []
    if parsed_pair is not None and not force_llm:
        raw_rct, raw_cond = parsed_pair
        resolved_rct = resolve_compound(raw_rct)
        if resolved_rct is not None:
            rct_canon, rct_zh, rct_formula = resolved_rct
            if progress_cb:
                if beam_search_only:
                    progress_cb("正在执行纯预测：基元电子流束搜索 + GFN2-xTB + 本地 GNN…", 1, 3)
                else:
                    progress_cb("正在执行 GFN2-xTB 量子化学计算与手工维护库机理匹配…", 1, 3)
            q_profiles, cond_prof, pred_candidates = predict_substrate_reaction_pathways(
                rct_canon,
                raw_cond,
                beam_search_only=beam_search_only,
                use_xtb_rerank=beam_search_only,
            )
            q_profiles_for_llm = q_profiles

            if q_profiles:
                DEV_TRACE_STORE.record(
                    kind="quantum_eht",
                    title=f"3D EHT 量子轨道与 Klopman-Salem 评分 · {rct_zh}",
                    status="ok",
                    latency_ms=int(sum(p.computation_ms for p in q_profiles)),
                    endpoint="rdkit.Chem.rdEHTTools (YAeHMOP 3D)",
                    model="Extended-Huckel-CDFT",
                    input_payload={"reactant_smiles": rct_canon, "reactant_name_zh": rct_zh, "conditions": raw_cond},
                    raw_output={
                        "quantum_profiles": [p.to_trace_dict() for p in q_profiles],
                        "condition_switches": {
                            "raw": cond_prof.raw_conditions,
                            "tags": cond_prof.detected_reagent_tags,
                            "hsab_softness": cond_prof.hsab_softness,
                            "is_radical_or_photo": cond_prof.is_radical_or_photo,
                            "is_strong_acid": cond_prof.is_strong_acid,
                            "is_strong_base": cond_prof.is_strong_base,
                            "is_bulky_base": cond_prof.is_bulky_base,
                            "parsed_condition_json": cond_prof.parsed_json,
                        },
                    },
                    parsed_output={
                        "candidate_pathways": [
                            {
                                "pathway_id": c.pathway_id,
                                "reaction_name_zh": c.reaction_name_zh,
                                "major_product_smiles": c.major_product_smiles,
                                "klopman_salem_score": c.klopman_salem_score,
                                "selectivity_type": c.selectivity_type,
                                "quantum_score_breakdown": c.quantum_score_breakdown,
                            }
                            for c in pred_candidates
                        ]
                    },
                    diagnostics=[],
                )

            if pred_candidates:
                if progress_cb:
                    progress_cb("正在渲染底物专属电子推动弯箭头与产物结构…", 2, 3)
                rendered_pathways = [_render_predicted_pathway_payload(c) for c in pred_candidates[:4]]
                primary = rendered_pathways[0]
                rct_summary = {
                    "smiles": rct_canon,
                    "name_zh": rct_zh,
                    "formula": rct_formula,
                    "svg": render_molecule_svg(rct_canon, width=210, height=128),
                }
                _, suggestions = search_catalog_mechanism(f"{rct_zh} {raw_cond}")
                return _finish(
                    {
                        "matched": True,
                        "prediction_mode": mode_norm,
                        "mode_warning_zh": PURE_PREDICT_WARNING_ZH if beam_search_only else "",
                        "prediction": {
                            "prediction_mode": mode_norm,
                            "mode_warning_zh": PURE_PREDICT_WARNING_ZH if beam_search_only else "",
                            "reactant": rct_summary,
                            "conditions": raw_cond or primary["reagents"],
                            "major_product": primary["major_product"],
                            "byproducts": primary["byproducts"],
                            "selectivity_type": primary["selectivity_type"],
                            "selectivity_rationale_zh": primary["selectivity_rationale_zh"],
                            "parsed_condition_json": cond_prof.parsed_json,
                            "pathways": rendered_pathways,
                        },
                        "mechanism": primary["mechanism"],
                        "suggestions": [
                            {"id": r.id, "code": r.code, "name_zh": r.name_zh, "name_en": r.name_en, "reagents": r.reagents}
                            for r in suggestions
                        ][:4],
                    },
                    status="ok",
                    source="pure_elementary_beam" if beam_search_only else "qem_forward_predicted",
                )

            if beam_search_only:
                return _finish(
                    {
                        "matched": False,
                        "prediction_mode": mode_norm,
                        "mode_warning_zh": PURE_PREDICT_WARNING_ZH,
                        "message_zh": "纯预测模式暂未推演出通过电子守恒校验的基元路径，建议切换至「手工维护库」查看结果。",
                        "suggestions": [],
                    },
                    status="unmatched",
                    source="pure_elementary_beam",
                )

    # 1. Direct reaction SMILES (A>>B or unmapped A + B -> C + D) -> symbolic auto-repair + 6-gate verification
    if (">>" in q or "->" in q) and not force_llm:
        rep = repair_and_validate_step(
            q,
            step_index=1,
            title="基元步电子推动转化",
            description="从高电子云密度位点（孤对电子或成键电子对）流向缺电子中心，同步完成断键与成键。",
            run_visual_gate=True,
        )
        if rep.ok and rep.step_spec is not None:
            spec = MechanismSpec(
                id="custom_reaction",
                name="自定义反应机理推导",
                chapter="自由工作台",
                summary="已基于电子守恒与化学拓扑自动推导该基元步的弯箭头流向。",
                balance_mode="strict",
                steps=[rep.step_spec],
            )
            rendered = render_verified_mechanism_response(spec)
            if rendered["verified"]:
                rendered["source"] = "local_inferred"
                return _finish({"matched": True, "mechanism": rendered, "suggestions": []}, status="ok", source="local_inferred")

    # 2. Local Lu Tao 9th Edition textbook catalog match (unless force_llm requested)
    best, suggestions = search_catalog_mechanism(q)
    if best is not None and not force_llm:
        spec = get_mechanism_spec_for_entry(best)
        rendered = render_verified_mechanism_response(spec, entry=best, cache_key=best.id)
        rendered["source"] = "textbook_catalog"
        # Extract overall reactant and product from spec steps so prediction card can also display if needed
        first_rct = spec.steps[0].reactants_smiles.split(".")[0] if spec.steps else ""
        last_prd = spec.steps[-1].products_smiles.split(".")[0] if spec.steps else ""
        pred_card = None
        if first_rct and last_prd:
            pred_card = {
                "reactant": _format_molecule_summary(_canon_unmapped(first_rct)),
                "conditions": best.reagents,
                "major_product": _format_molecule_summary(_canon_unmapped(last_prd)),
                "byproducts": [],
                "selectivity_type": best.family,
                "selectivity_rationale_zh": best.summary_zh,
                "pathways": [],
            }
        return _finish(
            {
                "matched": True,
                "prediction": pred_card,
                "mechanism": rendered,
                "suggestions": [
                    {"id": r.id, "code": r.code, "name_zh": r.name_zh, "name_en": r.name_en, "reagents": r.reagents}
                    for r in suggestions
                    if r.id != best.id
                ][:4],
            },
            status="ok",
            source="textbook_catalog",
        )

    # 3. Neuro-symbolic LLM closed-loop derivation grounded with 3D Quantum EHT priors
    if PROVIDER_REGISTRY.is_llm_ready():
        if not q_profiles_for_llm and parsed_pair is not None:
            res_r = resolve_compound(parsed_pair[0])
            if res_r is not None:
                try:
                    q_profiles_for_llm = [compute_molecule_quantum_profile(res_r[0])]
                except Exception:
                    pass
        q_xml = format_quantum_priors_xml_for_llm(q_profiles_for_llm)
        extra_ctx = ""
        if parsed_pair is not None and resolve_compound(parsed_pair[0]) is not None:
            r_smi_c, r_zh_c, _ = resolve_compound(parsed_pair[0])  # type: ignore[misc]
            extra_ctx = (
                f"用户指定具体反应物：{r_zh_c} (SMILES: `{r_smi_c}`)，反应条件：`{parsed_pair[1] or '常规条件'}`。"
                f"请严格基于该具体底物 `{r_smi_c}` 预测其发生的反应机理与最终产物，切勿替换成其他无关模板分子！"
            )
        try:
            mech = generate_mechanism_with_llm(
                q,
                progress_cb=progress_cb,
                max_rounds=4,
                extra_context=extra_ctx,
                quantum_priors_xml=q_xml,
            )
        except Exception as exc:
            DEV_TRACE_STORE.record(
                kind="api_mechanism",
                title=f"机理预测失败 · {q[:28]}",
                status="error",
                latency_ms=int((time.perf_counter() - t0) * 1000),
                endpoint="/api/mechanism/query/stream",
                model=PROVIDER_REGISTRY.get_config().model,
                input_payload=req_in,
                diagnostics=[str(exc)],
            )
            raise
        src = str(mech.get("source") or "llm_verified")
        return _finish(
            {
                "matched": True,
                "mechanism": mech,
                "suggestions": [
                    {"id": r.id, "code": r.code, "name_zh": r.name_zh, "name_en": r.name_en, "reagents": r.reagents}
                    for r in suggestions
                ][:4],
            },
            status="degraded" if mech.get("degraded") else "ok",
            source=src,
        )

    if force_llm:
        return _finish(
            {
                "matched": False,
                "message_zh": "尚未启用大语言模型混合模式。请点击右上角“扩展设置”，选择 Magpie 网关或 OpenAI 兼容模型并配置本地 .env 后重试。",
                "suggestions": [],
            },
            status="unmatched",
            source="none",
        )

    return _finish(
        {
            "matched": False,
            "message_zh": f"本地陆涛第 9 版机理库暂未直接收录“{q}”。您可以从下方相近反应中选择，或在右上角“扩展设置”中启用大语言模型进行智能推导。",
            "suggestions": [
                {"id": r.id, "code": r.code, "name_zh": r.name_zh, "name_en": r.name_en, "reagents": r.reagents}
                for r in suggestions
            ],
        },
        status="unmatched",
        source="local_catalog",
    )


def _attach_route_mechanisms(
    result: dict[str, Any],
    *,
    force_llm: bool = False,
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> dict[str, Any]:
    """Pre-generate and attach verified curved-arrow mechanisms for every step in one unified batch."""
    steps = result.get("steps")
    if not result.get("found") or not isinstance(steps, list) or not steps:
        return result

    llm_ready = PROVIDER_REGISTRY.is_llm_ready()
    llm_jobs: list[dict[str, Any]] = []

    for st in steps:
        mech_id = st.get("mechanism_id")
        if mech_id and not force_llm and mech_id in CATALOG_BY_ID:
            entry = CATALOG_BY_ID[mech_id]
            spec = get_mechanism_spec_for_entry(entry)
            rendered = dict(render_verified_mechanism_response(spec, entry=entry, cache_key=entry.id))
            rendered["source"] = "textbook_catalog"
            st["mechanism"] = rendered
            st["mechanism_error_zh"] = None
            st["can_expand_mechanism"] = True
        elif llm_ready:
            llm_jobs.append(st)
            st["can_expand_mechanism"] = True
        else:
            st["mechanism"] = None
            st["mechanism_error_zh"] = "当前为纯本地模式，启用大模型后可自动生成该自定义步骤的电子推动机理。"
            st["can_expand_mechanism"] = False

    if llm_jobs:
        batch_out = generate_route_mechanisms_batch_with_llm(
            llm_jobs,
            route_summary=str(result.get("summary_zh") or ""),
            force_refresh=force_llm,
            progress_cb=progress_cb,
        )
        for st_ref in llm_jobs:
            s_idx = int(st_ref.get("step_index") or 0)
            mech_out, err_msg = batch_out.get(s_idx, (None, "未返回该步机理"))
            st_ref["mechanism"] = mech_out
            st_ref["mechanism_error_zh"] = err_msg

    result["mechanisms_ready"] = True
    return result


def _execute_synthesis_plan(
    payload: SynthesisPlanRequest,
    *,
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    req_in = payload.model_dump()

    def _finish(result: dict[str, Any], *, source: str) -> dict[str, Any]:
        DEV_TRACE_STORE.record(
            kind="api_synthesis",
            title=f"合成规划 · {payload.starting_material} → {payload.target_product}",
            status="ok" if result.get("found") else "unmatched",
            latency_ms=int((time.perf_counter() - t0) * 1000),
            endpoint="/api/synthesis/plan/stream",
            model=PROVIDER_REGISTRY.get_config().model if source.startswith("llm") else "local",
            input_payload=req_in,
            parsed_output=_summarize_for_trace(result),
            meta={"source": source, "found": result.get("found"), "mechanisms_ready": result.get("mechanisms_ready")},
        )
        return result

    # 1. Try local deterministic Lu Tao textbook + RDKit SMARTS BFS first (unless force_llm)
    if not payload.force_llm:
        local_res = plan_synthesis_route(
            payload.starting_material,
            payload.target_product,
            max_steps=payload.max_steps,
            constraints=payload.constraints,
            free_text_constraints=payload.free_text_constraints,
        )
        if local_res.get("found"):
            if payload.include_mechanisms:
                _attach_route_mechanisms(local_res, force_llm=False, progress_cb=progress_cb)
            else:
                for st in local_res.get("steps", []):
                    st["can_expand_mechanism"] = bool(st.get("mechanism_id") or PROVIDER_REGISTRY.is_llm_ready())
            return _finish(local_res, source=str(local_res.get("source") or "local"))

    # 2. Fallback or explicit force_llm -> Neuro-symbolic LLM synthesis planner (4-round RDKit + chemistry verification)
    if PROVIDER_REGISTRY.is_llm_ready():
        res = plan_synthesis_with_llm(
            payload.starting_material,
            payload.target_product,
            max_steps=payload.max_steps,
            constraints=payload.constraints,
            free_text_constraints=payload.free_text_constraints,
            progress_cb=progress_cb,
            max_rounds=4,
        )
        if res.get("found") and payload.include_mechanisms:
            _attach_route_mechanisms(res, force_llm=payload.force_llm, progress_cb=progress_cb)
        return _finish(res, source=str(res.get("source") or "llm_synthesis"))

    if payload.force_llm:
        return _finish(
            {
                "found": False,
                "error_zh": "尚未启用大语言模型模式，请先在右上角“扩展设置”中配置 Magpie 或 OpenAI 兼容模型（保存在本地 .env）。",
            },
            source="none",
        )

    # Return local not-found response with textbook examples
    res = plan_synthesis_route(
        payload.starting_material,
        payload.target_product,
        max_steps=payload.max_steps,
        constraints=payload.constraints,
        free_text_constraints=payload.free_text_constraints,
    )
    return _finish(res, source="local")


def create_app() -> FastAPI:
    app = FastAPI(
        title="有机化学反应机理与合成平台 · 陆涛第9版",
        version="1.1.0",
        docs_url="/api/docs",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "catalog_count": len(CATALOG_REACTIONS),
            "llm_ready": PROVIDER_REGISTRY.is_llm_ready(),
            "provider": PROVIDER_REGISTRY.get_config().model_dump(),
        }

    @app.get("/api/catalog")
    def get_catalog() -> dict[str, Any]:
        reactions = [
            {
                "id": r.id,
                "code": r.code,
                "chapter_num": r.chapter_num,
                "chapter_title": r.chapter_title,
                "family": r.family,
                "name_zh": r.name_zh,
                "name_en": r.name_en,
                "reagents": r.reagents,
                "summary_zh": r.summary_zh,
                "key_points": r.key_points,
                "is_named": r.is_named,
                "step_count": (
                    len(r.step_titles_zh)
                    if r.step_titles_zh
                    else len(r.mapped_steps)
                ),
            }
            for r in CATALOG_REACTIONS
        ]
        families = sorted({r.family for r in CATALOG_REACTIONS})
        return {
            "chapters": CHAPTER_METADATA,
            "families": families,
            "reactions": reactions,
        }

    @app.get("/api/mechanisms/{mech_id}")
    def get_mechanism(mech_id: str) -> dict[str, Any]:
        entry = CATALOG_BY_ID.get(mech_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"未找到编号为 {mech_id} 的反应机理。")
        spec = get_mechanism_spec_for_entry(entry)
        res = render_verified_mechanism_response(spec, entry=entry, cache_key=entry.id)
        res["source"] = "textbook_catalog"
        return res

    @app.post("/api/mechanism/query")
    def query_mechanism(payload: MechanismQueryRequest) -> dict[str, Any]:
        try:
            return _execute_mechanism_query(
                payload.query,
                reactant=payload.reactant,
                conditions=payload.conditions,
                prediction_mode=payload.prediction_mode,
                force_llm=payload.force_llm,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            return {"matched": False, "message_zh": str(exc), "suggestions": []}

    @app.post("/api/mechanism/query/stream")
    def query_mechanism_stream(payload: MechanismQueryRequest) -> StreamingResponse:
        return _run_with_sse(
            lambda cb: _execute_mechanism_query(
                payload.query,
                reactant=payload.reactant,
                conditions=payload.conditions,
                prediction_mode=payload.prediction_mode,
                force_llm=payload.force_llm,
                progress_cb=cb,
            )
        )

    @app.post("/api/reaction/predict")
    def predict_reaction(payload: ReactionPredictRequest) -> dict[str, Any]:
        try:
            return _execute_mechanism_query(
                payload.query,
                reactant=payload.reactant,
                conditions=payload.conditions,
                prediction_mode=payload.prediction_mode,
                force_llm=payload.force_llm,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            return {"matched": False, "message_zh": str(exc), "suggestions": []}

    @app.post("/api/reaction/predict/stream")
    def predict_reaction_stream(payload: ReactionPredictRequest) -> StreamingResponse:
        return _run_with_sse(
            lambda cb: _execute_mechanism_query(
                payload.query,
                reactant=payload.reactant,
                conditions=payload.conditions,
                prediction_mode=payload.prediction_mode,
                force_llm=payload.force_llm,
                progress_cb=cb,
            )
        )

    @app.post("/api/synthesis/plan")
    def plan_synthesis(payload: SynthesisPlanRequest) -> dict[str, Any]:
        return _execute_synthesis_plan(payload)

    @app.post("/api/synthesis/plan/stream")
    def plan_synthesis_stream(payload: SynthesisPlanRequest) -> StreamingResponse:
        return _run_with_sse(lambda cb: _execute_synthesis_plan(payload, progress_cb=cb))

    @app.post("/api/synthesis/step-mechanism/stream")
    def expand_synthesis_step_stream(payload: StepMechanismExpandRequest) -> StreamingResponse:
        def worker(cb: Callable[[str, int, int], None]) -> dict[str, Any]:
            t0 = time.perf_counter()
            req_in = payload.model_dump()
            # Instant local hit if step references a verified textbook mechanism and force_llm is False
            if payload.mechanism_id and not payload.force_llm and payload.mechanism_id in CATALOG_BY_ID:
                entry = CATALOG_BY_ID[payload.mechanism_id]
                spec = get_mechanism_spec_for_entry(entry)
                res = render_verified_mechanism_response(spec, entry=entry, cache_key=entry.id)
                res["source"] = "textbook_catalog"
                out = {"matched": True, "mechanism": res}
                DEV_TRACE_STORE.record(
                    kind="api_step_expand",
                    title=f"步骤机理展开 · {payload.title_zh[:28]}",
                    status="ok",
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    endpoint="/api/synthesis/step-mechanism/stream",
                    model="local",
                    input_payload=req_in,
                    parsed_output=_summarize_for_trace(out),
                    meta={"source": "textbook_catalog"},
                )
                return out

            if not PROVIDER_REGISTRY.is_llm_ready():
                out = {
                    "matched": False,
                    "message_zh": "该自定义步骤需要启用大语言模型才能推导专属底物机理，请在右上角“扩展设置”中配置 .env。",
                }
                DEV_TRACE_STORE.record(
                    kind="api_step_expand",
                    title=f"步骤机理展开 · {payload.title_zh[:28]}",
                    status="unmatched",
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    endpoint="/api/synthesis/step-mechanism/stream",
                    model="none",
                    input_payload=req_in,
                    parsed_output=out,
                )
                return out

            try:
                mech = expand_step_mechanism_with_llm(
                    title_zh=payload.title_zh,
                    reactant_smiles=payload.reactant_smiles,
                    product_smiles=payload.product_smiles,
                    reagents=payload.reagents,
                    conditions=payload.conditions,
                    progress_cb=cb,
                    force_refresh=payload.force_llm,
                )
            except Exception as exc:
                DEV_TRACE_STORE.record(
                    kind="api_step_expand",
                    title=f"步骤机理展开失败 · {payload.title_zh[:24]}",
                    status="error",
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    endpoint="/api/synthesis/step-mechanism/stream",
                    model=PROVIDER_REGISTRY.get_config().model,
                    input_payload=req_in,
                    diagnostics=[str(exc)],
                )
                raise
            out = {"matched": True, "mechanism": mech}
            DEV_TRACE_STORE.record(
                kind="api_step_expand",
                title=f"步骤机理展开 · {payload.title_zh[:28]}",
                status="degraded" if mech.get("degraded") else "ok",
                latency_ms=int((time.perf_counter() - t0) * 1000),
                endpoint="/api/synthesis/step-mechanism/stream",
                model=PROVIDER_REGISTRY.get_config().model,
                input_payload=req_in,
                parsed_output=_summarize_for_trace(out),
                meta={"source": mech.get("source")},
            )
            return out

        return _run_with_sse(worker)

    @app.post("/api/molecule/preview")
    def preview_molecule(payload: MoleculePreviewRequest) -> dict[str, Any]:
        q = payload.query.strip()
        if not q:
            return {"found": False, "smiles": "", "name_zh": "", "formula": "", "svg": ""}
        resolved = resolve_compound(q)
        if resolved is None:
            return {"found": False, "smiles": "", "name_zh": "", "formula": "", "svg": ""}
        canon, name_zh, formula = resolved
        return {
            "found": True,
            "smiles": canon,
            "name_zh": name_zh,
            "formula": formula,
            "svg": render_molecule_svg(canon, width=240, height=144),
        }

    @app.get("/api/compounds/suggest")
    def compounds_suggest(q: str = Query(default="")) -> dict[str, Any]:
        return {"items": suggest_compounds(q, limit=8)}

    @app.get("/api/provider/config", response_model=ProviderConfig)
    def get_provider_config() -> ProviderConfig:
        return PROVIDER_REGISTRY.reload_from_env()

    @app.post("/api/provider/config", response_model=ProviderConfig)
    def set_provider_config(payload: ProviderConfigUpdate) -> ProviderConfig:
        return PROVIDER_REGISTRY.update_config(payload)

    @app.post("/api/provider/test", response_model=ConnectivityTestResult)
    def test_provider(payload: ProviderTestRequest) -> ConnectivityTestResult:
        return PROVIDER_REGISTRY.test_connectivity(
            base_url=payload.base_url,
            model=payload.model,
            api_key=payload.api_key,
        )

    @app.post("/api/provider/models")
    def list_provider_models(payload: ProviderTestRequest) -> dict[str, Any]:
        models = PROVIDER_REGISTRY.fetch_available_models(
            base_url=payload.base_url,
            api_key=payload.api_key,
        )
        return {"models": models}

    @app.get("/api/dev/traces")
    def get_dev_traces(limit: int = Query(default=40, ge=1, le=60)) -> dict[str, Any]:
        return {"traces": DEV_TRACE_STORE.list_traces(limit=limit)}

    @app.delete("/api/dev/traces")
    def clear_dev_traces() -> dict[str, Any]:
        DEV_TRACE_STORE.clear()
        return {"ok": True}

    # Serve built React SPA if frontend/dist exists
    dist_dir = _resolve_frontend_dist()
    if dist_dir is not None:
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> Any:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found")
            candidate = dist_dir / full_path
            if full_path and candidate.exists() and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(dist_dir / "index.html"))

    return app


app = create_app()

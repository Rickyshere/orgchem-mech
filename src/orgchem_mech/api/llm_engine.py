"""Neuro-symbolic LLM engine (Magpie / OpenAI-compatible) with standardized XML/JSON prompts and 3-round self-correction."""

from __future__ import annotations

from collections.abc import Callable
from html import escape as _xml_escape
import json
import logging
import random
import re
import time
from typing import Any

from rdkit import Chem

from ..chem.arrow_infer import infer_arrows_from_mapped_rxn
from ..chem.symbolic_repair import repair_and_validate_step, sanitize_rxn_smiles
from ..chem.synthesis_audit import (
    audit_sole_organic_source_constraint,
    audit_synthesis_step,
    check_target_stereochemistry,
)
from ..renderer.svg_composer import _strip_svg_wrapper
from ..schema import MechanismSpec, StepSpec
from ..validator.gates import validate_mechanism, validate_step
from .dev_trace import DEV_TRACE_STORE
from .knowledge_base import (
    get_mechanism_spec_for_entry,
    render_molecule_svg,
    render_verified_mechanism_response,
    resolve_compound,
    search_catalog_mechanism,
)
from .providers import (
    PROVIDER_REGISTRY,
    make_llm_http_client,
    normalize_openai_v1_base,
)

logger = logging.getLogger("orgchem_mech.llm")

ProgressCallback = Callable[[str, int, int], None]

_STEP_MECH_CACHE: dict[str, dict[str, Any]] = {}


def _try_json_loads(block: str) -> dict[str, Any] | None:
    cleaned_trailing = re.sub(r",\s*([}\]])", r"\1", block)
    # Rescue rare LLM typo where an opening quote after ': ' is omitted (e.g. `"notes_zh": 关键在于...",`)
    fixed_missing_quote = re.sub(
        r'(":\s*)(?![\[\{"\-\d]|true\b|false\b|null\b)([^"\r\n]+")(\s*[,}\]])',
        r'\1"\2\3',
        cleaned_trailing,
    )
    for candidate in (block, cleaned_trailing, fixed_missing_quote):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def _strip_thinking_and_extract_json(raw_text: str) -> dict[str, Any]:
    """Extract standardized JSON inside <json_output>...</json_output>, fenced blocks, or balanced braces."""
    # 1. Highest priority: our standardized <json_output>...</json_output> contract
    tag_matches = re.findall(r"<json_output>\s*(.*?)\s*</json_output>", raw_text, flags=re.DOTALL)
    if tag_matches:
        for block in reversed(tag_matches):
            obj = _try_json_loads(block)
            if obj is not None:
                return obj

    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()

    def _scan_objects(src: str) -> list[dict[str, Any]]:
        decoder = json.JSONDecoder()
        found: list[dict[str, Any]] = []
        pos = 0
        n = len(src)
        while pos < n:
            brace = src.find("{", pos)
            if brace == -1:
                break
            try:
                obj, end = decoder.raw_decode(src, brace)
                if isinstance(obj, dict):
                    found.append(obj)
                pos = end
            except json.JSONDecodeError:
                pos = brace + 1
        return found

    # 2. Fenced ```json ... ``` blocks
    fenced_objs: list[dict[str, Any]] = []
    for m in re.finditer(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL):
        fenced_objs.extend(_scan_objects(m.group(1)))

    candidates = fenced_objs or _scan_objects(cleaned)
    if not candidates and cleaned != raw_text:
        candidates = _scan_objects(raw_text)

    if not candidates:
        raise ValueError("模型响应中未找到完整的 <json_output> 或 JSON 对象（可能因思考链过长被截断）。")

    for obj in reversed(candidates):
        if isinstance(obj.get("steps"), list) and len(obj["steps"]) > 0:
            return obj
    return candidates[-1]


def _sanitize_llm_mapped_rxn(rxn: str) -> str:
    """Normalize common LLM SMILES formatting quirks (e.g. ' + ' instead of '.', spaces around '>>')."""
    return sanitize_rxn_smiles(rxn)


def _call_llm_json(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.15,
    max_tokens: int | None = None,
    trace_kind: str = "llm_call",
    trace_title: str = "LLM 请求",
    model_override: str | None = None,
) -> dict[str, Any]:
    """Send a standardized request through Magpie / OpenAI-compatible endpoint, record full I/O trace, and parse JSON."""
    cfg = PROVIDER_REGISTRY.get_config()
    if not PROVIDER_REGISTRY.is_llm_ready():
        raise RuntimeError("尚未启用或配置好大语言模型接口，请在“扩展设置”中配置 .env 后重试。")

    url = normalize_openai_v1_base(cfg.base_url)
    key = PROVIDER_REGISTRY.get_secret_api_key()
    active_model = (model_override or cfg.model).strip()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    req_body: dict[str, Any] = {
        "model": active_model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
        "reasoning_effort": "low",
        "enable_thinking": False,
    }
    if max_tokens is not None:
        req_body["max_tokens"] = max_tokens

    t0 = time.perf_counter()
    endpoint_used = f"{url}/chat/completions"

    import httpx

    resp: Any = None
    max_transport_attempts = 4
    with make_llm_http_client(url, timeout=50.0) as client:
        for attempt in range(max_transport_attempts):
            try:
                resp = client.post(endpoint_used, headers=headers, json=req_body)
            except httpx.TimeoutException:
                # Do NOT retry read timeouts on the identical prompt (wastes 4x50s);
                # raise immediately so caller can switch to compact retry prompt.
                raise
            except Exception as net_exc:
                if attempt + 1 < max_transport_attempts:
                    wait_s = min(15.0, 2.0 * (2**attempt)) + random.uniform(0.3, 1.0)
                    logger.warning("LLM network error (%s); backing off %.1fs (attempt %d/%d)", net_exc, wait_s, attempt + 1, max_transport_attempts)
                    time.sleep(wait_s)
                    continue
                raise

            # Fallback if a third-party gateway rejects vendor-specific thinking params
            if resp.status_code == 400 and ("reasoning_effort" in resp.text or "enable_thinking" in resp.text):
                req_body = {
                    "model": active_model,
                    "messages": messages,
                    "temperature": temperature,
                    "stream": False,
                }
                if max_tokens is not None:
                    req_body["max_tokens"] = max_tokens
                resp = client.post(endpoint_used, headers=headers, json=req_body)

            # Polite exponential backoff for HTTP 429 (Magpie / ZCode rate limit) & 502/503/504 transient errors
            if resp.status_code in (429, 502, 503, 504) and attempt + 1 < max_transport_attempts:
                retry_after = resp.headers.get("retry-after")
                try:
                    base_wait = float(retry_after) if retry_after else (8.0 * (2**attempt))
                except ValueError:
                    base_wait = 8.0 * (2**attempt)
                wait_s = min(45.0, max(5.0, base_wait)) + random.uniform(1.0, 3.5)
                logger.warning(
                    "LLM HTTP %d on %s; backing off %.1fs before retry %d/%d",
                    resp.status_code,
                    active_model,
                    wait_s,
                    attempt + 1,
                    max_transport_attempts - 1,
                )
                time.sleep(wait_s)
                continue
            break

        if resp.status_code == 404:
            endpoint_used = f"{url}/responses"
            resp = client.post(
                endpoint_used,
                headers=headers,
                json={
                    "model": active_model,
                    "input": messages,
                    "temperature": temperature,
                },
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            if resp.status_code != 200:
                DEV_TRACE_STORE.record(
                    kind=trace_kind,
                    title=trace_title,
                    status="error",
                    latency_ms=latency_ms,
                    endpoint=endpoint_used,
                    model=active_model,
                    input_payload={"messages": messages, "params": {"temperature": temperature}},
                    raw_output={"http_status": resp.status_code, "body": resp.text[:4000]},
                    diagnostics=[f"HTTP {resp.status_code}"],
                )
                raise RuntimeError(f"模型网关返回 HTTP {resp.status_code}: {resp.text[:240]}")
            if not resp.text.strip():
                raise RuntimeError("模型网关返回空响应体。")
            body = resp.json()
            text = body.get("output_text") or ""
            if not text and isinstance(body.get("output"), list):
                chunks: list[str] = []
                for blk in body["output"]:
                    for c in blk.get("content", []) if isinstance(blk, dict) else []:
                        if isinstance(c, dict) and c.get("text"):
                            chunks.append(str(c["text"]))
                text = "\n".join(chunks)
            try:
                parsed = _strip_thinking_and_extract_json(text)
                DEV_TRACE_STORE.record(
                    kind=trace_kind,
                    title=trace_title,
                    status="ok",
                    latency_ms=latency_ms,
                    endpoint=endpoint_used,
                    model=active_model,
                    input_payload={"messages": messages},
                    raw_output={"http_status": 200, "content": text},
                    parsed_output=parsed,
                )
                return parsed
            except Exception as exc:
                DEV_TRACE_STORE.record(
                    kind=trace_kind,
                    title=trace_title,
                    status="parse_error",
                    latency_ms=latency_ms,
                    endpoint=endpoint_used,
                    model=active_model,
                    input_payload={"messages": messages},
                    raw_output={"http_status": 200, "content": text},
                    diagnostics=[str(exc)],
                )
                raise

    latency_ms = int((time.perf_counter() - t0) * 1000)
    if resp.status_code != 200:
        logger.warning("LLM HTTP %d: %s", resp.status_code, resp.text[:240])
        DEV_TRACE_STORE.record(
            kind=trace_kind,
            title=trace_title,
            status="error",
            latency_ms=latency_ms,
            endpoint=endpoint_used,
            model=active_model,
            input_payload={"messages": messages, "params": {k: v for k, v in req_body.items() if k != "messages"}},
            raw_output={"http_status": resp.status_code, "body": resp.text[:4000]},
            diagnostics=[f"HTTP {resp.status_code}"],
        )
        raise RuntimeError(f"模型网关返回 HTTP {resp.status_code}: {resp.text[:240]}")

    if not resp.text.strip():
        raise RuntimeError("模型网关返回空响应体。")
    body = resp.json()
    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError("模型返回为空，未包含 choices 字段。")
    ch = choices[0]
    finish_reason = ch.get("finish_reason")
    msg = ch.get("message") or {}
    content = msg.get("content") or ""
    reasoning = str(msg.get("reasoning_content") or "")
    if isinstance(content, list):
        content = "\n".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") in ("text", "output_text")
        )
    content_str = str(content).strip()
    logger.info(
        "LLM model=%s finish_reason=%s content_len=%d reasoning_len=%d latency=%dms",
        active_model,
        finish_reason,
        len(content_str),
        len(reasoning),
        latency_ms,
    )

    raw_snapshot = {
        "http_status": resp.status_code,
        "finish_reason": finish_reason,
        "content_len": len(content_str),
        "reasoning_len": len(reasoning),
        "content": content_str,
        "reasoning_content": reasoning[:6000] + ("...[truncated]" if len(reasoning) > 6000 else ""),
    }

    try:
        if content_str:
            parsed = _strip_thinking_and_extract_json(content_str)
        elif reasoning:
            parsed = _strip_thinking_and_extract_json(reasoning)
        else:
            raise ValueError(f"模型返回正文为空（finish_reason={finish_reason}）。")
        DEV_TRACE_STORE.record(
            kind=trace_kind,
            title=trace_title,
            status="ok",
            latency_ms=latency_ms,
            endpoint=endpoint_used,
            model=active_model,
            input_payload={"messages": messages, "params": {k: v for k, v in req_body.items() if k != "messages"}},
            raw_output=raw_snapshot,
            parsed_output=parsed,
            meta={"finish_reason": finish_reason},
        )
        return parsed
    except Exception as exc:
        DEV_TRACE_STORE.record(
            kind=trace_kind,
            title=trace_title,
            status="parse_error",
            latency_ms=latency_ms,
            endpoint=endpoint_used,
            model=active_model,
            input_payload={"messages": messages, "params": {k: v for k, v in req_body.items() if k != "messages"}},
            raw_output=raw_snapshot,
            diagnostics=[str(exc)],
            meta={"finish_reason": finish_reason},
        )
        raise


def _compose_degraded_step_svg(rct_smi: str, prd_smi: str, conditions: str = "") -> str:
    """Render a clean RDKit reactant -> product SVG WITHOUT arrows for degraded fallback."""
    r_svg = render_molecule_svg(rct_smi, width=290, height=175)
    p_svg = render_molecule_svg(prd_smi, width=290, height=175)
    r_inner = _strip_svg_wrapper(r_svg) if r_svg else ""
    p_inner = _strip_svg_wrapper(p_svg) if p_svg else ""

    total_w = 720
    total_h = 205
    ax1, ax2, ay = 315.0, 405.0, 102.0
    cond_svg = ""
    if conditions.strip():
        cond_svg = (
            f'<text x="{(ax1 + ax2) / 2:.1f}" y="{ay - 12:.1f}" text-anchor="middle" '
            f'font-family="Noto Sans SC, Inter, Arial, sans-serif" font-size="11.5" '
            f'fill="#475569">{_xml_escape(conditions.strip())}</text>'
        )

    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w} {total_h}" width="{total_w}" height="{total_h}">',
            f'<g transform="translate(15, 15)">{r_inner}</g>',
            f'<line x1="{ax1:.1f}" y1="{ay:.1f}" x2="{ax2 - 9:.1f}" y2="{ay:.1f}" stroke="#1E293B" stroke-width="2" stroke-linecap="round"/>',
            f'<polygon points="{ax2:.1f},{ay:.1f} {ax2 - 10:.1f},{ay - 4.8:.1f} {ax2 - 10:.1f},{ay + 4.8:.1f}" fill="#1E293B"/>',
            cond_svg,
            f'<g transform="translate(415, 15)">{p_inner}</g>',
            "</svg>",
        ]
    )


def _compose_degraded_overview_svg(steps_data: list[dict[str, Any]]) -> str:
    """Stack degraded step SVGs vertically so overview/export stays clean and valid."""
    row_h = 230
    total_h = max(240, len(steps_data) * row_h + 24)
    total_w = 760
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w} {total_h}" width="{total_w}" height="{total_h}">',
        f'<rect x="0" y="0" width="{total_w}" height="{total_h}" fill="#FFFFFF"/>',
    ]
    for idx, st in enumerate(steps_data):
        y = 14 + idx * row_h
        inner = _strip_svg_wrapper(st["svg"])
        title = _xml_escape(f"Step {idx + 1}: {st['title']}")
        parts.append(
            f'<text x="20" y="{y + 16}" font-family="Noto Sans SC, sans-serif" font-size="13" font-weight="600" fill="#181A1F">{title}</text>'
        )
        parts.append(f'<g transform="translate(20, {y + 22})">{inner}</g>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 1. Standardized Prompt & Neuro-Symbolic Mechanism Generator
# ---------------------------------------------------------------------------

_MECHANISM_SYSTEM_PROMPT = """<role>
你是人民卫生出版社《有机化学》第 9 版（陆涛主编）有机反应机理确定性引擎的结构化推理助手。
你的输出会被后端 RDKit 符号自动映射/配平与 6-Gate 电子守恒引擎解析，必须严格遵循下方规范化输出协议。
</role>

<chemistry_rules>
1. 【精炼单步基元性与弯箭头上限（核心规则）】
   - `steps` 数组保留 **1–3 个**最核心的决速/成键基元步（内部思考严格控制在 200 字以内，迅速输出 JSON）。
   - **每个基元步只能包含 1–3 根弯箭头**（仅协同周环或芳环共轭最多允许 4 根；**严禁 ≥ 5 根弯箭头**，严禁在同一基元步中出现两套互不相连的电子推动！）。
   - **宁可只展示前 2–3 个核心成键/关环/重芳构化基元步（后续快速脱水或氧化剂脱氢在 `explanation_zh` 中用文字说明），也绝对禁止把“脱质子 + 脱水 + 氧化脱氢”等多个步骤强行打包塞进同一个 `mapped_rxn` 里画 5–8 根箭头！**
2. 【规范 SMILES 与严格守恒】每步 `mapped_rxn` 满足：
   - 格式为 `REACTANTS>>PRODUCTS`，多组分用英文句点 `.` 分隔（严禁 `+` 或空格）；
   - 每个 `[...]` 方括号内只能写**单个原子**（如乙氧基负离子写 `CC[O-]`，严禁写 `[CH3CH2O-]`；羰基写 `C(=O)`，严禁写 `[C(=O)]`；整个分子绝不套方括号）；
   - 严禁在 `mapped_rxn` 中出现过渡金属或碱金属（如 Pd、Pt、Ni、Cu、Cr、Mn、Fe、Sn、Zn、Hg、Ag、Mg、Na、K），金属催化剂与溶剂请写在 `conditions` 中，`mapped_rxn` 仅写纯有机/主族基元转化；
   - 反应物与产物两端重原子种类与数量、总氢数、总电荷严格相等（例如芳环亲电取代生成的 σ-络合物必须标出环碳 `+` 电荷以保持总电荷守恒）；若分子过于庞大（>18 个重原子，如油脂/多糖），保留核心反应官能团骨架即可；不要反复冗长验算映射编号，迅速给出合法 JSON。
3. 【价态合法与单步清晰】严禁五价碳、违反八隅体的二周期元素或 `[e-]` 电子符号；叔碳正离子不带氢（写 `[C+]` 而非 `[CH+]`）；质子化羰基氧三价必须标正电荷（写 `=[OH+]` 而非 `=[OH]`）；水合氢离子写作 `[OH3+]`；芳环亲电/亲核取代生成的 σ-络合物已破坏芳香性，严禁写小写 `c`，必须用大写 `C` 与明确双键 `=` 且正/负电荷标在被进攻碳的邻位或对位（如 `C1=CC([H])([N+](=O)[O-])[CH+]C=C1`）；四面体中间体质子转移优先通过外部 `O`（H₂O）/`[OH-]`/`[H+]` 分步完成，避免拥挤的分子内四元环质子转移。
4. 【规范中文表达】所有中文标题与解说使用精炼教科书书面语，严禁口语化寒暄。
</chemistry_rules>

<output_protocol>
你必须且只能将最终合法 JSON 包裹在 `<json_output>` 与 `</json_output>` 标签内输出，标签外不要输出多余说明：
<json_output>
{
  "name_zh": "规范中文反应名称",
  "name_en": "Standard English Name",
  "chapter": "对应教材章节（如 第八章 卤代烃）",
  "family": "机理类型（如 亲核取代（饱和碳））",
  "reagents": "主要试剂与条件",
  "summary_zh": "1-2 句精炼概括核心机理特点",
  "key_points": ["教材考点1", "教材考点2"],
  "steps": [
    {
      "title_zh": "本步规范中文标题",
      "conditions": "简短条件（可留空）",
      "mapped_rxn": "[反应物SMILES]>>[产物SMILES]",
      "explanation_zh": "1-2 句规范书面中文机理解说（明确电子流向）"
    }
  ]
}
</json_output>
</output_protocol>

<few_shot_example>
<json_output>
{
  "name_zh": "溴乙烷的 SN2 碱性水解",
  "name_en": "SN2 Hydrolysis of Bromoethane",
  "chapter": "第八章 卤代烃",
  "family": "亲核取代（饱和碳）",
  "reagents": "NaOH / H₂O",
  "summary_zh": "氢氧根离子从碳溴键背面一步协同进攻 α-碳，离去溴负离子并伴随构型翻转。",
  "key_points": ["一步协同双分子机理，无碳正离子重排", "手性中心发生 Walden 构型翻转"],
  "steps": [
    {
      "title_zh": "氢氧根背面亲核进攻并离去溴离子",
      "conditions": "NaOH / H₂O",
      "mapped_rxn": "[OH-:1].[CH3:2][CH2:3][Br:4]>>[CH3:2][CH2:3][OH:1].[Br-:4]",
      "explanation_zh": "氢氧根氧原子的孤对电子从 C—Br 键背面 180° 进攻 α-碳，同时推动 C—Br 成键电子完全转移至溴原子形成溴负离子。"
    }
  ]
}
</json_output>
</few_shot_example>"""


def _build_rag_reference_xml(query: str) -> tuple[Any | None, str]:
    """Retrieve the closest verified textbook mechanism from the 167-reaction catalog as a RAG blueprint."""
    best, _ = search_catalog_mechanism(query)
    if best is None:
        return None, ""
    q_low = query.lower()
    # Guard against false-positive RAG template match (e.g. '硝基苯（氧化剂）' matching '7-02 苯的硝化反应')
    if best.code == "7-02" and "硝化" not in q_low and "hno3" not in q_low and "hno₃" not in q_low:
        return None, ""
    if best.code == "7-01" and "溴" not in q_low and "br" not in q_low:
        return None, ""
    if best.code == "7-03" and "磺" not in q_low:
        return None, ""
    try:
        spec = get_mechanism_spec_for_entry(best)
    except Exception:
        return None, ""
    step_lines = []
    for st in spec.steps[:3]:
        step_lines.append(
            f"    <step title=\"{st.title}\">{st.reactants_smiles}>>{st.products_smiles}</step>"
        )
    xml = (
        f"  <reference_template code=\"{best.code}\" name=\"{best.name_zh}\">\n"
        + "\n".join(step_lines)
        + "\n  </reference_template>\n"
    )
    return best, xml


_COMPACT_RETRY_SYSTEM_PROMPT = """你是有机化学反应机理 JSON 生成器。
规则：1) 内部思考严格控制在 150 字以内，切勿冗长验算；2) 只输出 1–2 个最核心、原子与电荷严格守恒的纯有机基元步（不含金属、[e-]，每步严格仅 1–3 根弯箭头、单一连续电子流事件，严禁把多步打包成一步，多组分用 `.` 分隔，每个 `[]` 内仅单原子）；3) 仅在 `<json_output>...</json_output>` 内输出包含 name_zh, name_en, chapter, family, reagents, summary_zh, key_points, steps([{title_zh, conditions, mapped_rxn, explanation_zh}]) 的合法 JSON。"""


_RADICAL_CONTEXT_KEYWORDS = (
    "自由基",
    "均裂",
    "光照",
    "hν",
    "hv",
    "uv",
    "过氧化物",
    "roor",
    "nbs",
    "aibn",
    "radical",
    "homoly",
    "hunsdiecker",
    "kolbe",
    "birch",
    "bouveault",
    "clemmensen",
    "500 ℃",
    "500℃",
    "热解",
    "单电子",
    "次磷酸",
    "h3po2",
    "h₃po₂",
    "氯代",
    "溴代",
    "卤代",
)


def _allows_radical_step(query: str, title: str, cond: str, expl: str, family: str) -> bool:
    blob = f"{query} {title} {cond} {expl} {family}".lower()
    if any(k in blob for k in ("diels", "环加成", "硼氢化", "成酐", "脱水", "高碘酸", "羟醛", "酯化", "皂化", "重排")):
        if not any(k in blob for k in ("自由基", "均裂", "光照", "hν", "过氧化物", "roor")):
            return False
    return any(k in blob for k in _RADICAL_CONTEXT_KEYWORDS)


def _build_targeted_fix_hints(round_errors: list[str]) -> str:
    joined = " ".join(round_errors)
    hints: list[str] = []
    if "[too_many_arrows]" in joined or "[multi_event_step]" in joined:
        hints.append(
            "【单步箭头过多/多事件混杂拆分】单步弯箭头上限为 3–4 根且必须属于同一连续电子流事件！"
            "请把报错的拥挤步骤拆分为 2–3 个独立的顺序基元步（例如：① 脱质子恢复芳环芳香性 [2 箭头]；② 羟基质子化 [1 箭头]；③ 消除脱水 [2–3 箭头]；④ 氧化脱氢 [2–3 箭头]），允许总步数为 3–6 步，绝不要为了凑少步数把多步塞在一起！"
        )
    if "[accidental_radical]" in joined:
        hints.append(
            "【意外双自由基修正】请仔细检查产物 SMILES 中的成环数字（双环/桥环需成对闭合，例如 `C1...C2...C1...C2`）及各碳原子的显式氢个数，确保极性/周环反应两端均为闭壳层分子或离子，不含单电子自由基！"
        )
    if "ERR_ARROW_COLLISION_BLOCKED" in joined or "ERR_ARROW_SPAN_EXCEEDED" in joined:
        hints.append(
            "【2D 排版碰撞/跨度超限】请：(1) 单步不超过 3 根弯箭头，多步请拆分或仅保留核心 1-2 步；"
            "(2) 四面体中心不要做分子内四元环质子转移，改用外部 H2O / [OH-] / [H+] 分子间质子转移；"
            "(3) 若分子体积庞大（>16 重原子），可将远离反应中心的庞大旁观酯基/长链简化为甲基/乙基。"
        )
    if "Could not decompose Delta-B / Delta-LP" in joined:
        hints.append(
            "【无法分解单步箭头】通常因为把两步反应（如亲核进攻+脱质子、关环+芳构化、重排+脱羧）合并为了一步，"
            "或芳环/卡宾电子对变化不匹配。请严格拆成更简单的单步：每步仅断开 1-2 根键、形成 1-2 根键。"
        )
    if "Can't kekulize" in joined or "kekulize" in joined.lower() or "marked aromatic" in joined.lower():
        hints.append(
            "【芳环/σ-络合物凯库勒化】芳环亲电/亲核取代的 σ-络合物已失去芳香性，严禁写小写 `c`/`n`！非环原子更严禁写小写 `c`！"
            "请改用大写 `C` 与明确交替双键 `=`，并确保正/负电荷严格位于被进攻 sp³ 碳的邻位或对位（例如 `C1=CC([H])(E)[CH+]C=C1`）。"
        )
    if "Explicit valence" in joined or "价态/语法错误" in joined:
        hints.append(
            "【价态修正】请检查：(1) 不要把取代基直接连在已有 4 键的 C=O 羰基碳上；"
            "(2) 质子化羰基氧三价必须标 `+`（写 `=[OH+]`）；叔碳正离子仅 3 键不带氢（写 `[C+]` 而非 `[CH+]`）；(3) 严禁使用 `[e-]` 或把多原子式塞进 `[]`。"
        )
    if "不守恒" in joined or "Unmapped" in joined:
        hints.append(
            "【原子与电荷守恒】反应物与产物两端所有重原子个数、总氢数、总电荷必须完全相等！"
            "特别核对：过氧酸（RCO₃H，3 个 O）氧化酮（1 个 O）生成内酯（2 个 O）+ 羧酸（2 个 O），共 4 个 O；过氧化氢（HOOH，2 个 O）与硼烷氧化每步必须两端氧原子数严格相等。"
        )
    if not hints:
        hints.append("请修正上述校验错误，简化为 1-2 个原子与电荷严格守恒的简洁基元步，迅速输出 <json_output>...</json_output>。")
    return "\n".join(f"  <hint>{h}</hint>" for h in hints)


def generate_mechanism_with_llm(
    query: str,
    *,
    progress_cb: ProgressCallback | None = None,
    max_rounds: int = 6,
    extra_context: str = "",
    quantum_priors_xml: str = "",
    use_rag_prompt: bool = True,
    allow_rag_fallback: bool = True,
    model_override: str | None = None,
    escalate_model: str | None = None,
) -> dict[str, Any]:
    """Generate a verified multi-step mechanism via standardized prompt + symbolic repair + multi-round loop."""
    if progress_cb:
        progress_cb("正在解析底物与反应类型…", 1, 3)

    rag_entry, rag_xml = _build_rag_reference_xml(query) if (use_rag_prompt or allow_rag_fallback) else (None, "")
    if not use_rag_prompt:
        rag_xml = ""

    task_xml = (
        "<task type=\"mechanism_derivation\">\n"
        f"  <query>{query.strip()}</query>\n"
        f"  <extra_context>{extra_context.strip() or '无'}</extra_context>\n"
        f"{quantum_priors_xml}"
        f"{rag_xml}"
        "  <instruction>请快速推理并直接按 <output_protocol> 输出针对用户实际底物的原子守恒 <json_output>。</instruction>\n"
        "</task>"
    )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": _MECHANISM_SYSTEM_PROMPT},
        {"role": "user", "content": task_xml},
    ]

    last_json: dict[str, Any] | None = None
    last_errors: list[str] = []
    use_compact_temp = False

    for round_idx in range(1, max_rounds + 1):
        if progress_cb:
            if round_idx == 1:
                progress_cb("正在推演分步电子推动路径…", 2, 3)
            else:
                progress_cb(f"正在复核电子守恒与优化结构（第 {round_idx} 轮）…", 2, 3)

        round_model = escalate_model if (escalate_model and round_idx >= 3) else model_override
        try:
            data = _call_llm_json(
                messages,
                temperature=0.35 if use_compact_temp else 0.15,
                trace_kind="llm_mechanism",
                trace_title=f"机理推导 · 第 {round_idx} 轮 · {query[:28]}",
                model_override=round_model,
            )
            last_json = data
            use_compact_temp = False
        except Exception as exc:
            last_errors = [f"JSON 解析或接口调用异常：{exc}"]
            logger.warning("LLM mechanism round %d call/parse error: %s", round_idx, exc)
            # Switch to ultra-compact system prompt + slightly higher temp to break thinking loops
            use_compact_temp = True
            messages = [
                {"role": "system", "content": _COMPACT_RETRY_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"目标反应：{query.strip()}\n"
                        "上轮因思考过长被截断。请用极简思考（≤100字），直接给出该反应最关键的 **1 个**（或最多 2 个）"
                        "原子与电荷严格守恒的核心基元步（可用简洁代表骨架，禁止金属与 [e-]），立即输出 <json_output>...</json_output>。"
                    ),
                },
            ]
            continue

        raw_steps = data.get("steps") or []
        if not isinstance(raw_steps, list) or not raw_steps:
            last_errors = ["steps 数组为空。"]
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"<validation_feedback round=\"{round_idx}\">\n"
                        "  <error>steps 数组为空。</error>\n"
                        "  <action>请提供至少 1 个原子守恒的基元步并包裹在 <json_output> 中。</action>\n"
                        "</validation_feedback>"
                    ),
                }
            )
            continue

        if progress_cb:
            progress_cb("正在校验化学合理性与绘制机理图…", 3, 3)

        built_steps: list[StepSpec] = []
        round_errors: list[str] = []
        repair_notes: list[str] = []
        for idx, st in enumerate(raw_steps, start=1):
            raw_rxn = str(st.get("mapped_rxn") or "").strip()
            if not raw_rxn and st.get("reactants_smiles") and st.get("products_smiles"):
                raw_rxn = f"{st['reactants_smiles']}>>{st['products_smiles']}"
            title = str(st.get("title_zh") or f"第 {idx} 步").strip()
            cond = str(st.get("conditions") or "").strip()
            expl = str(st.get("explanation_zh") or "").strip()

            rep = repair_and_validate_step(
                raw_rxn,
                step_index=idx,
                title=title,
                conditions=cond,
                description=expl,
                run_visual_gate=True,
                enforce_elementary_simplicity=True,
                max_arrows=4,
            )
            if not rep.ok or rep.step_spec is None:
                codes = "; ".join(rep.diagnostics or ["未知校验错误"])
                round_errors.append(f"Step {idx} ({title}) 校验未通过：{codes}")
                continue
            if rep.step_spec.reaction_class == "radical" and not _allows_radical_step(
                query, title, cond, expl, str(data.get("family") or "")
            ):
                round_errors.append(
                    f"Step {idx} ({title}) 校验未通过：[accidental_radical] 本步为极性/周环反应，但 SMILES 中意外出现了自由基/未闭合双自由基（常见原因：桥环/双环漏写了成环数字或碳原子缺氢）！请补全成环数字并保证所有物种为闭壳层分子或离子。"
                )
                continue
            if rep.repair_method != "direct":
                repair_notes.append(f"Step {idx}: symbolic_repair({rep.repair_method})")
            built_steps.append(rep.step_spec)

        if not round_errors and len(built_steps) == len(raw_steps):
            spec = MechanismSpec(
                id=f"llm_mech_{abs(hash(query)) % 1000000}",
                name=str(data.get("name_zh") or query),
                chapter=str(data.get("chapter") or "智能机理推导"),
                summary=str(data.get("summary_zh") or ""),
                balance_mode="strict",
                steps=built_steps,
            )
            mech_trace = validate_mechanism(spec, run_visual_gate=True)
            if mech_trace.valid and not mech_trace.blocked_for_publication:
                rendered = render_verified_mechanism_response(spec)
                rendered.update(
                    {
                        "name_zh": str(data.get("name_zh") or query),
                        "name_en": str(data.get("name_en") or ""),
                        "chapter": str(data.get("chapter") or "智能机理推导"),
                        "family": str(data.get("family") or "智能推导"),
                        "reagents": str(data.get("reagents") or ""),
                        "summary_zh": str(data.get("summary_zh") or ""),
                        "key_points": [str(x) for x in (data.get("key_points") or [])][:6],
                        "source": "llm_verified",
                        "degraded": False,
                    }
                )
                DEV_TRACE_STORE.record(
                    kind="gate_verification",
                    title=f"6-Gate 全部通过 · {rendered['name_zh']}",
                    status="verified",
                    parsed_output={"steps": len(built_steps), "quality_v2": mech_trace.quality_v2, "repairs": repair_notes},
                    diagnostics=[],
                    meta={"round": round_idx, "repaired": bool(repair_notes)},
                )
                return rendered
            round_errors.extend(f"{d.code}: {d.message}" for d in mech_trace.diagnostics)

        last_errors = round_errors
        logger.warning("LLM mechanism round %d validation issues: %s", round_idx, round_errors)
        DEV_TRACE_STORE.record(
            kind="gate_verification",
            title=f"6-Gate 第 {round_idx} 轮纠错 · {query[:24]}",
            status="retry",
            parsed_output=data,
            diagnostics=round_errors,
        )
        passed_idx = [st.step_index for st in built_steps]
        preserve_hint = (
            f"  <passed_steps>第 {', '.join(str(i) for i in passed_idx)} 步已通过全部 6-Gate 校验，请保持这些步骤不变，仅修正报错步骤。</passed_steps>\n"
            if passed_idx
            else ""
        )
        err_xml = "\n".join(f"  <error>{err}</error>" for err in round_errors)
        fix_hints_xml = _build_targeted_fix_hints(round_errors)

        # If stuck after 2+ rounds with zero passing steps, OR entering the final retry round
        # (even if some steps passed, e.g. repeating a colliding step), reset to compact redesign
        # so the LLM does not stay trapped repeating the same failing step.
        if (round_idx >= 2 and not passed_idx) or (max_rounds >= 3 and round_idx >= max_rounds - 1):
            use_compact_temp = True
            has_visual_err = any(
                ("ERR_ARROW_COLLISION_BLOCKED" in e or "ERR_ARROW_SPAN_EXCEEDED" in e)
                for e in round_errors
            )
            extra_redesign = (
                "特别注意：上一方案触发了二维弯箭头碰撞或跨度超限！严禁照抄上一轮报错的 SMILES，"
                "请务必将多箭头协同步骤拆分为更简单的 1-2 箭头基元步（例如拆成单步亲核进攻、质子转移或关键决速步），并尽量采用更简洁的核心分子骨架。"
                if has_visual_err
                else "请换一种更简洁、绝对原子/电荷/价态守恒的核心决速基元步写法，严禁照抄上一轮报错的 SMILES。"
            )
            messages = [
                {"role": "system", "content": _COMPACT_RETRY_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"目标反应：{query.strip()}\n"
                        f"前序校验失败原因：\n{err_xml}\n"
                        f"{fix_hints_xml}\n"
                        f"{extra_redesign}\n"
                        "立即输出 1-2 个清晰基元步并包裹在 <json_output>...</json_output> 中。"
                    ),
                },
            ]
        else:
            messages.append(
                {"role": "assistant", "content": f"<json_output>\n{json.dumps(data, ensure_ascii=False)}\n</json_output>"}
            )
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"<validation_feedback round=\"{round_idx}\">\n"
                        f"{preserve_hint}"
                        f"{err_xml}\n"
                        f"{fix_hints_xml}\n"
                        "  <action>请按上述提示修正报错步骤并迅速重新输出完整的 <json_output>...</json_output>。</action>\n"
                        "</validation_feedback>"
                    ),
                }
            )

    # Tier 2 Recovery: Verified Textbook RAG Fallback (guarantees 6-Gate verified arrows instead of crashing or arrowless fallback)
    if allow_rag_fallback and rag_entry is not None:
        try:
            spec = get_mechanism_spec_for_entry(rag_entry)
            rendered = dict(render_verified_mechanism_response(spec, entry=rag_entry, cache_key=rag_entry.id))
            if last_json:
                if last_json.get("summary_zh"):
                    rendered["summary_zh"] = str(last_json["summary_zh"])
                if last_json.get("key_points"):
                    rendered["key_points"] = [str(x) for x in last_json["key_points"]][:6]
            rendered["source"] = "llm_rag_verified"
            rendered["degraded"] = False
            DEV_TRACE_STORE.record(
                kind="gate_verification",
                title=f"RAG 确定性回退通过 · {rag_entry.code} {rag_entry.name_zh}",
                status="verified",
                parsed_output={"rag_code": rag_entry.code, "rag_id": rag_entry.id, "steps": len(rendered["steps"])},
                diagnostics=last_errors[:3],
                meta={"fallback": "rag_verified"},
            )
            return rendered
        except Exception as exc:
            logger.warning("RAG verified fallback failed unexpectedly: %s", exc)

    # Tier 3: Graceful Degradation ("宁缺毋滥")
    if last_json and isinstance(last_json.get("steps"), list) and last_json["steps"]:
        degraded_steps: list[dict[str, Any]] = []
        for idx, st in enumerate(last_json["steps"], start=1):
            rxn = _sanitize_llm_mapped_rxn(str(st.get("mapped_rxn", "")))
            rct_smi, prd_smi = rxn.split(">>", 1) if ">>" in rxn else ("", "")
            r_ok = rct_smi if (rct_smi and Chem.MolFromSmiles(rct_smi) is not None) else ""
            p_ok = prd_smi if (prd_smi and Chem.MolFromSmiles(prd_smi) is not None) else ""
            svg = _compose_degraded_step_svg(r_ok, p_ok, str(st.get("conditions") or ""))
            degraded_steps.append(
                {
                    "step_index": idx,
                    "title": str(st.get("title_zh") or f"第 {idx} 步"),
                    "conditions": str(st.get("conditions") or ""),
                    "explanation_zh": str(st.get("explanation_zh") or ""),
                    "svg": svg,
                }
            )
        return {
            "id": f"llm_degraded_{abs(hash(query)) % 1000000}",
            "code": "",
            "name_zh": str(last_json.get("name_zh") or query),
            "name_en": str(last_json.get("name_en") or ""),
            "chapter": str(last_json.get("chapter") or "智能机理推导"),
            "family": str(last_json.get("family") or "智能推导"),
            "reagents": str(last_json.get("reagents") or ""),
            "summary_zh": str(last_json.get("summary_zh") or ""),
            "key_points": [str(x) for x in (last_json.get("key_points") or [])][:6],
            "steps": degraded_steps,
            "overview_svg": _compose_degraded_overview_svg(degraded_steps),
            "verified": False,
            "degraded": True,
            "degraded_notice_zh": "该复杂反应经多轮核验后暂未能完成弯箭头电子守恒图形渲染，为避免呈现不准确的箭头，以下仅展示经结构校验的分步反应过程与中文解说。",
            "source": "llm_degraded",
            "_last_errors": last_errors,
        }

    raise RuntimeError(
        "大语言模型暂未能生成合法的机理步骤：" + ("；".join(last_errors[:2]) or "未知错误")
    )


# ---------------------------------------------------------------------------
# 2. Standardized Prompt & Neuro-Symbolic Synthesis Route Planner
# ---------------------------------------------------------------------------

_SYNTHESIS_SYSTEM_PROMPT = """<role>
你是人民卫生出版社《有机化学》第 9 版（陆涛主编）有机合成路线设计专家。
你的输出会被后端 RDKit 分子图连续性、步粒度、立体化学与反应合理性校验引擎直接解析，必须严格遵守下方的规范化输出协议。
</role>

<synthesis_rules>
1. 【“步”的严格定义：单次单元转化 A → A₁ → A₂ → … → B（严禁一锅压缩）】
   - 合成路线由若干**独立单元转化步**依次衔接组成：`A → A₁` 算第 1 步，`A₁ → A₂` 算第 2 步，……，`Aₙ₋₁ → B` 算第 n 步，总步数不超过 `<max_steps>`。
   - **严禁把多步反应或“一锅串联反应”压缩为 `A → B` 单步并在条件栏堆砌所有试剂！**
     - 例如：`甘油 → 喹啉`（Skraup 合成）严禁合并为 1 步“一锅反应”，必须按关键中间体拆分为独立步骤：`甘油 → 丙烯醛`（第 1 步）→ `β-苯氨基丙醛`（第 2 步，与苯胺 Michael 1,4-加成）→ `1,2-二氢喹啉`（第 3 步，酸催化分子内关环脱水）→ `喹啉`（第 4 步，硝基苯氧化脱氢芳构化）。
     - 严禁把“① 硝化 ② 还原”、“① 氰解 ② 水解”、“① 重氮化 ② Sandmeyer 置换”、“① 制格氏试剂 ② 亲核加成”等连续转化塞入同一步。
   - 仅允许**单次反应的标准后处理**保留在同一步（如格氏加成后 `H₃O⁺` 酸化、硼氢化后 `H₂O₂/NaOH` 氧化、臭氧化后 `Zn/H₂O` 还原水解、`LiAlH₄/NaBH₄` 还原后 `H₃O⁺` 水解）。
2. 【严格首尾衔接（支持线性与汇聚多分支路线）】每一步的 `reactant_smiles` 与 `product_smiles` 必须是合法的标准 RDKit SMILES（不要带原子映射号，不要用 `+` 拼接，多组分用英文句点 `.` 分隔）：
   - Step 1 的 `reactant_smiles` 必须来自 `<starting_smiles>`（或其组分）；
   - 后续每一步的 `reactant_smiles` 可以衔接上一步产物，也可以从 `<starting_smiles>` 开启第二条并行支路并在后续偶联步骤用 `支路A.支路B` 汇聚合成（适用于“唯一有机原料”或双底物汇聚合成）；
   - 最后一步的 `product_smiles` 必须与 `<target_smiles>` 完全一致（若 `<target_smiles>` 含 `@/@@` 或 `/ \\` 立体标记，必须给出准确匹配的立体构型，严格区分内消旋 meso 与外消旋体、E 与 Z、顺与反！）。
3. 【教材化学严谨性与关键考点】
   - 严格遵守芳环定位规律（邻/对位 vs 间位）、苯胺硝化/单溴代前先乙酰化保护、强钝化芳环不发生 Friedel–Crafts 反应；
   - 格氏试剂写全卤原子（如 `Br[Mg]c1ccccc1`，严禁写缺价 `[Mg]c1ccccc1`）；炔钠分步单烷基化（严禁写 `[C-]#[C-]`）；
   - 烯烃硼氢化—氧化得醇，端炔硼氢化—氧化才得醛；反-2-丁烯加 Br₂ 得内消旋-2,3-二溴丁烷，顺-2-丁烯顺式双羟化得内消旋-2,3-丁二醇；
   - 环氧化物碱性开环进攻取代较少碳（SN2），酸性开环进攻取代较多/苄位碳；Baeyer–Villiger 迁移能力 芳基 > 甲基（苯乙酮氧化得乙酸苯酯）；
   - 严格遵守 `<user_constraints>` 中所有限制条件（如“唯一有机原料”严禁偷偷引入外部含碳有机试剂，“不用 Friedel-Crafts”、“不经硝化”、“不经重氮盐”等必须严格遵守）。
4. 【规范中文表达】所有说明使用精炼的有机化学书面中文，严禁寒暄。
</synthesis_rules>

<output_protocol>
你必须且只能将最终合法 JSON 包裹在 `<json_output>` 与 `</json_output>` 标签内输出：
<json_output>
{
  "summary_zh": "1-2 句规范中文总路线设计思路",
  "notes_zh": "1 句关键区域/立体选择性或避坑提示",
  "steps": [
    {
      "title_zh": "本步规范反应名称",
      "reactant_smiles": "起始或中间体标准SMILES",
      "reactant_name_zh": "规范中文名",
      "product_smiles": "本步产物标准SMILES",
      "product_name_zh": "规范中文名",
      "reagents": "试剂",
      "conditions": "条件",
      "rationale_zh": "1 句精炼中文说明选择该步的化学依据"
    }
  ]
}
</json_output>
</output_protocol>"""


def _canon_no_stereo(smiles: str) -> str | None:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def plan_synthesis_with_llm(
    starting_query: str,
    target_query: str,
    *,
    max_steps: int = 4,
    constraints: list[str] | None = None,
    free_text_constraints: str = "",
    progress_cb: ProgressCallback | None = None,
    max_rounds: int = 3,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Plan a multi-step synthesis route using standardized XML/JSON prompt + multi-round RDKit/chemistry verification."""
    if progress_cb:
        progress_cb("正在解析起始物与目标产物结构…", 1, 3)

    start_res = resolve_compound(starting_query)
    target_res = resolve_compound(target_query)
    if start_res is None:
        return {"found": False, "error_zh": f"未能识别起始反应物“{starting_query}”。"}
    if target_res is None:
        return {"found": False, "error_zh": f"未能识别目标产物“{target_query}”。"}

    start_smi, start_zh, start_formula = start_res
    target_smi, target_zh, target_formula = target_res
    start_c = _canon_no_stereo(start_smi)
    target_c = _canon_no_stereo(target_smi)
    valid_start_set: set[str] = set()
    if start_c:
        valid_start_set.add(start_c)
    for _part in start_smi.split("."):
        _pc = _canon_no_stereo(_part)
        if _pc:
            valid_start_set.add(_pc)

    constraint_labels = {
        "avoid_rearrangement": "避免碳正离子重排",
        "anti_markovnikov": "反马氏取向",
        "sn2_inversion": "构型翻转 (SN2)",
        "mild_conditions": "温和条件优先",
        "textbook_only": "仅用陆涛第9版教材试剂",
    }
    applied = [f"最多 {max_steps} 步"] + [
        constraint_labels[c] for c in (constraints or []) if c in constraint_labels
    ]
    if free_text_constraints.strip():
        applied.append(f"附加要求：{free_text_constraints.strip()}")

    stereo_note = ""
    if any(ch in target_smi for ch in ("@", "/", "\\")):
        stereo_note = (
            f"  <stereochemistry_requirement>目标产物 SMILES `{target_smi}` 含明确立体化学构型，最终产物 product_smiles 必须准确匹配其 E/Z 或内消旋/手性构型！</stereochemistry_requirement>\n"
        )

    task_xml = (
        "<task type=\"synthesis_planning\">\n"
        f"  <starting_name>{start_zh}</starting_name>\n"
        f"  <starting_smiles>{start_smi}</starting_smiles>\n"
        f"  <target_name>{target_zh}</target_name>\n"
        f"  <target_smiles>{target_smi}</target_smiles>\n"
        f"  <max_steps>{max_steps}</max_steps>\n"
        f"  <user_constraints>{'；'.join(applied)}</user_constraints>\n"
        f"{stereo_note}"
        "  <instruction>请直接按 <output_protocol> 输出严格衔接且化学合理的 <json_output>。</instruction>\n"
        "</task>"
    )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": _SYNTHESIS_SYSTEM_PROMPT},
        {"role": "user", "content": task_xml},
    ]

    last_errors: list[str] = []
    for round_idx in range(1, max_rounds + 1):
        if progress_cb:
            if round_idx == 1:
                progress_cb("正在规划满足限制条件的合成路线…", 2, 3)
            else:
                progress_cb(f"正在复核路线连续性与化学合理性（第 {round_idx} 轮）…", 2, 3)

        try:
            data = _call_llm_json(
                messages,
                trace_kind="llm_synthesis",
                trace_title=f"合成规划 · 第 {round_idx} 轮 · {start_zh}→{target_zh}",
                model_override=model_override,
            )
        except Exception as exc:
            last_errors = [str(exc)]
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"<validation_feedback round=\"{round_idx}\">\n"
                        f"  <error>{exc}</error>\n"
                        "  <action>请仅输出被 <json_output>...</json_output> 包裹的标准 JSON。</action>\n"
                        "</validation_feedback>"
                    ),
                }
            )
            continue

        if progress_cb:
            progress_cb("正在校验每步产物结构、立体构型与化学合理性…", 3, 3)

        raw_steps = data.get("steps") or []
        round_errors: list[str] = []
        if not isinstance(raw_steps, list) or not raw_steps:
            round_errors.append("steps 列表为空。")
        elif len(raw_steps) > max_steps:
            round_errors.append(f"总步数 {len(raw_steps)} 超过了最大步数限制 {max_steps}。")

        verified_steps: list[dict[str, Any]] = []
        prev_prd_c: str | None = None
        last_prd_smi: str = ""
        # Pool of available compounds (starts with starting materials; grows with every intermediate)
        available_pool: set[str] = set(valid_start_set)
        for idx, st in enumerate(raw_steps, start=1):
            r_smi = str(st.get("reactant_smiles") or "").strip()
            p_smi = str(st.get("product_smiles") or "").strip()
            r_mol = Chem.MolFromSmiles(r_smi)
            p_mol = Chem.MolFromSmiles(p_smi)
            r_c = Chem.MolToSmiles(r_mol, isomericSmiles=False, canonical=True) if r_mol is not None else None
            p_c = Chem.MolToSmiles(p_mol, isomericSmiles=False, canonical=True) if p_mol is not None else None
            if r_c is None or r_mol is None:
                round_errors.append(f"第 {idx} 步 reactant_smiles '{r_smi}' 不是合法 SMILES。")
                continue
            if p_c is None or p_mol is None:
                round_errors.append(f"第 {idx} 步 product_smiles '{p_smi}' 不是合法 SMILES。")
                continue
            if r_c == p_c:
                # Allow stereoisomer conversion if isomeric SMILES actually changed
                if Chem.MolToSmiles(r_mol, isomericSmiles=True, canonical=True) == Chem.MolToSmiles(p_mol, isomericSmiles=True, canonical=True):
                    round_errors.append(f"第 {idx} 步反应物与产物相同（无效步骤）。")
                    continue

            r_parts = {_canon_no_stereo(p) for p in r_smi.split(".") if p.strip()}
            r_parts.discard(None)
            if idx == 1 and valid_start_set:
                if r_c not in valid_start_set and not (r_parts & valid_start_set):
                    round_errors.append(f"第 1 步反应物 ({r_c}) 与起始反应物 ({start_c}) 不一致。")
            elif prev_prd_c is not None and r_c != prev_prd_c:
                # Allow either linear continuation OR convergent branch starting from valid_start_set / already-synthesized intermediates
                if prev_prd_c not in r_parts and not (r_parts & available_pool):
                    round_errors.append(
                        f"第 {idx} 步反应物 ({r_c}) 未能衔接上一步产物 ({prev_prd_c})，也非起始原料或前序已制得的中间体。"
                    )

            # Chemical plausibility, step granularity, SEAr regioselectivity, stereospecificity, and negative-constraint checks
            step_audit_errs = audit_synthesis_step(
                idx,
                title_zh=str(st.get("title_zh") or ""),
                reagents=str(st.get("reagents") or ""),
                conditions=str(st.get("conditions") or ""),
                rationale_zh=str(st.get("rationale_zh") or ""),
                r_smi=r_smi,
                p_smi=p_smi,
                r_mol=r_mol,
                p_mol=p_mol,
                free_text_constraints=free_text_constraints,
                total_steps=len(raw_steps),
                max_steps=max_steps,
            )
            round_errors.extend(step_audit_errs)

            prev_prd_c = p_c
            last_prd_smi = p_smi
            available_pool.add(p_c)
            for _pp in p_smi.split("."):
                _ppc = _canon_no_stereo(_pp)
                if _ppc:
                    available_pool.add(_ppc)

            verified_steps.append(
                {
                    "step_index": idx,
                    "title_zh": str(st.get("title_zh") or f"第 {idx} 步转化"),
                    "reactant_smiles": r_smi,
                    "reactant_name_zh": str(st.get("reactant_name_zh") or r_smi),
                    "reactant_svg": render_molecule_svg(r_smi, width=210, height=128),
                    "product_smiles": p_smi,
                    "product_name_zh": str(st.get("product_name_zh") or p_smi),
                    "product_svg": render_molecule_svg(p_smi, width=210, height=128),
                    "reagents": str(st.get("reagents") or ""),
                    "conditions": str(st.get("conditions") or ""),
                    "rationale_zh": str(st.get("rationale_zh") or ""),
                    "mechanism_id": None,
                    "can_expand_mechanism": True,
                    "tags": ["llm_planned"],
                }
            )

        if verified_steps and target_c:
            # Final step product (or its main component if byproduct included) must match target
            last_parts = {_canon_no_stereo(p) for p in last_prd_smi.split(".") if p.strip()}
            if prev_prd_c != target_c and target_c not in last_parts:
                round_errors.append(f"最后一步产物 ({prev_prd_c}) 与目标产物 ({target_c}) 不一致。")
            else:
                # Match stereochemistry against target_smi when target carries @ or / \
                stereo_target_candidate = last_prd_smi
                if prev_prd_c != target_c:
                    for _part in last_prd_smi.split("."):
                        if _canon_no_stereo(_part) == target_c:
                            stereo_target_candidate = _part
                            break
                stereo_err = check_target_stereochemistry(
                    stereo_target_candidate,
                    target_smi,
                    prompt_text=free_text_constraints,
                )
                if stereo_err:
                    round_errors.append(stereo_err)

        if verified_steps:
            round_errors.extend(
                audit_sole_organic_source_constraint(verified_steps, start_smi, free_text_constraints)
            )

        if not round_errors and verified_steps:
            DEV_TRACE_STORE.record(
                kind="synthesis_check",
                title=f"路线结构与化学校验通过 · {start_zh}→{target_zh}",
                status="verified",
                parsed_output={"step_count": len(verified_steps), "round": round_idx},
            )
            return {
                "found": True,
                "source": "llm_verified",
                "starting": {
                    "smiles": start_smi,
                    "name_zh": start_zh,
                    "formula": start_formula,
                    "svg": render_molecule_svg(start_smi),
                },
                "target": {
                    "smiles": target_smi,
                    "name_zh": target_zh,
                    "formula": target_formula,
                    "svg": render_molecule_svg(target_smi),
                },
                "summary_zh": str(data.get("summary_zh") or f"已规划 {len(verified_steps)} 步合成路线。"),
                "notes_zh": str(data.get("notes_zh") or ""),
                "applied_constraints": applied,
                "steps": verified_steps,
                "rounds_used": round_idx,
            }

        last_errors = round_errors
        DEV_TRACE_STORE.record(
            kind="synthesis_check",
            title=f"路线第 {round_idx} 轮纠错 · {start_zh}→{target_zh}",
            status="retry",
            parsed_output=data,
            diagnostics=round_errors,
        )
        messages.append(
            {"role": "assistant", "content": f"<json_output>\n{json.dumps(data, ensure_ascii=False)}\n</json_output>"}
        )
        err_xml = "\n".join(f"  <error>{e}</error>" for e in round_errors)
        messages.append(
            {
                "role": "user",
                "content": (
                    f"<validation_feedback round=\"{round_idx}\">\n"
                    f"{err_xml}\n"
                    "  <action>请严格修正上述化学合理性、立体构型或步间衔接问题，重新输出完整的 <json_output>...</json_output>。</action>\n"
                    "</validation_feedback>"
                ),
            }
        )

    return {
        "found": False,
        "starting": {
            "smiles": start_smi,
            "name_zh": start_zh,
            "formula": start_formula,
            "svg": render_molecule_svg(start_smi),
        },
        "target": {
            "smiles": target_smi,
            "name_zh": target_zh,
            "formula": target_formula,
            "svg": render_molecule_svg(target_smi),
        },
        "error_zh": (
            "大模型经多轮核验后暂未能产出完全合规的合成路线："
            + ("；".join(last_errors[:2]) if last_errors else "请尝试放宽步数或条件后重试。")
        ),
        "_last_errors": last_errors,
    }


def expand_step_mechanism_with_llm(
    *,
    title_zh: str,
    reactant_smiles: str,
    product_smiles: str,
    reagents: str,
    conditions: str = "",
    progress_cb: ProgressCallback | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Generate & cache the substrate-specific curved-arrow mechanism for one synthesis step."""
    cache_key = f"{reactant_smiles}>>{product_smiles}|{reagents}"
    if not force_refresh and cache_key in _STEP_MECH_CACHE:
        return _STEP_MECH_CACHE[cache_key]

    query = f"{title_zh}（底物 `{reactant_smiles}` 在 `{reagents} {conditions}` 条件下转化为 `{product_smiles}`）"
    extra = (
        f"起始主底物 SMILES: {reactant_smiles}；"
        f"目标主产物 SMILES: {product_smiles}；"
        f"条件: {reagents} {conditions}。"
        "请给出该步转化最核心的 1–3 个基元步电子推动机理（每步严格 1–3 根弯箭头、严格原子与电荷守恒；"
        "若含后续快速脱水或氧化脱氢，可在文字解说中说明，严禁将多步塞入同一基元步画超过 4 根箭头）。"
    )
    mech = generate_mechanism_with_llm(query, progress_cb=progress_cb, max_rounds=3, extra_context=extra)
    _STEP_MECH_CACHE[cache_key] = mech
    return mech


def generate_route_mechanisms_batch_with_llm(
    step_dicts: list[dict[str, Any]],
    *,
    route_summary: str = "",
    force_refresh: bool = False,
    progress_cb: ProgressCallback | None = None,
) -> dict[int, tuple[dict[str, Any] | None, str | None]]:
    """Derive verified 1–3 arrow elementary mechanisms for all synthesis steps concurrently (max_workers=2)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    _ = route_summary
    results: dict[int, tuple[dict[str, Any] | None, str | None]] = {}
    uncached: list[dict[str, Any]] = []

    for st in step_dicts:
        s_idx = int(st.get("step_index") or 0)
        cache_key = f"{st.get('reactant_smiles', '')}>>{st.get('product_smiles', '')}|{st.get('reagents', '')}"
        if not force_refresh and cache_key in _STEP_MECH_CACHE:
            results[s_idx] = (_STEP_MECH_CACHE[cache_key], None)
        else:
            uncached.append(st)

    if not uncached:
        return results

    total_n = len(uncached)
    total_stages = 3 + total_n
    if progress_cb:
        progress_cb(
            f"合成路线已核验，正在一次性生成全部 {total_n} 步的电子推动机理与解说…",
            3,
            total_stages,
        )

    def _run_one(st: dict[str, Any]) -> tuple[int, str, dict[str, Any] | None, str | None]:
        s_idx = int(st.get("step_index") or 0)
        title = str(st.get("title_zh") or "")
        try:
            mech = expand_step_mechanism_with_llm(
                title_zh=title,
                reactant_smiles=str(st.get("reactant_smiles") or ""),
                product_smiles=str(st.get("product_smiles") or ""),
                reagents=str(st.get("reagents") or ""),
                conditions=str(st.get("conditions") or ""),
                force_refresh=force_refresh,
            )
            return s_idx, title, mech, None
        except Exception as exc:
            return s_idx, title, None, str(exc)

    done_cnt = 0
    workers = min(2, total_n)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_run_one, st) for st in uncached]
        for fut in as_completed(futs):
            s_idx, title, mech_out, err_msg = fut.result()
            results[s_idx] = (mech_out, err_msg)
            done_cnt += 1
            if progress_cb:
                progress_cb(
                    f"正在一次性生成全路线机理与解说（已完成 {done_cnt}/{total_n} 步：第 {s_idx} 步 {title}）…",
                    3 + done_cnt,
                    total_stages,
                )

    return results

"""Integration tests for FastAPI web backend, Magpie/.env provider config, SSE, and 3-round LLM self-correction."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from orgchem_mech.api.app import create_app
from orgchem_mech.api.llm_engine import generate_mechanism_with_llm
from orgchem_mech.api.providers import (
    ProviderConfigUpdate,
    ProviderRegistry,
    is_local_endpoint,
    normalize_openai_v1_base,
)

client = TestClient(create_app())


def test_api_health_and_catalog() -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["catalog_count"] >= 90

    cat = client.get("/api/catalog").json()
    assert len(cat["chapters"]) >= 15
    assert len(cat["reactions"]) >= 90


def test_api_mechanism_query_and_sse_stream() -> None:
    for q in ("skraup合成", "Hantzsch 吡啶合成", "Beckmann 重排机理", "Kolbe-Schmitt", "羟醛缩合", "Diels-Alder"):
        res = client.post("/api/mechanism/query", json={"query": q})
        assert res.status_code == 200
        data = res.json()
        assert data["matched"] is True, f"Failed query: {q}"
        mech = data["mechanism"]
        assert mech["verified"] is True
        assert len(mech["steps"]) >= 1
        assert "<svg" in mech["steps"][0]["svg"]
        assert "<svg" in mech["overview_svg"]

    # SSE stream endpoint
    sse = client.post("/api/mechanism/query/stream", json={"query": "skraup合成"})
    assert sse.status_code == 200
    assert "event: result" in sse.text
    assert "Skraup" in sse.text


def test_api_synthesis_planner_curated_and_bfs() -> None:
    res = client.post(
        "/api/synthesis/plan",
        json={
            "starting_material": "苯",
            "target_product": "间溴硝基苯",
            "max_steps": 3,
            "constraints": ["textbook_only"],
            "free_text_constraints": "",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["found"] is True
    assert len(data["steps"]) == 2
    assert "硝化" in data["steps"][0]["title_zh"]

    res_bfs = client.post(
        "/api/synthesis/plan",
        json={
            "starting_material": "苯",
            "target_product": "苯胺",
            "max_steps": 3,
            "constraints": [],
            "free_text_constraints": "",
        },
    )
    assert res_bfs.status_code == 200
    bfs_data = res_bfs.json()
    assert bfs_data["found"] is True
    assert len(bfs_data["steps"]) == 2


def test_magpie_url_normalization_and_env_key_security() -> None:
    import tempfile

    assert normalize_openai_v1_base("http://127.0.0.1:3425") == "http://127.0.0.1:3425/v1"
    assert normalize_openai_v1_base("http://127.0.0.1:3425/v1/") == "http://127.0.0.1:3425/v1"
    assert normalize_openai_v1_base("http://127.0.0.1:3425/v1/chat/completions") == "http://127.0.0.1:3425/v1"
    assert is_local_endpoint("http://127.0.0.1:3425/v1") is True
    assert is_local_endpoint("https://api.deepseek.com/v1") is False

    with tempfile.TemporaryDirectory() as td:
        env_file = Path(td) / ".env"
        reg = ProviderRegistry(env_path=env_file)
        secret = "magpie-super-secret-token-123456"
        cfg = reg.update_config(
            ProviderConfigUpdate(
                mode="llm_hybrid",
                provider_name="Magpie 本地网关",
                base_url="http://127.0.0.1:3425/v1",
                model="deepseek/deepseek-chat",
                api_key=secret,
            )
        )
        # Secret must be written to .env and NEVER exposed in serialized config
        assert env_file.exists()
        assert secret in env_file.read_text(encoding="utf-8")
        dumped = cfg.model_dump_json()
        assert secret not in dumped
        assert cfg.api_key_set is True
        assert reg.is_llm_ready() is True


def test_neuro_symbolic_self_correction_and_graceful_degradation() -> None:
    # Round 1 returns chemically impossible heavy-atom alchemy (cannot be auto-balanced); Round 2 fixes it -> passes 6/6 gates!
    bad_round = {
        "name_zh": "测试 SN2",
        "name_en": "SN2",
        "chapter": "第八章 卤代烃",
        "family": "亲核取代（饱和碳）",
        "reagents": "NaOH",
        "summary_zh": "测试",
        "key_points": ["背面进攻"],
        "steps": [
            {
                "title_zh": "错误平衡步",
                "conditions": "",
                "mapped_rxn": "[CH3:1][Br:2]>>[CH3:1][CH2:3][CH2:4][OH:5]",  # impossible multi-heavy alchemy
                "explanation_zh": "错误示例",
            }
        ],
    }
    good_round = {
        **bad_round,
        "steps": [
            {
                "title_zh": "SN2 背面亲核取代",
                "conditions": "NaOH",
                "mapped_rxn": "[OH-:1].[CH3:2][Br:3]>>[CH3:2][OH:1].[Br-:3]",
                "explanation_zh": "氢氧根背面进攻溴甲烷碳原子并离去溴负离子。",
            }
        ],
    }
    calls = [bad_round, good_round]
    stages: list[str] = []

    with patch("orgchem_mech.api.llm_engine._call_llm_json", side_effect=calls):
        res = generate_mechanism_with_llm(
            "复杂未知SN2测试反应",
            progress_cb=lambda s, _i, _t: stages.append(s),
            max_rounds=3,
            allow_rag_fallback=False,
        )
    assert res["verified"] is True
    assert res["degraded"] is False
    assert res["source"] == "llm_verified"
    assert "<svg" in res["steps"][0]["svg"]
    assert any("第 2 轮" in s for s in stages)

    # All 3 rounds invalid (and no RAG fallback) -> graceful degradation (no broken curly arrows!)
    with patch("orgchem_mech.api.llm_engine._call_llm_json", return_value=bad_round):
        deg = generate_mechanism_with_llm("复杂测试反应", max_rounds=3, allow_rag_fallback=False)
    assert deg["verified"] is False
    assert deg["degraded"] is True
    assert "degraded_notice_zh" in deg
    assert "<svg" in deg["steps"][0]["svg"]


def test_symbolic_repair_rescues_unmapped_and_messy_llm_steps() -> None:
    from orgchem_mech.chem.symbolic_repair import repair_and_validate_step

    cases = [
        "CCBr + [OH-] -> CCO + [Br-]",
        "CC=C >> C[CH+]C",
        "CCBr.[OH-] >> CCO",
        "[Na+].[OH-].CCBr >> CCO.[Br-]",
        "[CH3:1][CH2:1][Br:2].[OH-:3]>>[CH3:1][CH2:1][OH:3].[Br-:2]",
        "[CH3:1][C:2](=[O:3])[O-:4].[H3O+:5]>>[CH3:1][C:2](=[O:3])[OH:4].[H2O:5]",
        "[CH3:2][CH:3]([CH3:4])([CH3:5])[H:6].[Br:1]>>[CH3:2][C:3]([CH3:4])[CH3:5].[Br:1][H:6]",
        "[c1ccccc1][CH2:2][Br:3].[OH-:4]>>[c1ccccc1][CH2:2][OH:4].[Br-:3]",
        "C=CC=C.C=C >> C1=CCCCC1",
    ]
    for rxn in cases:
        rep = repair_and_validate_step(rxn, step_index=1, title="repair_test", run_visual_gate=True)
        assert rep.ok and rep.step_spec is not None, f"Failed to repair {rxn}: {rep.diagnostics}"


def test_complete_catalog_and_natural_reaction_signature_matching() -> None:
    cat = client.get("/api/catalog").json()
    assert len(cat["reactions"]) >= 165

    expected = [
        ("2-甲基丙烷 + Br₂，hν -> 2-溴-2-甲基丙烷", "2-03"),
        ("氧化苯乙烯 + CH₃ONa / CH₃OH -> PhCH(OH)CH₂OCH₃", "9-22"),
        ("氧化苯乙烯 + CH₃OH / H⁺ -> PhCH(OCH₃)CH₂OH", "9-23"),
        ("Cbz-Gly + Ala-OCH₃ + DCC，CH₂Cl₂ -> Cbz-Gly-Ala-OCH₃", "17-07"),
        ("苯乙酮 + m-CPBA -> 乙酸苯酯", "12-12"),
        ("1-丁炔 + ① BH₃·THF ② H₂O₂ / OH⁻ -> 丁醛", "4-08"),
    ]
    for q, code in expected:
        res = client.post("/api/mechanism/query", json={"query": q})
        assert res.status_code == 200
        data = res.json()
        assert data["matched"] is True
        assert data["mechanism"]["verified"] is True
        assert data["mechanism"]["code"] == code, f"Expected {code} for {q}, got {data['mechanism']['code']}"


def test_standardized_json_output_and_rxn_sanitization() -> None:
    from orgchem_mech.api.llm_engine import _sanitize_llm_mapped_rxn, _strip_thinking_and_extract_json

    raw = (
        "<think>draft {broken json</think>\n"
        "<json_output>\n"
        '{"name_zh": "SN2 水解", "steps": [{"mapped_rxn": "[OH-:1] + [CH3:2][Br:3] >> [CH3:2][OH:1] + [Br-:3]"}]}\n'
        "</json_output>"
    )
    parsed = _strip_thinking_and_extract_json(raw)
    assert parsed["name_zh"] == "SN2 水解"
    assert len(parsed["steps"]) == 1

    sanitized = _sanitize_llm_mapped_rxn(parsed["steps"][0]["mapped_rxn"])
    assert sanitized == "[OH-:1].[CH3:2][Br:3]>>[CH3:2][OH:1].[Br-:3]"


def test_dev_trace_endpoints() -> None:
    # Clear existing traces
    r_del = client.delete("/api/dev/traces")
    assert r_del.status_code == 200
    assert r_del.json()["ok"] is True

    # Trigger a local mechanism query so an api_mechanism trace is recorded
    r_q = client.post("/api/mechanism/query", json={"query": "Skraup"})
    assert r_q.status_code == 200
    assert r_q.json()["matched"] is True

    r_list = client.get("/api/dev/traces")
    assert r_list.status_code == 200
    traces = r_list.json()["traces"]
    assert len(traces) >= 1
    top = traces[0]
    assert top["kind"] == "api_mechanism"
    assert top["input_payload"]["query"] == "Skraup"
    assert top["parsed_output"]["matched"] is True
    # Bulky SVG should be summarized in trace payload
    assert str(top["parsed_output"]["mechanism"]["overview_svg"]).startswith("<svg ... (")


def test_prediction_mode_curated_vs_pure_predict() -> None:
    res_cur = client.post(
        "/api/reaction/predict",
        json={
            "reactant": "CCBr",
            "conditions": "NaOH / H2O",
            "prediction_mode": "curated",
        },
    )
    assert res_cur.status_code == 200
    d_cur = res_cur.json()
    assert d_cur["matched"] is True
    assert d_cur["prediction_mode"] == "curated"
    assert d_cur["mode_warning_zh"] == ""

    res_pure = client.post(
        "/api/reaction/predict",
        json={
            "reactant": "CCBr",
            "conditions": "NaOH / H2O",
            "prediction_mode": "pure_predict",
        },
    )
    assert res_pure.status_code == 200
    d_pure = res_pure.json()
    assert d_pure["prediction_mode"] == "pure_predict"
    assert "不建议用于考试以及作业" in d_pure["mode_warning_zh"]


    # Clear again
    assert client.delete("/api/dev/traces").json()["ok"] is True
    assert client.get("/api/dev/traces").json()["traces"] == []

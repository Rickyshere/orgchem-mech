"""Check paired evaluation, calibration denominators and error reporting."""

import json
import sys
from types import SimpleNamespace

import pytest

from scripts import eval_nl_cond_pipeline as evaluation


def _with_fp(row: dict) -> dict:
    fp, field_fps = evaluation._build_item_fingerprints(row)
    return {**row, "content_fingerprint": fp, "field_fingerprints": field_fps}


def test_paired_evaluation_reorders_both_tracks_and_textbook_vector():
    raw_rows = [
        {
            "id": "a",
            "track": "Track_1_Textbook_NL",
            "substrate_smiles": ["CC"],
            "conditions": "HBr",
            "answer_product_smiles": ["CCBr"],
            "top1": 1,
            "top4": 1,
        },
        {
            "id": "b",
            "track": "other",
            "substrate_smiles": ["CCC"],
            "conditions": "Br2",
            "answer_product_smiles": ["CCCBr"],
            "top1": 0,
            "top4": 1,
        },
        {
            "id": "c",
            "track": "Track_1_Textbook_NL",
            "substrate_smiles": ["C=C"],
            "conditions": "HCl",
            "answer_product_smiles": ["CCCl"],
            "top1": 0,
            "top4": 0,
        },
    ]
    rows = [_with_fp(r) for r in raw_rows]
    base = {"items": rows, "curated_t1_vec": [0, 1]}
    stats = evaluation._compare_reports(base, rows[::-1], [1, 0])
    assert "curated_top1_Track_1" in stats
    assert all(v["n01_gained"] == v["n10_lost"] == 0 and v["pairing_verified"] for v in stats.values())
    for replacement in ({"id": "x"}, {"id": "b"}, {"track": "other"}):
        with pytest.raises(ValueError):
            evaluation._compare_reports(base, [rows[0] | replacement, *rows[1:]], [])


def test_calibration_includes_zero_and_one_but_not_abstentions():
    items = [{"calibrated_prob": p, "top1": hit} for p, hit in [(0, 1), (1, 1), (0.95, 0), (None, 0)]]
    result = evaluation._top1_calibration(items)
    assert result["calibration_n"] == 3
    assert result["top1_ece"] == pytest.approx(0.65)
    assert result["top1_brier"] == pytest.approx((1 + 0.95**2) / 3, abs=1e-6)
    assert evaluation._top1_calibration(items[-1:])["top1_ece"] is None
    with pytest.raises(ValueError):
        evaluation._top1_calibration([{"calibrated_prob": float("nan"), "top1": 0}])


def test_cli_keeps_prediction_and_audit_errors_in_denominator(monkeypatch, tmp_path):
    row = {"id": "case", "track": "Track_1_Textbook_NL", "substrate_smiles": ["CC"],
           "answer_product_smiles": ["C=C"], "conditions": "HBr"}
    (tmp_path / "bench.jsonl").write_text(json.dumps(row), encoding="utf-8")
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["eval", "--parser-mode", "deterministic", "--tag", "test",
                                      "--bench", "bench.jsonl", "--eval-curated-track1"])

    def predict(*args, beam_search_only, **kwargs):
        if beam_search_only:
            raise RuntimeError("prediction failed")
        return [], None, [SimpleNamespace(major_product_smiles="C=C")]

    def audit(candidate):
        raise ValueError("invalid chain")

    monkeypatch.setattr(evaluation, "predict_substrate_reaction_pathways", predict)
    monkeypatch.setattr(evaluation, "audit_predicted_pathway", audit)
    evaluation.main()
    report = json.loads((tmp_path / "data/rsi_logs/eval_nl_cond_test.json").read_text(encoding="utf-8"))
    assert [r["stage"] for r in report["errors"]] == ["pure_predict", "curated_audit"]
    assert report["pure_results"]["OVERALL"]["n"] == 1
    assert report["pure_results"]["OVERALL"]["produced"] == 0
    assert report["curated_track1_results"]["top1"] == 1
    assert report["curated_track1_results"]["joint"] == 0
    assert report["arguments"]["eval_curated_track1"] is True
    assert report["cache_metadata"]["recomputed"] == 1
    assert report["cache_metadata"]["hits"] == 0
    assert report["benchmark_metadata"]["n_items"] == 1


def test_paired_report_rejects_same_id_content_drift_and_legacy_without_flag(monkeypatch):
    base_raw = [
        {
            "id": "r1",
            "track": "Track_1_Textbook_NL",
            "substrate_smiles": ["CC"],
            "conditions": "HBr",
            "answer_product_smiles": ["CCBr"],
            "expected_json": {"alpb_solvent": "water"},
            "top1": 1,
            "top4": 1,
        },
        {
            "id": "r2",
            "track": "Track_2_USPTO_Cond_NL",
            "substrate_smiles": ["CCC"],
            "conditions": "NaOH",
            "answer_product_smiles": ["CCCO"],
            "top1": 0,
            "top4": 1,
        },
    ]
    base_rows = [_with_fp(r) for r in base_raw]
    base = {"items": base_rows}

    def fail_mcnemar(*args, **kwargs):
        raise AssertionError("Significance must not run on mismatched content")

    monkeypatch.setattr(evaluation, "_mcnemar_and_bootstrap", fail_mcnemar)
    for mutation in (
        {"substrate_smiles": ["CCCC"]},
        {"conditions": "HCl"},
        {"answer_product_smiles": ["CCCl"]},
        {"expected_json": {"alpb_solvent": "thf"}},
    ):
        cand_rows = [_with_fp(base_raw[0] | mutation), base_rows[1]]
        with pytest.raises(ValueError, match="r1"):
            evaluation._compare_reports(base, cand_rows, [])

    # Legacy baseline without content_fingerprint is rejected by default, allowed explicitly
    legacy_base = {"items": [{"id": "r1", "track": "Track_1_Textbook_NL", "top1": 1, "top4": 1}]}
    curr = [_with_fp(base_raw[0])]
    with pytest.raises(ValueError, match="content_fingerprint"):
        evaluation._compare_reports(legacy_base, curr, [])

    monkeypatch.undo()
    compat = evaluation._compare_reports(legacy_base, curr, [], allow_unverified_baseline=True)
    assert compat["pure_top1_overall"]["pairing_verified"] is False
    assert compat["pure_top1_overall"]["pairing_status"] == "unverified_legacy_compat"


def test_condition_cache_fingerprints_invalidate_selectively_with_mock_llm(monkeypatch, tmp_path):
    from orgchem_mech.chem import llm_condition_parser as llm_cp

    calls: list[list[tuple[str, str]]] = []

    class FakeParser:
        source_tag = "mock_qwen"

        def parse_batch(self, pairs, batch_size=8, max_new_tokens=260):
            calls.append(list(pairs))
            return [llm_cp.deterministic_condition_parse(raw, sub) for raw, sub in pairs]

    monkeypatch.setattr(evaluation, "get_llm_condition_parser", lambda: FakeParser())
    monkeypatch.setattr(evaluation, "unload_llm_condition_parser", lambda: None)

    rows = [
        {"id": "1", "track": "T1", "substrate_smiles": ["CC"], "conditions": "HBr", "answer_product_smiles": ["CCBr"]},
        {"id": "2", "track": "T1", "substrate_smiles": ["C=C"], "conditions": "Br2", "answer_product_smiles": ["BrCCBr"]},
        {"id": "3", "track": "T2", "substrate_smiles": ["CCO"], "conditions": "PCC", "answer_product_smiles": ["CC=O"]},
    ]
    cache_path = tmp_path / "cache.jsonl"
    adp_dir = tmp_path / "adapter"
    adp_dir.mkdir()
    (adp_dir / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")

    # 1. Cold start -> parses all 3
    s1 = {}
    evaluation._parse_all_conditions(
        rows, parser_mode="qwen3_zeroshot", adapter_dir=None, cache_path=cache_path, refresh_cache=False, cache_stats=s1
    )
    assert len(calls) == 1 and len(calls[0]) == 3 and s1["hits"] == 0 and s1["recomputed"] == 3

    # 2. Answer-only change -> 0 parser calls, 3 cache hits
    rows_ans = [dict(r, answer_product_smiles=["CCC"]) for r in rows]
    s2 = {}
    evaluation._parse_all_conditions(
        rows_ans, parser_mode="qwen3_zeroshot", adapter_dir=None, cache_path=cache_path, refresh_cache=False, cache_stats=s2
    )
    assert len(calls) == 1 and s2["hits"] == 3 and s2["recomputed"] == 0

    # 3. Single condition edit -> recomputes ONLY that 1 row
    rows_one = [rows[0], dict(rows[1], conditions="Cl2"), rows[2]]
    s3 = {}
    evaluation._parse_all_conditions(
        rows_one, parser_mode="qwen3_zeroshot", adapter_dir=None, cache_path=cache_path, refresh_cache=False, cache_stats=s3
    )
    assert len(calls) == 2 and calls[1] == [("Cl2", "C=C")]
    assert s3["hits"] == 2 and s3["invalidated_input_mismatch"] == 1 and s3["recomputed"] == 1

    # 4. Decoding setting change (max_new_tokens) -> invalidates all 3
    s4 = {}
    evaluation._parse_all_conditions(
        rows_one, parser_mode="qwen3_zeroshot", adapter_dir=None, cache_path=cache_path, refresh_cache=False, max_new_tokens=128, cache_stats=s4
    )
    assert len(calls) == 3 and len(calls[2]) == 3 and s4["invalidated_config_mismatch"] == 3

    # 5. Mode/adapter change -> invalidates all 3; modifying adapter_config invalidates again
    s5 = {}
    evaluation._parse_all_conditions(
        rows_one, parser_mode="qwen3_lora", adapter_dir=str(adp_dir), cache_path=cache_path, refresh_cache=False, cache_stats=s5
    )
    assert len(calls) == 4 and s5["invalidated_config_mismatch"] == 3
    (adp_dir / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
    s6 = {}
    evaluation._parse_all_conditions(
        rows_one, parser_mode="qwen3_lora", adapter_dir=str(adp_dir), cache_path=cache_path, refresh_cache=False, cache_stats=s6
    )
    assert len(calls) == 5 and s6["invalidated_config_mismatch"] == 3

    # 6. Prompt change -> invalidates all 3
    monkeypatch.setattr(llm_cp, "SYSTEM_PROMPT", llm_cp.SYSTEM_PROMPT + " [v2]")
    s7 = {}
    evaluation._parse_all_conditions(
        rows_one, parser_mode="qwen3_lora", adapter_dir=str(adp_dir), cache_path=cache_path, refresh_cache=False, cache_stats=s7
    )
    assert len(calls) == 6 and s7["invalidated_config_mismatch"] == 3

    # 7. Legacy cache without fingerprints -> warning + zero silent reuse
    legacy_lines = [json.dumps({"id": r["id"], "parsed": {"raw_conditions": r["conditions"]}}) for r in rows_one]
    cache_path.write_text("\n".join(legacy_lines) + "\n", encoding="utf-8")
    s8 = {}
    with pytest.warns(UserWarning, match="legacy condition cache"):
        evaluation._parse_all_conditions(
            rows_one, parser_mode="qwen3_lora", adapter_dir=str(adp_dir), cache_path=cache_path, refresh_cache=False, cache_stats=s8
        )
    assert len(calls) == 7 and s8["invalidated_missing_fingerprint"] == 3 and s8["hits"] == 0 and s8["recomputed"] == 3


def test_end_to_end_small_sample_cli_metadata_and_cache_counts(monkeypatch, tmp_path):
    bench = [
        {"id": "s1", "track": "Track_1_Textbook_NL", "substrate_smiles": ["CC"], "conditions": "HBr", "answer_product_smiles": ["CCBr"]},
        {"id": "s2", "track": "Track_2_USPTO_Cond_NL", "substrate_smiles": ["C=C"], "conditions": "Br2", "answer_product_smiles": ["BrCCBr"]},
    ]
    (tmp_path / "bench.jsonl").write_text("\n".join(json.dumps(r) for r in bench) + "\n", encoding="utf-8")
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    monkeypatch.setattr(evaluation, "predict_substrate_reaction_pathways", lambda *a, **kw: ([], None, []))

    monkeypatch.setattr(sys, "argv", ["eval", "--parser-mode", "baseline", "--tag", "b2", "--bench", "bench.jsonl"])
    evaluation.main()
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval", "--parser-mode", "deterministic", "--tag", "d2", "--bench", "bench.jsonl",
         "--baseline-report", "data/rsi_logs/eval_nl_cond_b2.json"],
    )
    evaluation.main()
    rep_det = json.loads((tmp_path / "data/rsi_logs/eval_nl_cond_d2.json").read_text(encoding="utf-8"))
    assert rep_det["baseline_pairing"]["verified"] is True
    assert rep_det["cache_metadata"]["recomputed"] == 2 and rep_det["cache_metadata"]["hits"] == 0

    # Re-run with unchanged inputs -> 2 cache hits
    evaluation.main()
    rep_det2 = json.loads((tmp_path / "data/rsi_logs/eval_nl_cond_d2.json").read_text(encoding="utf-8"))
    assert rep_det2["cache_metadata"]["hits"] == 2 and rep_det2["cache_metadata"]["recomputed"] == 0

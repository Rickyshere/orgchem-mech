"""Check paired evaluation, calibration denominators and error reporting."""

import json
import sys
from types import SimpleNamespace

import pytest

from scripts import eval_nl_cond_pipeline as evaluation


def test_paired_evaluation_reorders_both_tracks_and_textbook_vector():
    rows = [
        {"id": "a", "track": "Track_1_Textbook_NL", "top1": 1, "top4": 1},
        {"id": "b", "track": "other", "top1": 0, "top4": 1},
        {"id": "c", "track": "Track_1_Textbook_NL", "top1": 0, "top4": 0},
    ]
    base = {"items": rows, "curated_t1_vec": [0, 1]}
    stats = evaluation._compare_reports(base, rows[::-1], [1, 0])
    assert "curated_top1_Track_1" in stats
    assert all(v["n01_gained"] == v["n10_lost"] == 0 for v in stats.values())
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

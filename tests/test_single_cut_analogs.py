from pathlib import Path
import sys
from types import SimpleNamespace


def test_analog_requires_matching_partners_conditions_and_out_of_fold_support(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_single_cut_analogs import AnalogIndex, _canonical, _condition_ablation, _substrates

    index = AnalogIndex()
    for group, fold in [("C", 0), ("CC", 1), ("CC", 1)]:
        row = {
            "substrate_smiles": [group + "c1ccc(C=O)cc1", "O"],
            "answer_product_smiles": [group + "c1ccc(CO)cc1"],
            "conditions": "reduction",
        }
        index.add(row, _substrates(row), fold)

    query = _substrates({"substrate_smiles": ["CCCc1ccc(C=O)cc1", "O"]})
    target = _canonical("CCCc1ccc(CO)cc1")
    assert len(index.propose(query, "reduction")[target]) == 2
    assert len(index.propose(query, "reduction", excluded_fold=1)[target]) == 1
    assert not index.propose(query, "oxidation")
    assert not index.propose(tuple(s for s in query if s != "O"), "reduction")
    different_conditions = dict(substrate_smiles=list(query), conditions="oxidation", answer_product_smiles=[target])
    assert _condition_ablation(index, [different_conditions])["pool_hit"] == 1


def test_agreement_cannot_promote_a_macro_or_gate_rejected_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_single_cut_analogs as experiment

    candidates = [
        SimpleNamespace(pathway_id=pid, major_product_smiles=smi, calibrated_prob=0.7)
        for pid, smi in [("l2_beam_1", "CC=O"), ("l5_macro_2", "CCO")]
    ]
    monkeypatch.setattr(experiment, "predict_substrate_reaction_pathways", lambda *a, **kw: ([], None, candidates))
    audit = SimpleNamespace(step_count=1, passed_strict_gate=False, charge_conserved_ratio=1.0)
    monkeypatch.setattr(experiment, "audit_predicted_pathway", lambda path: audit)
    row = dict(id="probe", substrate_smiles=["CC(=O)O"], answer_product_smiles=["CCO"])
    assert experiment._paired_case(row, "CCO")["status"] == "no_elementary_chain"
    candidates[1].pathway_id = "l2_beam_2"
    assert experiment._paired_case(row, "CCO")["status"] == "gate_rejected"
    audit.passed_strict_gate = True
    result = experiment._paired_case(row, "CCO")
    assert result["status"] == "promoted" and result["analog"]["top1"] and not result["base"]["top1"]


def test_unfolded_analog_requires_exact_terminal_product_and_charge_balance(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_single_cut_analogs as experiment
    from orgchem_mech.chem.forward_predictor import parse_condition_profile
    from orgchem_mech.chem.polar_elementary_engine import ElementaryPolarCandidate

    row = {"substrate_smiles": ["CN", "[OH3+]"]}
    conditions = parse_condition_profile("")
    step = ElementaryPolarCandidate(
        step_type="proton_transfer", name_zh="质子转移", name_en="proton transfer", score=1.0,
        reactant_smiles="CN.[OH3+]", major_product_smiles="C[NH3+]", all_product_smiles="C[NH3+].O",
        rationale_zh="",
    )
    monkeypatch.setattr(experiment, "unfold_macro_pathway_to_elementary_chain", lambda *args, **kw: [step])
    assert experiment._unfold_target(row, "CC", conditions, 50) == (None, "terminal_mismatch")
    assert experiment._unfold_target(row, "C[NH3+]", conditions, 50)[1] == "verified"
    step.reactant_smiles = "CN.O"
    assert experiment._unfold_target(row, "C[NH3+]", conditions, 50) == (None, "gate_rejected")

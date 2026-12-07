"""Unified benchmark & evaluation harness for:
1) Lu Tao 9th Edition Forward Reaction Prediction Suite (curated substrate+conditions -> expected product + mechanism)
2) Unseen Advanced Benchmark (`stress_set.jsonl`, 79 oMe-Gold reactions) — STRICTLY ZERO-LEAKAGE (never sees reaction name or answer).

Run:
    $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe benchmarks/run_forward_prediction_benchmark.py
"""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import time
from typing import Any

from rdkit import Chem

from orgchem_mech.chem.forward_predictor import predict_substrate_reaction_pathways
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings


def _canon(smi: str) -> str:
    with suppress_rdkit_warnings():
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return smi.strip()
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


# ---------------------------------------------------------------------------
# Track 1: Lu Tao 9th Edition Forward Reaction Prediction Suite (50+ canonical reactions)
# ---------------------------------------------------------------------------

LUTAO_FORWARD_CASES: list[tuple[str, str, str, str]] = [
    # (id, reactant_smiles, conditions, expected_major_product_smiles)
    # Ch 2: Alkanes
    ("2-03-isobutane", "CC(C)C", "Br₂ / hν", "CC(C)(C)Br"),
    ("2-03-cyclohexane", "C1CCCCC1", "Cl₂ / hν", "ClC1CCCCC1"),
    # Ch 3: Alkenes
    ("3-02-propene", "CC=C", "Br₂ / CCl₄", "CC(Br)CBr"),
    ("3-02-cyclohexene", "C1=CCCCC1", "Br₂ / CCl₄", "BrC1CCCCC1Br"),
    ("3-02-1mecyclohexene", "CC1=CCCCC1", "Br₂ / CCl₄", "CC1(Br)CCCCC1Br"),
    ("3-03-propene", "CC=C", "干燥 HBr", "CC(C)Br"),
    ("3-03-isobutene", "CC(C)=C", "干燥 HCl", "CC(C)(C)Cl"),
    ("3-03-1mecyclohexene", "CC1=CCCCC1", "干燥 HBr", "CC1(Br)CCCCC1"),
    ("3-03b-hydride-shift", "CC(C)C=C", "干燥 HBr", "CCC(C)(C)Br"),
    ("3-04-propene-hyd", "CC=C", "H₂O / 稀 H₂SO₄", "CC(C)O"),
    ("3-04-1mecyclohexene-hyd", "CC1=CCCCC1", "H₂O / 稀 H₂SO₄", "CC1(O)CCCCC1"),
    ("3-06-halohydrin", "CC=C", "Br₂ / H₂O", "CC(O)CBr"),
    ("3-07-propene-rad", "CC=C", "HBr / ROOR，hν", "CCCBr"),
    ("3-07-1mecyclohexene-rad", "CC1=CCCCC1", "HBr / ROOR，hν", "CC1CCCCC1Br"),
    ("3-07-isobutene-rad", "CC(C)=C", "HBr / ROOR", "CC(C)CBr"),
    ("3-08-propene-hb", "CC=C", "① BH₃·THF ② H₂O₂ / NaOH", "CCCO"),
    ("3-08-1mecyclohexene-hb", "CC1=CCCCC1", "① BH₃·THF ② H₂O₂ / NaOH", "CC1CCCCC1O"),
    ("3-12-cyclohexene-epox", "C1=CCCCC1", "m-CPBA / CH₂Cl₂", "C1CCC2OC2C1"),
    ("3-12-propene-epox", "CC=C", "m-CPBA", "CC1CO1"),
    # Ch 7: Aromatics (SEAr & side-chain)
    ("7-01-benzene-br", "c1ccccc1", "Br₂ / FeBr₃", "Brc1ccccc1"),
    ("7-01-toluene-br", "Cc1ccccc1", "Br₂ / FeBr₃", "Cc1ccc(Br)cc1"),
    ("7-02-benzene-no2", "c1ccccc1", "浓 HNO₃ + 浓 H₂SO₄", "O=[N+]([O-])c1ccccc1"),
    ("7-02-toluene-no2", "Cc1ccccc1", "浓 HNO₃ + 浓 H₂SO₄", "Cc1ccc([N+](=O)[O-])cc1"),
    ("7-02-bromobenzene-no2", "Brc1ccccc1", "浓 HNO₃ + 浓 H₂SO₄", "O=[N+]([O-])c1ccc(Br)cc1"),
    ("7-02-nitrobenzene-br", "O=[N+]([O-])c1ccccc1", "Br₂ / FeBr₃", "O=[N+]([O-])c1cccc(Br)c1"),
    ("7-05-benzene-fc", "c1ccccc1", "CH₃COCl / 无水 AlCl₃", "CC(=O)c1ccccc1"),
    ("7-05-toluene-fc", "Cc1ccccc1", "CH₃COCl / 无水 AlCl₃", "CC(=O)c1ccc(C)cc1"),
    ("7-10-toluene-rad", "Cc1ccccc1", "Br₂ / hν", "BrCc1ccccc1"),
    # Ch 8: Alkyl Halides (SN2, SN1, E2 Saytzeff, E2 Hofmann)
    ("8-01a-etbr-oh", "CCBr", "NaOH / H₂O", "CCO"),
    ("8-01b-tbu-sn1", "CC(C)(C)Br", "H₂O", "CC(C)(C)O"),
    ("8-02-williamson-me", "CCBr", "CH₃ONa / CH₃OH", "CCOC"),
    ("8-02-williamson-et", "CCCBr", "C₂H₅ONa / C₂H₅OH", "CCCOCC"),
    ("8-04-cyanolysis", "CCBr", "NaCN / 乙醇-水", "CCC#N"),
    ("8-06-e2-saytzeff", "CCC(C)Br", "KOH / 乙醇，加热", "CC=CC"),
    ("8-06-e2-hofmann", "CCC(C)Br", "t-BuOK / t-BuOH，加热", "C=CCC"),
    ("8-06-e2-cyclohex", "BrC1CCCCC1", "KOH / 乙醇，加热", "C1=CCCCC1"),
    # Ch 9: Alcohols & Epoxides
    ("9-04-pbr3-pr", "CCCO", "PBr₃", "CCCBr"),
    ("9-04-pbr3-sec", "CCC(C)O", "PBr₃", "CCC(C)Br"),
    ("9-06-dehyd-2buoh", "CCC(C)O", "浓 H₂SO₄，170 ℃", "CC=CC"),
    ("9-06-dehyd-cyclohexanol", "OC1CCCCC1", "浓 H₂SO₄，170 ℃", "C1=CCCCC1"),
    ("9-22-epox-base-pr", "CC1CO1", "CH₃ONa / CH₃OH", "COCC(C)O"),
    ("9-22-epox-base-st", "C1OC1c1ccccc1", "CH₃ONa / CH₃OH", "COCC(O)c1ccccc1"),
    ("9-23-epox-acid-pr", "CC1CO1", "CH₃OH / H⁺", "COC(C)CO"),
    ("9-23-epox-acid-st", "C1OC1c1ccccc1", "CH₃OH / H⁺", "COC(CO)c1ccccc1"),
    # Ch 10: Aldehydes & Ketones
    ("10-01-cyanohydrin-ald", "CC=O", "HCN / NaCN", "CC(O)C#N"),
    ("10-01-cyanohydrin-ket", "CC(=O)C", "HCN / NaCN", "CC(C)(O)C#N"),
    ("10-07-nabh4-ald", "CCC=O", "NaBH₄ / CH₃OH", "CCCO"),
    ("10-07-nabh4-ket", "O=C1CCCCC1", "NaBH₄ / CH₃OH", "OC1CCCCC1"),
    ("10-10-aldol-acetald", "CC=O", "稀 NaOH，加热", "CC=CC=O"),
    ("10-10-aldol-propanal", "CCC=O", "稀 NaOH，加热", "CCC=C(C)C=O"),
    # Ch 11 & 12: Carboxylic Acids, Derivatives, Rearrangements
    ("11-04-fischer-et", "CC(=O)O", "CH₃CH₂OH / 浓 H₂SO₄", "CCOC(C)=O"),
    ("11-04-fischer-me", "CCC(=O)O", "CH₃OH / 浓 H₂SO₄", "CCC(=O)OC"),
    ("12-01-saponification", "COC(=O)c1ccccc1", "NaOH / H₂O", "O=C(O)c1ccccc1"),
    ("12-11-beckmann-c6", "ON=C1CCCCC1", "浓 H₂SO₄，加热", "O=C1CCCCCN1"),
    ("12-11-beckmann-c5", "ON=C1CCCC1", "浓 H₂SO₄，加热", "O=C1CCCCN1"),
    ("12-12-bv-cyclohexanone", "O=C1CCCCC1", "m-CPBA", "O=C1CCCCCO1"),
    ("12-12-bv-2mecyclohexanone", "CC1CCCCC1=O", "m-CPBA", "CC1CCCCC(=O)O1"),
    ("12-12-bv-acetophenone", "CC(=O)c1ccccc1", "m-CPBA", "CC(=O)Oc1ccccc1"),
]


def evaluate_lutao_suite() -> dict[str, Any]:
    from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway

    t0 = time.perf_counter()
    passed = 0
    mech_gate_pass = 0
    failed: list[dict[str, str]] = []
    for cid, rct, cond, exp in LUTAO_FORWARD_CASES:
        exp_c = _canon(exp)
        _, _, cands = predict_substrate_reaction_pathways(rct, cond)
        pred_top1 = _canon(cands[0].major_product_smiles) if cands else ""
        if cands and audit_predicted_pathway(cands[0]).passed_strict_gate:
            mech_gate_pass += 1
        if pred_top1 == exp_c:
            passed += 1
        else:
            failed.append(
                {
                    "id": cid,
                    "rct": rct,
                    "cond": cond,
                    "expected": exp_c,
                    "got": pred_top1,
                    "top3": [(_canon(c.major_product_smiles), c.pathway_id) for c in cands[:3]],
                }
            )
    return {
        "total": len(LUTAO_FORWARD_CASES),
        "passed": passed,
        "accuracy": round(passed / max(1, len(LUTAO_FORWARD_CASES)), 4),
        "mech_gate_pass": mech_gate_pass,
        "mech_gate_pct": round(100.0 * mech_gate_pass / max(1, len(LUTAO_FORWARD_CASES)), 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "failed": failed,
    }


def evaluate_stress_set(jsonl_path: Path) -> dict[str, Any]:
    from orgchem_mech.chem.mechanism_chain_validator import audit_predicted_pathway

    t0 = time.perf_counter()
    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    top1_hits = 0
    top4_hits = 0
    mech_gate_pass = 0
    by_diff = Counter()
    hits_by_diff = Counter()
    failures: list[dict[str, Any]] = []

    for rec in records:
        diff = rec["difficulty"]
        by_diff[diff] += 1
        subs = rec.get("substrate_smiles") or []
        reags = rec.get("reagent_smiles") or []
        cond = str(rec.get("conditions") or "")
        # Combine substrates into reactant SMILES; pass reagents + conditions into conditions string
        rct_smi = ".".join(subs)
        cond_full = (" ".join(reags) + " " + cond).strip() if reags else cond
        ans_set = {_canon(p) for p in (rec.get("answer_product_smiles") or [])}

        _, _, cands = predict_substrate_reaction_pathways(rct_smi, cond_full)
        pred_smis = [_canon(c.major_product_smiles) for c in cands[:4]]
        if cands and audit_predicted_pathway(cands[0]).passed_strict_gate:
            mech_gate_pass += 1

        hit1 = bool(pred_smis and pred_smis[0] in ans_set)
        hit4 = any(p in ans_set for p in pred_smis)
        if hit1:
            top1_hits += 1
            hits_by_diff[diff] += 1
        if hit4:
            top4_hits += 1
        if not hit1:
            failures.append(
                {
                    "q": rec["q"],
                    "id": rec["id"],
                    "name": rec["name"],
                    "diff": diff,
                    "rct": rct_smi,
                    "cond": cond_full[:80],
                    "expected": sorted(ans_set),
                    "got_top3": [(c.pathway_id, _canon(c.major_product_smiles)) for c in cands[:3]],
                }
            )

    return {
        "total": len(records),
        "top1_hits": top1_hits,
        "top1_accuracy": round(top1_hits / max(1, len(records)), 4),
        "top4_hits": top4_hits,
        "top4_accuracy": round(top4_hits / max(1, len(records)), 4),
        "mech_gate_pass": mech_gate_pass,
        "mech_gate_pct": round(100.0 * mech_gate_pass / max(1, len(records)), 2),
        "by_difficulty": {
            d: {"hits": hits_by_diff[d], "total": by_diff[d], "acc": round(hits_by_diff[d] / max(1, by_diff[d]), 4)}
            for d in ("easy", "medium", "hard")
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "failures": failures,
    }


def main() -> None:
    print("=== Track 1: Lu Tao 9th Edition Forward Reaction Prediction ===", flush=True)
    lt = evaluate_lutao_suite()
    print(
        f"Lu Tao: {lt['passed']}/{lt['total']} ({lt['accuracy'] * 100:.2f}%) | "
        f"MechGate: {lt['mech_gate_pass']}/{lt['total']} ({lt['mech_gate_pct']:.2f}%) in {lt['elapsed_s']}s",
        flush=True,
    )
    if lt["failed"]:
        print("Lu Tao failures:", json.dumps(lt["failed"], ensure_ascii=False, indent=2), flush=True)

    stress_path = Path(
        os.environ.get(
            "ORGCHEM_STRESS_SET_PATH",
            str(Path(__file__).resolve().parents[1] / "data" / "external" / "organic_mech_benchmark" / "out" / "stress_set.jsonl"),
        )
    )
    if stress_path.exists():
        print("\n=== Track 2: Unseen oMe-Gold 79 Stress Benchmark ===", flush=True)
        st = evaluate_stress_set(stress_path)
        print(
            f"oMe-Gold 79: Top-1 = {st['top1_hits']}/{st['total']} ({st['top1_accuracy'] * 100:.2f}%), "
            f"Top-4 = {st['top4_hits']}/{st['total']} ({st['top4_accuracy'] * 100:.2f}%) | "
            f"MechGate = {st['mech_gate_pass']}/{st['total']} ({st['mech_gate_pct']:.2f}%) in {st['elapsed_s']}s",
            flush=True,
        )
        print("By difficulty:", st["by_difficulty"], flush=True)

    try:
        from orgchem_mech.chem.quantum_xtb import flush_xtb_disk_cache
        flush_xtb_disk_cache()
    except Exception:
        pass


if __name__ == "__main__":
    main()

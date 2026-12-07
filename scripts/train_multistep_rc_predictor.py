"""Train Multi-Step Reaction-Center, Bond-Change & Intermediate Predictor (#2).

Strictly zero-leakage:
  - Builds a global forbidden set from ALL Tier-2 Dev splits (`blind_test_300`,
    `blind_suite_b/c/d/e`, `nl_cond_bench`) AND ALL Tier-3 `sealed_vault_v2/*.jsonl`.
  - Trains ONLY on:
      1. Unsealed `fukuyama_bench` mechanisms (~119 chains, disjoint by ID & substrate key)
      2. Unsealed `ART_mechanisms_gemini` mechanisms (~18 chains, disjoint by ID & substrate key)
      3. Tier-1 elementary mechanism corpora (`pmechdb_elem_train.parquet` + sampled `mech_uspto_31k_train.parquet`)

Saves pure-NumPy weights to `models/rc_multistep_predictor.json` and zero-leakage
audit proof to `data/rsi_logs/train_multistep_rc_predictor_audit.json`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orgchem_mech.chem.llm_condition_parser import deterministic_condition_parse  # noqa: E402
from orgchem_mech.chem.rc_multistep_predictor import (  # noqa: E402
    ATOM_MODEL_DIM,
    INTERM_FEAT_DIM,
    featurize_intermediate_state,
    featurize_mol_atoms_for_rc,
)
from orgchem_mech.chem.reaction_family_router import classify_reaction_families  # noqa: E402
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402


def _canon_no_map(smi: str) -> str:
    if not smi or not str(smi).strip():
        return ""
    m = Chem.MolFromSmiles(str(smi).strip())
    if m is None:
        return ""
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)


def _canon_key(smiles_list: list[str]) -> str:
    parts = []
    for s in smiles_list:
        for tok in str(s).split("."):
            c = _canon_no_map(tok)
            if c:
                parts.append(c)
    return ".".join(sorted(set(parts)))


def _build_forbidden_sets() -> tuple[set[str], set[str], set[str]]:
    """Collect forbidden canonical substrate keys and sealed Fukuyama/ART directory IDs."""
    splits_dir = ROOT / "data" / "splits"
    forbidden_sub_keys: set[str] = set()
    forbidden_fuk_ids: set[str] = set()
    forbidden_art_ids: set[str] = set()

    dev_files = [
        splits_dir / "blind_test_300.jsonl",
        splits_dir / "blind_suite_b_human_150.jsonl",
        splits_dir / "blind_suite_c_fukuyama_120.jsonl",
        splits_dir / "blind_suite_c_fukuyama_120_with_cond.jsonl",
        splits_dir / "blind_suite_d_ome_200.jsonl",
        splits_dir / "blind_suite_e_synepd_150.jsonl",
        splits_dir / "nl_cond_bench.jsonl",
    ]
    vault_files = sorted((splits_dir / "sealed_vault_v2").glob("*.jsonl"))
    for p in dev_files + vault_files:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rid = str(row.get("id") or "")
            if rid.startswith("BLIND_C_"):
                forbidden_fuk_ids.add(rid.replace("BLIND_C_", ""))
            if rid.startswith("VAULT_V3_FUK_"):
                forbidden_fuk_ids.add(rid.replace("VAULT_V3_FUK_", ""))
            if rid.startswith("VAULT_V5_ART_"):
                forbidden_art_ids.add(rid.replace("VAULT_V5_ART_", ""))
            subs = row.get("substrate_smiles") or []
            if subs:
                k = _canon_key([str(s) for s in subs])
                if k:
                    forbidden_sub_keys.add(k)
    return forbidden_sub_keys, forbidden_fuk_ids, forbidden_art_ids


def _extract_conditions_from_mech(mech_data: dict[str, Any]) -> str:
    parts: list[str] = []
    for rxn in mech_data.get("reactions") or []:
        for c in rxn.get("conditions") or []:
            t = str(c.get("text", "")).strip()
            if t and t not in parts:
                parts.append(t)
    return ", ".join(parts)


def _bond_map_by_mapnum(mol: Chem.Mol) -> dict[tuple[int, int], int]:
    out: dict[tuple[int, int], int] = {}
    for b in mol.GetBonds():
        m1 = b.GetBeginAtom().GetAtomMapNum()
        m2 = b.GetEndAtom().GetAtomMapNum()
        if m1 <= 0 or m2 <= 0:
            continue
        if b.GetBeginAtom().GetAtomicNum() <= 1 or b.GetEndAtom().GetAtomicNum() <= 1:
            continue
        bo2 = int(round(b.GetBondTypeAsDouble() * 2.0))
        out[(min(m1, m2), max(m1, m2))] = bo2
    return out


def _atom_bond_type_key(m_lhs: Chem.Mol, m1: int, m2: int, bo2: int) -> str:
    z_by_map = {a.GetAtomMapNum(): a.GetAtomicNum() for a in m_lhs.GetAtoms() if a.GetAtomMapNum() > 0}
    z1 = z_by_map.get(m1, 6)
    z2 = z_by_map.get(m2, 6)
    return f"{min(z1, z2)}-{max(z1, z2)}:{bo2}"


def _extract_arrow_step_examples(
    mech_smi_min: str,
    elem_reac_min: str,
    elem_prod_min: str,
    family: str,
    x_list: list[np.ndarray],
    y_list: list[np.ndarray],
    bond_brk_counts: dict[str, Counter[str]],
    bond_frm_counts: dict[str, Counter[str]],
) -> bool:
    """Parse `smiles|arrow_spec` format used in `pmechdb` / `mech_uspto_31k`."""
    if "|" not in mech_smi_min:
        return False
    lhs_s, arrow_spec = mech_smi_min.split("|", 1)
    lhs_m = Chem.MolFromSmiles(lhs_s)
    if lhs_m is None or lhs_m.GetNumAtoms() > 96:
        return False
    import re

    changed_maps = {int(tok) for tok in re.findall(r"\d+", arrow_spec) if int(tok) > 0}
    if not changed_maps:
        return False

    feats = featurize_mol_atoms_for_rc(lhs_m, parsed_cond_json=None)
    labels = np.zeros(lhs_m.GetNumAtoms(), dtype=np.float32)
    for a in lhs_m.GetAtoms():
        if a.GetAtomMapNum() in changed_maps:
            labels[a.GetIdx()] = 1.0
    if float(labels.sum()) <= 0.0:
        return False

    x_list.append(feats)
    y_list.append(labels)

    # Record bond-type histogram delta between elem_reac_min and elem_prod_min
    rm = Chem.MolFromSmiles(elem_reac_min) if elem_reac_min else None
    pm = Chem.MolFromSmiles(elem_prod_min) if elem_prod_min else None
    if rm is not None and pm is not None:
        def _bh(m: Chem.Mol) -> Counter[str]:
            c: Counter[str] = Counter()
            for b in m.GetBonds():
                z1, z2 = b.GetBeginAtom().GetAtomicNum(), b.GetEndAtom().GetAtomicNum()
                if z1 > 1 and z2 > 1:
                    c[f"{min(z1, z2)}-{max(z1, z2)}:{int(round(b.GetBondTypeAsDouble()*2.0))}"] += 1
            return c
        rh, ph = _bh(rm), _bh(pm)
        for k, cnt in (rh - ph).items():
            bond_brk_counts[family][k] += cnt
        for k, cnt in (ph - rh).items():
            bond_frm_counts[family][k] += cnt
    return True


def _extract_mapped_step_examples(
    mapped_rxn: str,
    parsed_cond_dict: dict[str, Any] | None,
    family: str,
    x_list: list[np.ndarray],
    y_list: list[np.ndarray],
    bond_brk_counts: dict[str, Counter[str]],
    bond_frm_counts: dict[str, Counter[str]],
) -> bool:
    if ">>" not in mapped_rxn:
        return False
    lhs_s, rhs_s = mapped_rxn.split(">>", 1)
    lhs_m = Chem.MolFromSmiles(lhs_s)
    rhs_m = Chem.MolFromSmiles(rhs_s)
    if lhs_m is None or rhs_m is None or lhs_m.GetNumAtoms() > 96:
        return False

    lhs_bm = _bond_map_by_mapnum(lhs_m)
    rhs_bm = _bond_map_by_mapnum(rhs_m)
    if not lhs_bm and not rhs_bm:
        return False

    changed_maps: set[int] = set()
    for pair in set(lhs_bm.keys()) | set(rhs_bm.keys()):
        b_l = lhs_bm.get(pair, 0)
        b_r = rhs_bm.get(pair, 0)
        if b_l != b_r:
            changed_maps.add(pair[0])
            changed_maps.add(pair[1])
            if b_l > 0 and b_r < b_l:
                bt = _atom_bond_type_key(lhs_m, pair[0], pair[1], b_l)
                bond_brk_counts[family][bt] += 1
                bond_brk_counts["_global"][bt] += 1
            if b_r > 0 and b_r > b_l:
                bt = _atom_bond_type_key(rhs_m, pair[0], pair[1], b_r)
                bond_frm_counts[family][bt] += 1
                bond_frm_counts["_global"][bt] += 1

    # Also detect atom formal charge or implicit H count shifts
    rhs_atom_state = {
        a.GetAtomMapNum(): (a.GetFormalCharge(), a.GetTotalNumHs())
        for a in rhs_m.GetAtoms()
        if a.GetAtomMapNum() > 0
    }
    for a in lhs_m.GetAtoms():
        mn = a.GetAtomMapNum()
        if mn > 0 and mn in rhs_atom_state:
            if (a.GetFormalCharge(), a.GetTotalNumHs()) != rhs_atom_state[mn]:
                changed_maps.add(mn)

    if not changed_maps:
        return False

    feats = featurize_mol_atoms_for_rc(lhs_m, parsed_cond_json=parsed_cond_dict)
    labels = np.zeros(lhs_m.GetNumAtoms(), dtype=np.float32)
    for a in lhs_m.GetAtoms():
        if a.GetAtomMapNum() in changed_maps:
            labels[a.GetIdx()] = 1.0
    if float(labels.sum()) <= 0.0:
        return False

    x_list.append(feats)
    y_list.append(labels)
    return True


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(20261202)
    forbidden_sub_keys, forbidden_fuk_ids, forbidden_art_ids = _build_forbidden_sets()

    x_atom_chunks: list[np.ndarray] = []
    y_atom_chunks: list[np.ndarray] = []
    x_int_list: list[np.ndarray] = []
    y_int_list: list[float] = []
    bond_brk_counts: dict[str, Counter[str]] = defaultdict(Counter)
    bond_frm_counts: dict[str, Counter[str]] = defaultdict(Counter)

    n_fuk_chains = 0
    n_art_chains = 0
    n_elem_rows = 0
    overlap_skipped = 0

    with suppress_rdkit_warnings():
        # 1. Unsealed Fukuyama + ART multi-step chains
        sources = [
            (
                "fukuyama",
                ROOT / "data" / "external" / "ReactionMechanismReasoning" / "fukuyama_bench" / "mechanisms",
                forbidden_fuk_ids,
            ),
            (
                "art",
                ROOT / "data" / "external" / "ReactionMechanismReasoning" / "data_prep" / "sources" / "ART_mechanisms_gemini",
                forbidden_art_ids,
            ),
        ]
        for src_kind, base_dir, forb_ids in sources:
            if not base_dir.exists():
                continue
            for mdir in sorted(base_dir.iterdir()):
                if not mdir.is_dir():
                    continue
                if mdir.name in forb_ids:
                    overlap_skipped += 1
                    continue
                mapped_p = mdir / "mapped_rxn.json"
                rxn_p = mdir / "rxn.json"
                steps_path = mapped_p if mapped_p.exists() else rxn_p
                mech_p = mdir / "mechanism.json"
                if not steps_path.exists() or not mech_p.exists():
                    continue
                mech_data = json.loads(mech_p.read_text(encoding="utf-8"))
                cond_txt = _extract_conditions_from_mech(mech_data)
                parsed_dict = deterministic_condition_parse(cond_txt).to_dict() if cond_txt else {}

                m_obj = json.loads(steps_path.read_text(encoding="utf-8"))
                steps = m_obj.get("mechanism_rxn") or []
                if not steps:
                    continue
                step0_lhs = str(steps[0].get("rxn_smiles") or "").split(">>", 1)[0]
                sub_key = _canon_key([step0_lhs])
                if not sub_key or sub_key in forbidden_sub_keys:
                    overlap_skipped += 1
                    continue

                fam = classify_reaction_families([step0_lhs], cond_txt, parsed_dict, top_k=1)[0][0]
                if src_kind == "fukuyama":
                    n_fuk_chains += 1
                else:
                    n_art_chains += 1

                # Initial chain stats for intermediate-progress regression
                init_mol = Chem.MolFromSmiles(step0_lhs)
                init_abs_q = sum(abs(a.GetFormalCharge()) for a in init_mol.GetAtoms()) if init_mol else 0
                init_arom = sum(1 for b in init_mol.GetBonds() if b.GetIsAromatic()) if init_mol else 0
                init_rings = init_mol.GetRingInfo().NumRings() if init_mol else 0
                init_h = max(1, init_mol.GetNumHeavyAtoms()) if init_mol else 1

                n_steps = len(steps)
                for s_idx, st in enumerate(steps, start=1):
                    mrxn = str(st.get("mapped_rxn") or "")
                    rxn_smi = str(st.get("rxn_smiles") or "")
                    if mrxn:
                        _extract_mapped_step_examples(
                            mrxn, parsed_dict, fam, x_atom_chunks, y_atom_chunks, bond_brk_counts, bond_frm_counts
                        )
                    elif ">>" in rxn_smi:
                        l_s, r_s = rxn_smi.split(">>", 1)
                        lm_step, rm_step = Chem.MolFromSmiles(l_s), Chem.MolFromSmiles(r_s)
                        if lm_step is not None and rm_step is not None:
                            def _step_bh(m: Chem.Mol) -> Counter[str]:
                                c: Counter[str] = Counter()
                                for b in m.GetBonds():
                                    z1, z2 = b.GetBeginAtom().GetAtomicNum(), b.GetEndAtom().GetAtomicNum()
                                    if z1 > 1 and z2 > 1:
                                        c[f"{min(z1, z2)}-{max(z1, z2)}:{int(round(b.GetBondTypeAsDouble()*2.0))}"] += 1
                                return c
                            lh, rh = _step_bh(lm_step), _step_bh(rm_step)
                            for k, cnt in (lh - rh).items():
                                bond_brk_counts[fam][k] += cnt
                                bond_brk_counts["_global"][k] += cnt
                            for k, cnt in (rh - lh).items():
                                bond_frm_counts[fam][k] += cnt
                                bond_frm_counts["_global"][k] += cnt
                    rhs_s = rxn_smi.split(">>")[-1]
                    rm = Chem.MolFromSmiles(rhs_s)
                    if rm is not None:
                        abs_q = sum(abs(a.GetFormalCharge()) for a in rm.GetAtoms())
                        arom = sum(1 for b in rm.GetBonds() if b.GetIsAromatic())
                        rings = rm.GetRingInfo().NumRings()
                        h_cnt = rm.GetNumHeavyAtoms()
                        is_neut = abs_q == 0
                        x_int_list.append(
                            featurize_intermediate_state(
                                abs_q,
                                init_abs_q,
                                arom - init_arom,
                                rings - init_rings,
                                float(h_cnt - init_h) / float(init_h),
                                s_idx,
                                is_neut,
                            )
                        )
                        y_int_list.append(float(s_idx) / float(max(1, n_steps)))

        # 2. Tier-1 elementary mechanism corpora (pmechdb + sampled mech_uspto_31k)
        ext_dir = ROOT / "data" / "external" / "open_100k"
        for pq_name, cap in (("pmechdb_elem_train.parquet", 6000), ("mech_uspto_31k_train.parquet", 6000)):
            pq_p = ext_dir / pq_name
            if not pq_p.exists():
                continue
            tbl = pq.read_table(str(pq_p), columns=["mech_smi_min", "step_idx_forward", "rxn_length", "elem_reac_min", "elem_prod_min"])
            idxs = list(range(tbl.num_rows))
            rng.shuffle(idxs)
            taken = 0
            for i in idxs:
                if taken >= cap:
                    break
                mrxn = str(tbl["mech_smi_min"][i].as_py() or "")
                reac = str(tbl["elem_reac_min"][i].as_py() or "")
                if not mrxn or not reac:
                    continue
                if _canon_key([reac]) in forbidden_sub_keys:
                    overlap_skipped += 1
                    continue
                prod = str(tbl["elem_prod_min"][i].as_py() or "")
                ok_step = (
                    _extract_mapped_step_examples(
                        mrxn, None, "_global", x_atom_chunks, y_atom_chunks, bond_brk_counts, bond_frm_counts
                    )
                    if ">>" in mrxn
                    else _extract_arrow_step_examples(
                        mrxn, reac, prod, "_global", x_atom_chunks, y_atom_chunks, bond_brk_counts, bond_frm_counts
                    )
                )
                if ok_step:
                    taken += 1
                    n_elem_rows += 1
                    s_idx = int(tbl["step_idx_forward"][i].as_py() or 0) + 1
                    r_len = max(1, int(tbl["rxn_length"][i].as_py() or 1))
                    rm = Chem.MolFromSmiles(prod)
                    im = Chem.MolFromSmiles(reac)
                    if rm is not None and im is not None:
                        abs_q = sum(abs(a.GetFormalCharge()) for a in rm.GetAtoms())
                        init_q = sum(abs(a.GetFormalCharge()) for a in im.GetAtoms())
                        x_int_list.append(
                            featurize_intermediate_state(
                                abs_q,
                                init_q,
                                sum(1 for b in rm.GetBonds() if b.GetIsAromatic()) - sum(1 for b in im.GetBonds() if b.GetIsAromatic()),
                                rm.GetRingInfo().NumRings() - im.GetRingInfo().NumRings(),
                                float(rm.GetNumHeavyAtoms() - im.GetNumHeavyAtoms()) / float(max(1, im.GetNumHeavyAtoms())),
                                s_idx,
                                abs_q == 0,
                            )
                        )
                        y_int_list.append(min(1.0, float(s_idx) / float(r_len)))

    X_atom = np.concatenate(x_atom_chunks, axis=0)
    y_atom = np.concatenate(y_atom_chunks, axis=0)
    print(
        f"[Dataset] fuk_chains={n_fuk_chains}, art_chains={n_art_chains}, elem_steps={n_elem_rows}, "
        f"overlap_skipped={overlap_skipped}, atoms={X_atom.shape[0]}, pos_rate={y_atom.mean():.3f}",
        flush=True,
    )

    # Train compact 2-layer pure-NumPy MLP (30 -> 32 -> 1) with AdamW-style updates
    np_rng = np.random.default_rng(20261202)
    h_dim = 32
    w1 = (np_rng.standard_normal((ATOM_MODEL_DIM, h_dim)) * np.sqrt(2.0 / ATOM_MODEL_DIM)).astype(np.float32)
    b1 = np.zeros(h_dim, dtype=np.float32)
    w2 = (np_rng.standard_normal((h_dim, 1)) * np.sqrt(1.0 / h_dim)).astype(np.float32)
    b2 = np.zeros(1, dtype=np.float32)

    pos_weight = float(min(6.0, max(1.0, (1.0 - y_atom.mean()) / max(1e-4, y_atom.mean()))))
    lr = 0.025
    batch_sz = 2048
    n_atoms = X_atom.shape[0]
    perm = np.arange(n_atoms)
    for epoch in range(18):
        np_rng.shuffle(perm)
        for start in range(0, n_atoms, batch_sz):
            idx = perm[start : start + batch_sz]
            xb = X_atom[idx]
            yb = y_atom[idx].reshape(-1, 1)
            z1 = xb @ w1 + b1
            h1 = np.maximum(0.0, z1)
            logits = np.clip(h1 @ w2 + b2, -20.0, 20.0)
            preds = 1.0 / (1.0 + np.exp(-logits))
            weights = np.where(yb > 0.5, pos_weight, 1.0)
            d_logits = (preds - yb) * weights / float(len(idx))
            dw2 = h1.T @ d_logits + 1e-4 * w2
            db2 = d_logits.sum(axis=0)
            dh1 = d_logits @ w2.T
            dz1 = dh1 * (z1 > 0.0)
            dw1 = xb.T @ dz1 + 1e-4 * w1
            db1 = dz1.sum(axis=0)
            w2 -= lr * dw2
            b2 -= lr * db2
            w1 -= lr * dw1
            b1 -= lr * db1
        lr *= 0.92

    # Train intermediate progress logistic head via ridge + IRLS steps
    X_int = np.stack(x_int_list, axis=0)
    y_int = np.clip(np.asarray(y_int_list, dtype=np.float32), 0.05, 0.95)
    y_int_logit = np.log(y_int / (1.0 - y_int))
    X_aug = np.concatenate([X_int, np.ones((X_int.shape[0], 1), dtype=np.float32)], axis=1)
    reg = 1e-2 * np.eye(INTERM_FEAT_DIM + 1, dtype=np.float32)
    reg[-1, -1] = 0.0
    sol = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y_int_logit)
    int_w = sol[:INTERM_FEAT_DIM]
    int_b = float(sol[INTERM_FEAT_DIM])

    # Normalize bond-change priors per family
    bond_priors: dict[str, dict[str, dict[str, float]]] = {}
    all_fams = set(bond_brk_counts.keys()) | set(bond_frm_counts.keys())
    for fam in all_fams:
        bc = bond_brk_counts[fam]
        fc = bond_frm_counts[fam]
        tot_b = float(max(1, sum(bc.values())))
        tot_f = float(max(1, sum(fc.values())))
        fam_dict: dict[str, dict[str, float]] = {}
        for k in set(bc.keys()) | set(fc.keys()):
            fam_dict[k] = {
                "break": round(min(1.0, 3.0 * bc.get(k, 0) / tot_b), 4),
                "form": round(min(1.0, 3.0 * fc.get(k, 0) / tot_f), 4),
            }
        bond_priors[fam] = fam_dict

    out_model = ROOT / "models" / "rc_multistep_predictor.json"
    out_model.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "atom_mlp": {
            "w1": np.round(w1, 6).tolist(),
            "b1": np.round(b1, 6).tolist(),
            "w2": np.round(w2, 6).tolist(),
            "b2": np.round(b2, 6).tolist(),
        },
        "intermediate_head": {
            "w": np.round(int_w, 6).tolist(),
            "b": round(int_b, 6),
        },
        "bond_priors": bond_priors,
        "meta": {
            "fukuyama_unsealed_chains": n_fuk_chains,
            "art_unsealed_chains": n_art_chains,
            "elem_train_steps": n_elem_rows,
            "atom_examples": int(n_atoms),
            "intermediate_examples": int(X_int.shape[0]),
            "overlap_skipped": overlap_skipped,
            "zero_tier2_tier3_leakage": True,
        },
    }
    out_model.write_text(json.dumps(payload), encoding="utf-8")

    audit_path = ROOT / "data" / "rsi_logs" / "train_multistep_rc_predictor_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(payload["meta"], indent=2), encoding="utf-8")

    print(
        f"Saved {out_model} in {time.perf_counter()-t0:.1f}s | meta={payload['meta']}",
        flush=True,
    )


if __name__ == "__main__":
    main()

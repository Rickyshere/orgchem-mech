"""L4b v4: Selective Explicit-H + FiLM Condition-Conditioned Bond-Electron Flow & Value GNN.

Upgrades over v3:
  1. Selective Reactive Explicit-H Graph (`NODE_FEAT_DIM_V4 = 36`):
     Explicitly adds H nodes on heteroatoms (O-H, N-H, S-H, X-H), alpha-EWG carbons,
     and beta-leaving-group carbons so proton transfers, enolizations, and E2 eliminations
     have real H nodes in the ΔBE matrix.
  2. Structured 32-dim Condition Vector (`COND_DIM_V4 = 32`) injected into every GNN block
     via FiLM (Feature-wise Linear Modulation).
  3. Joint Policy (Bond-Break / Bond-Form ΔBE) + Value/Stop Heads (`v_progress`, `p_stop`)
     for AlphaZero-style neural-guided beam search.
  4. Alternating-Path 1/2/3-Arrow Concerted Decoder (covers proton transfer, SN2, pi-addition,
     E2 elimination, tetrahedral collapse, and 6-electron cyclic pericyclic shifts).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem

from .rdkit_utils import suppress_rdkit_warnings


ATOM_TYPES_V4 = (1, 6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14)  # 12 (incl. H=1) + 1 other = 13
NODE_FEAT_DIM_V4 = 36
COND_DIM_V4 = 32

_PAULING_EN = {
    1: 2.20, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98,
    14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16, 35: 2.96, 53: 2.66,
}


def build_reactive_explicit_h_mol(mol: Chem.Mol, max_total_atoms: int = 96) -> Chem.Mol:
    """Selectively add explicit H atoms ONLY on chemically reactive sites (heteroatoms,
    alpha-EWG carbons, beta-leaving-group carbons, carbocations/radicals).
    Preserves existing atom map numbers and avoids bloating graphs with inert alkyl H.
    """
    n_heavy = mol.GetNumAtoms()
    if n_heavy >= max_total_atoms:
        return mol

    ewg_c: set[int] = set()
    lg_atoms: set[int] = set()
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bo = float(b.GetBondTypeAsDouble())
        zu = mol.GetAtomWithIdx(u).GetAtomicNum()
        zv = mol.GetAtomWithIdx(v).GetAtomicNum()
        if not b.GetIsAromatic() and bo >= 1.9:
            if zu == 6 and zv in (7, 8, 16):
                ewg_c.add(u)
            elif zv == 6 and zu in (7, 8, 16):
                ewg_c.add(v)

    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        q = a.GetFormalCharge()
        if (z in (17, 35, 53) and a.GetDegree() == 1) or (z in (7, 8, 16) and q > 0):
            lg_atoms.add(a.GetIdx())

    # Atoms attached to a leaving group (alpha to LG)
    alpha_lg: set[int] = set()
    for lg_idx in lg_atoms:
        for nb in mol.GetAtomWithIdx(lg_idx).GetNeighbors():
            if nb.GetAtomicNum() == 6:
                alpha_lg.add(nb.GetIdx())

    reactive_h_hosts: list[int] = []
    for a in mol.GetAtoms():
        idx = a.GetIdx()
        z = a.GetAtomicNum()
        if z == 1:
            continue
        if a.GetNumImplicitHs() <= 0:
            continue
        if z in (5, 7, 8, 9, 13, 14, 15, 16, 17, 35, 53):
            reactive_h_hosts.append(idx)
        elif z == 6:
            nbs = [nb.GetIdx() for nb in a.GetNeighbors()]
            if (
                a.GetFormalCharge() != 0
                or any(nb in ewg_c for nb in nbs)
                or any(nb in alpha_lg for nb in nbs)
                or a.GetHybridization() == Chem.HybridizationType.SP
            ):
                reactive_h_hosts.append(idx)

    if not reactive_h_hosts:
        return mol

    # Cap added Hs so total atoms <= max_total_atoms
    budget = max(0, max_total_atoms - n_heavy)
    chosen: list[int] = []
    used = 0
    for idx in reactive_h_hosts:
        nh = mol.GetAtomWithIdx(idx).GetNumImplicitHs()
        if used + nh <= budget:
            chosen.append(idx)
            used += nh
    if not chosen:
        return mol
    try:
        return Chem.AddHs(mol, onlyOnAtoms=chosen, explicitOnly=False)
    except Exception:
        return mol


def infer_conditions_from_smiles(smi: str) -> str:
    """Infer physical-organic medium/reagent tags from explicit reactant SMILES when `conditions` is empty."""
    if not smi:
        return ""
    toks = {t.strip() for t in smi.split(".") if t.strip()}
    tags: list[str] = []
    low = smi.lower()
    if any(t in toks for t in ("[OH3+]", "[H+]", "Cl", "Br", "I")) or "[OH2+]" in smi or "OS(=O)(=O)O" in smi:
        tags.append("hcl")
    if any(t in toks for t in ("[OH-]", "C[O-]", "CC[O-]", "[H-]", "[NH2-]")):
        tags.append("naoh")
    if "CC(C)(C)[O-]" in toks:
        tags.append("t-buok")
    if any(t in toks for t in ("CCN(CC)CC", "c1ccncc1", "N")):
        tags.append("et3n")
    if "O" in toks:
        tags.append("h2o")
    if any(t in toks for t in ("CO", "CCO")):
        tags.append("meoh")
    if any(t in toks for t in ("BrBr", "ClCl", "II")):
        tags.append("br2")
    if "[BH4-]" in smi or "[AlH4-]" in smi:
        tags.append("nabh4")
    if "[C-]#N" in smi or "C#N" in toks:
        tags.append("kcn")
    if any(m in smi for m in ("[Al]", "Al(", "[B](", "B(", "[Fe]", "[Zn]", "[Ti]", "[Sn]")):
        tags.append("alcl3")
    if "OO" in smi or "O=O" in smi:
        tags.append("mcpba")
    if "O=S(Cl)Cl" in smi or "BrP(Br)Br" in smi or "O=P(Cl)(Cl)Cl" in smi:
        tags.append("socl2")
    if "CC(=O)O" in toks or "O=C(O)C" in toks:
        tags.append("acoh")
    if "cn(c)c=o" in low:
        tags.append("dmf")
    return " ".join(tags)


def encode_condition_vector(conditions_text: str = "", mol: Chem.Mol | None = None) -> np.ndarray:
    """Encode 32-dim structured physical-organic condition & environment vector (float32)."""
    vec = np.zeros(COND_DIM_V4, dtype=np.float32)
    low = (conditions_text or "").lower()
    if low.strip():
        vec[0] = 1.0  # has_condition_text

    # Acid / Base spectrum [1..7]
    if any(k in low for k in ("h2so4", "hcl", "hbr", "hi", "tsoh", "ptsa", "tfa", "h3o+", "h+", "浓硫酸", "盐酸", "酸性")):
        vec[1] = 1.0  # strong_acid
    if any(k in low for k in ("acoh", "ch3cooh", "nh4cl", "弱酸", "醋酸", "乙酸")):
        vec[2] = 1.0  # weak_acid
    if any(k in low for k in ("naoh", "koh", "lioh", "nah", "lda", "ch3ona", "naome", "naoet", "oh-", "强碱")):
        vec[3] = 1.0  # strong_base
    if any(k in low for k in ("t-buok", "tbuok", "kotbu", "dbu", "dipea", "大位阻")):
        vec[4] = 1.0  # bulky_base
    if any(k in low for k in ("et3n", "tea", "pyridine", "dmap", "k2co3", "nahco3", "弱碱", "吡啶", "三乙胺")):
        vec[5] = 1.0  # weak_base
    if any(k in low for k in ("alcl3", "bf3", "fecl3", "febr3", "zncl2", "ticl4", "sncl4", "路易斯酸")):
        vec[6] = 1.0  # lewis_acid

    # Solvent polarity & proticity [7..12]
    if any(k in low for k in ("h2o", "water", "水", "aq")):
        vec[7] = 1.0  # aqueous
    if any(k in low for k in ("meoh", "ch3oh", "etoh", "甲醇", "乙醇", "t-buoh", "醇")):
        vec[8] = 1.0  # alcoholic_protic
    if any(k in low for k in ("dmf", "dmso", "mecn", "ch3cn", "acetone", "丙酮", "乙腈")):
        vec[9] = 1.0  # polar_aprotic
    if any(k in low for k in ("thf", "et2o", "dioxane", "乙醚", "四氢呋喃")):
        vec[10] = 1.0  # ethereal
    if any(k in low for k in ("ch2cl2", "dcm", "chcl3", "ccl4", "toluene", "hexane", "苯", "二氯甲烷")):
        vec[11] = 1.0  # nonpolar_chlorinated

    # Energy / Thermal / Radical [12..16]
    if any(k in low for k in ("0 °c", "0℃", "-78", "低温", "冰浴")):
        vec[12] = 1.0  # cold
    if any(k in low for k in ("△", "加热", "heat", "reflux", "回流", "170", "100", "80")):
        vec[13] = 1.0  # heat
    if any(k in low for k in ("hν", "hv", "光照", "uv", "roor", "peroxide", "aibn", "过氧")):
        vec[14] = 1.0  # photo_or_radical

    # Reagent functional roles [15..25]
    if any(k in low for k in ("nabh4", "lialh4", "lah", "dibal", "bh3", "h2", "pd/c", "还原")):
        vec[15] = 1.0  # reductant
    if any(k in low for k in ("mcpba", "m-cpba", "h2o2", "kmno4", "cro3", "pcc", "o3", "氧化")):
        vec[16] = 1.0  # oxidant
    if any(k in low for k in ("br2", "cl2", "i2", "nbs", "溴", "氯")):
        vec[17] = 1.0  # halogen
    if any(k in low for k in ("socl2", "pbr3", "pocl3", "dcc", "edc", "脱水")):
        vec[18] = 1.0  # activating_dehydrating
    if any(k in low for k in ("hno3", "硝化", "混酸")):
        vec[19] = 1.0  # nitration
    if any(k in low for k in ("mgbr", "li", "grignard", "格氏", "rmg")):
        vec[20] = 1.0  # organometallic
    if any(k in low for k in ("kcn", "nacn", "cn-", "氰")):
        vec[21] = 1.0  # cyanide_nucleophile
    if any(k in low for k in ("ac2o", "accl", "cocl", "酰化")):
        vec[22] = 1.0  # acylating
    if any(k in low for k in ("mei", "ch3i", "etbr", "bnbr", "烷基化")):
        vec[23] = 1.0  # alkylating

    # Global molecular pool features [24..31]
    if mol is not None and mol.GetNumAtoms() > 0:
        n_pos = sum(1 for a in mol.GetAtoms() if a.GetFormalCharge() > 0)
        n_neg = sum(1 for a in mol.GetAtoms() if a.GetFormalCharge() < 0)
        net_q = sum(a.GetFormalCharge() for a in mol.GetAtoms())
        n_frags = len(Chem.GetMolFrags(mol))
        vec[24] = 1.0 if n_pos > 0 else 0.0
        vec[25] = 1.0 if n_neg > 0 else 0.0
        vec[26] = max(-2.0, min(2.0, float(net_q))) / 2.0
        vec[27] = min(5.0, float(n_frags)) / 5.0
        vec[28] = min(1.0, float(mol.GetNumHeavyAtoms()) / 50.0)
        vec[29] = 1.0 if any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()) else 0.0
        vec[30] = 1.0 if any(a.GetIsAromatic() for a in mol.GetAtoms()) else 0.0
        vec[31] = 1.0 if any(b.GetBondTypeAsDouble() >= 1.9 and not b.GetIsAromatic() for b in mol.GetBonds()) else 0.0

    return vec


def featurize_explicit_h_graph_v4(
    mol: Chem.Mol, conditions_text: str = ""
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build `(X [N, 36], adj_norm [N, N], adj_pi_norm [N, N], cond_vec [32])` float32."""
    n = mol.GetNumAtoms()
    x = np.zeros((n, NODE_FEAT_DIM_V4), dtype=np.float32)
    adj = np.eye(n, dtype=np.float32)
    adj_pi = np.zeros((n, n), dtype=np.float32)

    frags = Chem.GetMolFrags(mol)
    largest_frag = set(max(frags, key=len)) if frags else set(range(n))

    pi_atoms: set[int] = set()
    ewg_carbons: set[int] = set()
    lg_atoms: set[int] = set()
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bo = float(b.GetBondTypeAsDouble())
        adj[u, v] = bo
        adj[v, u] = bo
        if not b.GetIsAromatic() and bo >= 1.9:
            pi_atoms.add(u)
            pi_atoms.add(v)
            adj_pi[u, v] = bo - 1.0
            adj_pi[v, u] = bo - 1.0
            zu = mol.GetAtomWithIdx(u).GetAtomicNum()
            zv = mol.GetAtomWithIdx(v).GetAtomicNum()
            if zu == 6 and zv in (7, 8, 16):
                ewg_carbons.add(u)
            elif zv == 6 and zu in (7, 8, 16):
                ewg_carbons.add(v)

    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        q = a.GetFormalCharge()
        if (z in (17, 35, 53) and a.GetDegree() == 1) or (z in (7, 8, 16) and q > 0):
            lg_atoms.add(a.GetIdx())

    alpha_lg: set[int] = set()
    for lgi in lg_atoms:
        for nb in mol.GetAtomWithIdx(lgi).GetNeighbors():
            if nb.GetAtomicNum() == 6:
                alpha_lg.add(nb.GetIdx())

    for i, a in enumerate(mol.GetAtoms()):
        z = a.GetAtomicNum()
        if z in ATOM_TYPES_V4:
            x[i, ATOM_TYPES_V4.index(z)] = 1.0
        else:
            x[i, len(ATOM_TYPES_V4)] = 1.0  # idx 12

        q = float(a.GetFormalCharge())
        tot_h = int(a.GetTotalNumHs(includeNeighbors=True))
        x[i, 13] = max(-2.0, min(2.0, q)) / 2.0
        x[i, 14] = 1.0 if q > 0 else 0.0
        x[i, 15] = 1.0 if q < 0 else 0.0
        x[i, 16] = min(4.0, float(a.GetDegree())) / 4.0
        x[i, 17] = min(4.0, float(tot_h)) / 4.0
        hyb = str(a.GetHybridization())
        x[i, 18] = 1.0 if hyb == "SP" else 0.0
        x[i, 19] = 1.0 if hyb == "SP2" else 0.0
        x[i, 20] = 1.0 if hyb == "SP3" else 0.0
        x[i, 21] = 1.0 if a.GetIsAromatic() else 0.0
        x[i, 22] = 1.0 if a.IsInRing() else 0.0
        x[i, 23] = 1.0 if (a.IsInRing() and (a.IsInRingSize(3) or a.IsInRingSize(4))) else 0.0
        x[i, 24] = 1.0 if z in (7, 8, 16, 15, 9, 17, 35, 53) else 0.0

        has_lp = (z in (7, 8, 15, 16, 9, 17, 35, 53) and q <= 0) or (z == 6 and q < 0) or (z == 1 and q < 0)
        x[i, 25] = 1.0 if has_lp else 0.0
        x[i, 26] = 1.0 if i in ewg_carbons else 0.0
        x[i, 27] = 1.0 if i in pi_atoms else 0.0
        nbs = a.GetNeighbors()
        is_alpha_ewg = z == 6 and any(nb.GetIdx() in ewg_carbons for nb in nbs)
        x[i, 28] = 1.0 if is_alpha_ewg else 0.0
        x[i, 29] = 1.0 if i in lg_atoms else 0.0
        is_acidic_xh = (
            (z == 1 and any(nb.GetAtomicNum() in (7, 8, 16, 17, 35, 53) or nb.GetIdx() in ewg_carbons for nb in nbs))
            or (z in (7, 8, 16, 17, 35, 53) and tot_h > 0)
            or (is_alpha_ewg and tot_h > 0)
        )
        x[i, 30] = 1.0 if is_acidic_xh else 0.0
        x[i, 31] = (_PAULING_EN.get(z, 2.20) - 2.0) / 2.0
        x[i, 32] = 1.0 if i in largest_frag else 0.0
        x[i, 33] = 1.0 if z == 1 else 0.0
        is_beta_lg = z == 6 and any(nb.GetIdx() in alpha_lg for nb in nbs)
        x[i, 34] = 1.0 if is_beta_lg else 0.0
        is_allylic = z == 6 and any(nb.GetIsAromatic() or nb.GetIdx() in pi_atoms for nb in nbs)
        x[i, 35] = 1.0 if is_allylic else 0.0

    deg = np.sum(adj, axis=1)
    d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0).astype(np.float32)
    adj_norm = (adj * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]).astype(np.float32)

    deg_pi = np.sum(adj_pi, axis=1)
    d_pi_inv = np.where(deg_pi > 0, 1.0 / np.sqrt(np.maximum(deg_pi, 1e-8)), 0.0).astype(np.float32)
    adj_pi_norm = (adj_pi * d_pi_inv[:, None] * d_pi_inv[None, :]).astype(np.float32)

    cond_vec = encode_condition_vector(conditions_text, mol)
    return x, adj_norm, adj_pi_norm, cond_vec


_V4_SESSION: Any = None
_V4_LOADED = False


def reload_l4b_v4_session() -> Any:
    global _V4_SESSION, _V4_LOADED
    _V4_SESSION = None
    _V4_LOADED = False
    return get_l4b_v4_session()


def get_l4b_v4_session() -> Any:
    """Lazy-load `models/l4b_v4_explicit_h.onnx` with ONNX Runtime (CUDA if available, else CPU)."""
    global _V4_SESSION, _V4_LOADED
    if _V4_LOADED:
        return _V4_SESSION
    _V4_LOADED = True
    model_path = Path(__file__).resolve().parents[3] / "models" / "l4b_v4_explicit_h.onnx"
    if not model_path.exists():
        return None
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        _V4_SESSION = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
    except Exception:
        _V4_SESSION = None
    return _V4_SESSION


def predict_v4_policy_and_value(
    mol_explicit_h: Chem.Mol, conditions_text: str = ""
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Run L4b v4 ONNX -> `(brk_p [N,N], frm_p [N,N], v_progress [0..1], p_stop [0..1])`."""
    sess = get_l4b_v4_session()
    if sess is None or mol_explicit_h.GetNumAtoms() < 2 or mol_explicit_h.GetNumAtoms() > 120:
        return None
    x, a_norm, a_pi, c_vec = featurize_explicit_h_graph_v4(mol_explicit_h, conditions_text)
    try:
        outs = sess.run(
            None,
            {
                "node_feats": x,
                "adj_norm": a_norm,
                "adj_pi_norm": a_pi,
                "cond_vec": c_vec,
            },
        )
        brk_l, frm_l, val_l = outs[0], outs[1], outs[2]
        brk_p = 1.0 / (1.0 + np.exp(-np.clip(brk_l, -20.0, 20.0)))
        frm_p = 1.0 / (1.0 + np.exp(-np.clip(frm_l, -20.0, 20.0)))
        val_p = 1.0 / (1.0 + np.exp(-np.clip(val_l.reshape(-1), -20.0, 20.0)))
        return brk_p, frm_p, float(val_p[0]), float(val_p[1])
    except Exception:
        return None


def _octet_and_stability_ok_v4(mol: Chem.Mol, init_mol: Chem.Mol) -> bool:
    init_unstab_c_neg = sum(
        1 for a in init_mol.GetAtoms() if a.GetAtomicNum() == 6 and a.GetFormalCharge() < 0
    )
    new_unstab_c_neg = 0
    for a in mol.GetAtoms():
        if a.GetNumRadicalElectrons() != 0:
            return False
        z = a.GetAtomicNum()
        if z == 1 and a.GetTotalValence() > 1:
            return False
        if z == 6 and a.GetTotalValence() > 4:
            return False
        if z == 7 and a.GetTotalValence() > 4:
            return False
        if z == 8 and a.GetTotalValence() > 3:
            return False
        if z == 9 and a.GetTotalValence() > 1:
            return False
        if z == 6 and a.GetFormalCharge() < 0:
            is_stab = (
                a.GetHybridization() in (Chem.HybridizationType.SP, Chem.HybridizationType.SP2)
                or a.GetIsAromatic()
                or any(
                    nb.GetAtomicNum() in (7, 8, 15, 16)
                    or nb.GetIsAromatic()
                    or any(
                        b.GetBondTypeAsDouble() >= 1.9 and b.GetOtherAtom(nb).GetAtomicNum() in (7, 8, 16)
                        for b in nb.GetBonds()
                    )
                    for nb in a.GetNeighbors()
                )
            )
            if not is_stab:
                new_unstab_c_neg += 1
    return new_unstab_c_neg <= init_unstab_c_neg


def propose_gnn_v4_alternating_steps(
    frag_smiles_list: list[str],
    conditions_text: str = "",
    *,
    max_proposals: int = 6,
    cached_preds: tuple[Chem.Mol, np.ndarray, np.ndarray, float, float] | None = None,
) -> list[dict[str, Any]]:
    """Decode 1-arrow, 2-arrow (incl. explicit-H proton transfer, SN2, pi-add), and
    3-arrow concerted (E2 elimination, 6-electron cyclic pericyclic) elementary steps
    directly from L4b v4's Explicit-H ΔBE matrices with strict electron conservation.
    """
    if not frag_smiles_list:
        return []

    with suppress_rdkit_warnings():
        if cached_preds is not None:
            mol_h, brk_p, frm_p, _, _ = cached_preds
        else:
            base_m = Chem.MolFromSmiles(".".join(frag_smiles_list))
            if base_m is None or base_m.GetNumAtoms() < 2 or base_m.GetNumAtoms() > 85:
                return []
            mol_h = build_reactive_explicit_h_mol(base_m, max_total_atoms=96)
            preds = predict_v4_policy_and_value(mol_h, conditions_text)
            if preds is None:
                return []
            brk_p, frm_p, _, _ = preds

        n = mol_h.GetNumAtoms()
        init_net_q = sum(a.GetFormalCharge() for a in mol_h.GetAtoms())

        existing: dict[tuple[int, int], float] = {}
        for b in mol_h.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            existing[(min(u, v), max(u, v))] = float(b.GetBondTypeAsDouble())

        top_breaks: list[tuple[float, int, int]] = []
        top_forms: list[tuple[float, int, int]] = []
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in existing and brk_p[i, j] >= 0.25:
                    top_breaks.append((float(brk_p[i, j]), i, j))
                if frm_p[i, j] >= 0.25 and existing.get((i, j), 0.0) < 3.0:
                    top_forms.append((float(frm_p[i, j]), i, j))

        top_breaks.sort(reverse=True)
        top_forms.sort(reverse=True)

        in_frags = {
            Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False, canonical=True)
            for s in frag_smiles_list
            if Chem.MolFromSmiles(s) is not None
        }
        in_all_canon = ".".join(sorted(in_frags))
        seen_smi: set[str] = set()
        proposals: list[dict[str, Any]] = []

        def _try_apply(
            breaks: list[tuple[int, int]],
            forms: list[tuple[int, int]],
            charge_deltas: dict[int, int],
            prob: float,
            label: str,
        ) -> None:
            rw = Chem.RWMol(mol_h)
            touched: set[int] = set(charge_deltas.keys())
            for u, v in breaks:
                touched.add(u)
                touched.add(v)
            for u, v in forms:
                touched.add(u)
                touched.add(v)
            for idx in touched:
                a = rw.GetAtomWithIdx(idx)
                a.SetNumExplicitHs(int(a.GetNumImplicitHs() + a.GetNumExplicitHs()))
                a.SetNoImplicit(True)

            for u, v in breaks:
                b = rw.GetBondBetweenAtoms(u, v)
                if b is None:
                    return
                bt = b.GetBondType()
                if bt == Chem.BondType.TRIPLE:
                    b.SetBondType(Chem.BondType.DOUBLE)
                elif bt == Chem.BondType.DOUBLE:
                    b.SetBondType(Chem.BondType.SINGLE)
                else:
                    rw.RemoveBond(u, v)
            for u, v in forms:
                b = rw.GetBondBetweenAtoms(u, v)
                if b is None:
                    rw.AddBond(u, v, Chem.BondType.SINGLE)
                elif b.GetBondType() == Chem.BondType.SINGLE:
                    b.SetBondType(Chem.BondType.DOUBLE)
                elif b.GetBondType() == Chem.BondType.DOUBLE:
                    b.SetBondType(Chem.BondType.TRIPLE)

            for idx, dq in charge_deltas.items():
                a = rw.GetAtomWithIdx(idx)
                new_q = a.GetFormalCharge() + dq
                if abs(new_q) > 2:
                    return
                a.SetFormalCharge(new_q)

            try:
                pm = rw.GetMol()
                Chem.SanitizeMol(pm)
                if not _octet_and_stability_ok_v4(pm, mol_h):
                    return
                if sum(a.GetFormalCharge() for a in pm.GetAtoms()) != init_net_q:
                    return
                # Remove newly neutralized explicit Hs back to canonical representation
                pm_clean = Chem.RemoveHs(pm)
                all_p = Chem.MolToSmiles(pm_clean, isomericSmiles=False, canonical=True)
                parts = [p for p in all_p.split(".") if p]
                all_p_sorted = ".".join(sorted(parts))
                if all_p_sorted == in_all_canon or all_p_sorted in seen_smi:
                    return
                changed = [p for p in parts if p not in in_frags]
                if not changed:
                    return
                major = max(
                    changed,
                    key=lambda s: Chem.MolFromSmiles(s).GetNumHeavyAtoms() if Chem.MolFromSmiles(s) else 0,
                )
                seen_smi.add(all_p_sorted)
                proposals.append(
                    {
                        "label": label,
                        "prob": round(prob, 4),
                        "major_product_smiles": major,
                        "all_product_smiles": all_p,
                    }
                )
            except Exception:
                return

        # Build fast adjacency lists for alternating path search
        frm_adj: dict[int, list[tuple[int, float]]] = {}
        for p, u, v in top_forms[:10]:
            frm_adj.setdefault(u, []).append((v, p))
            frm_adj.setdefault(v, []).append((u, p))
        brk_adj: dict[int, list[tuple[int, float]]] = {}
        for p, u, v in top_breaks[:10]:
            brk_adj.setdefault(u, []).append((v, p))
            brk_adj.setdefault(v, []).append((u, p))

        # 1. 2-arrow alternating path: form(a, b) -> break(b, c) (proton transfer, SN2, pi-add, collapse)
        for pf, a, b in top_forms[:8]:
            for u_end, pivot in ((a, b), (b, a)):
                for c, pb in brk_adj.get(pivot, []):
                    if c == u_end:
                        continue
                    p2 = 0.5 * (pf + pb)
                    _try_apply([(pivot, c)], [(u_end, pivot)], {u_end: +1, c: -1}, p2, f"v4_2arr_{u_end}_{pivot}_{c}")
                    _try_apply([(pivot, c)], [(u_end, pivot)], {u_end: -1, c: +1}, p2, f"v4_2arr_r_{c}_{pivot}_{u_end}")

                    # 2. 3-arrow linear concerted: form(u_end, pivot) -> break(pivot, c) -> form(c, d) -> break(d, e)
                    #    Covers E2 elimination (B: -> H - C -> C - X) and proton-coupled collapses!
                    for d, pf2 in frm_adj.get(c, []):
                        if d in (u_end, pivot, c):
                            continue
                        for e, pb2 in brk_adj.get(d, []):
                            if e in (u_end, pivot, c, d):
                                continue
                            p3 = 0.25 * (pf + pb + pf2 + pb2)
                            _try_apply(
                                [(pivot, c), (d, e)],
                                [(u_end, pivot), (c, d)],
                                {u_end: +1, e: -1},
                                p3,
                                f"v4_3arr_e2_{u_end}_{pivot}_{c}_{d}_{e}",
                            )
                            # 3. 3-arrow cyclic 6-electron concerted (Diels-Alder / Claisen / Cope):
                            #    form(e, f_end) -> break(f_end, u_end)
                            for f_end, pf3 in frm_adj.get(e, []):
                                if f_end in (u_end, pivot, c, d, e):
                                    continue
                                for g_end, pb3 in brk_adj.get(f_end, []):
                                    if g_end == u_end:
                                        pc = (pf + pb + pf2 + pb2 + pf3 + pb3) / 6.0
                                        _try_apply(
                                            [(pivot, c), (d, e), (f_end, u_end)],
                                            [(u_end, pivot), (c, d), (e, f_end)],
                                            {},
                                            pc,
                                            f"v4_pericyclic6_{u_end}_{pivot}_{c}_{d}_{e}_{f_end}",
                                        )

        # 4. 1-arrow Lewis capture / heterolytic dissociation
        for p, i, j in top_forms[:5]:
            _try_apply([], [(i, j)], {i: +1, j: -1}, p * 0.90, f"v4_1arr_f_{i}_{j}")
            _try_apply([], [(i, j)], {i: -1, j: +1}, p * 0.90, f"v4_1arr_fr_{j}_{i}")
        for p, i, j in top_breaks[:5]:
            _try_apply([(i, j)], [], {i: +1, j: -1}, p * 0.88, f"v4_1arr_b_{i}_{j}")
            _try_apply([(i, j)], [], {i: -1, j: +1}, p * 0.88, f"v4_1arr_br_{j}_{i}")

        proposals.sort(key=lambda d: d["prob"], reverse=True)
        return proposals[:max_proposals]

"""L2: Bottom-Up Polar Elementary Multi-Step Beam Search Engine.

Uses `polar_elementary_engine.generate_polar_elementary_candidates` as a
first-principles elementary electron-flow transition kernel to search 1–8 step
reaction pathways without macro SMARTS templates.

Pruning & ranking follow physical-organic thermodynamics and kinetics:
  - Step kinetic/thermodynamic score (ΔpKa, nucleofugality, Klopman-Salem)
  - Electrostatic charge neutralization (charged intermediates -> neutral closed-shell)
  - Aromaticity & strong-bond stabilization (rearomatization, C=O / C=N formation)
  - Entropic driving force from stable small-molecule expulsion (H2O, CO2, N2, HX, ROH, Ph3P=O)
  - Strict visited-state cycle prevention & latency budgeting (50–300 ms CPU)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import os
import time
from typing import Any

from rdkit import Chem

from .l4_bond_flow_gnn import (
    compute_gnn_transition_prior,
    predict_bond_flow_matrices,
    propose_gnn_elementary_steps,
)
from .l4_explicit_h_gnn import (
    build_reactive_explicit_h_mol,
    get_l4b_v4_session,
    predict_v4_policy_and_value,
    propose_gnn_v4_alternating_steps,
)
from .l4_graph_transformer_v6 import (
    get_l4b_v6_session,
    predict_v6_all,
    propose_v6_directed_steps,
)
from .polar_elementary_engine import (
    ElementaryPolarCandidate,
    _largest_organic_frag,
    is_elementary_polar_input,
    run_polar_elementary_engine,
)


@dataclass(frozen=True)
class _EmptyCond:
    raw_conditions: str = ""
from .rdkit_utils import suppress_rdkit_warnings


_STABLE_EXPELLED_NEUTRALS = {
    "O",
    "O=C=O",
    "N#N",
    "CO",
    "CCO",
    "Cl",
    "Br",
    "I",
    "N",
    "O=P(c1ccccc1)(c1ccccc1)c1ccccc1",
    "O=C(NC1CCCCC1)NC1CCCCC1",
}

_TEXT_REAGENT_TO_SMILES: list[tuple[str, str]] = [
    ("nabh4", "[BH4-]"),
    ("lialh4", "[AlH4-]"),
    ("lah", "[AlH4-]"),
    ("nah", "[H-]"),
    ("naoh", "[OH-]"),
    ("koh", "[OH-]"),
    ("lioh", "[OH-]"),
    ("oh-", "[OH-]"),
    ("ch3ona", "C[O-]"),
    ("naome", "C[O-]"),
    ("meona", "C[O-]"),
    ("naoet", "CC[O-]"),
    ("etona", "CC[O-]"),
    ("t-buok", "CC(C)(C)[O-]"),
    ("tbuok", "CC(C)(C)[O-]"),
    ("kotbu", "CC(C)(C)[O-]"),
    ("k2co3", "[O-]C(=O)[O-]"),
    ("nahco3", "OC(=O)[O-]"),
    ("lda", "CC(C)[N-]C(C)C"),
    ("hcl", "[H+].[Cl-]"),
    ("hbr", "[H+].[Br-]"),
    ("hi", "[H+].[I-]"),
    ("h2so4", "[H+]"),
    ("tsoh", "[H+]"),
    ("ptsa", "[H+]"),
    ("tfa", "O=C(O)C(F)(F)F"),
    ("acoh", "CC(=O)O"),
    ("h+", "[H+]"),
    ("h3o+", "[OH3+]"),
    ("h2o", "O"),
    ("meoh", "CO"),
    ("ch3oh", "CO"),
    ("etoh", "CCO"),
    ("br2", "BrBr"),
    ("cl2", "ClCl"),
    ("i2", "II"),
    ("kcn", "[C-]#N"),
    ("nacn", "[C-]#N"),
    ("et3n", "CCN(CC)CC"),
    ("tea", "CCN(CC)CC"),
    ("dipea", "CCN(C(C)C)C(C)C"),
    ("pyridine", "c1ccncc1"),
    ("dmap", "CN(C)c1ccncc1"),
    ("nh3", "N"),
    ("mei", "CI"),
    ("ch3i", "CI"),
    ("ac2o", "CC(=O)OC(C)=O"),
    ("accl", "CC(=O)Cl"),
    ("socl2", "O=S(Cl)Cl"),
    ("pbr3", "BrP(Br)Br"),
    ("mcpba", "O=C(OO)c1cccc(Cl)c1"),
    ("m-cpba", "O=C(OO)c1cccc(Cl)c1"),
    ("nbs", "O=C1CCC(=O)N1Br"),
    ("ncs", "O=C1CCC(=O)N1Cl"),
    ("nis", "O=C1CCC(=O)N1I"),
    ("dbu", "C1CCC2=NCCCN2CC1"),
    ("mscl", "CS(=O)(=O)Cl"),
    ("tscl", "Cc1ccc(S(=O)(=O)Cl)cc1"),
    ("tf2o", "O=S(=O)(OS(=O)(=O)C(F)(F)F)C(F)(F)F"),
    ("pph3", "c1ccc(P(c2ccccc2)c2ccccc2)cc1"),
    ("dead", "CCOC(=O)N=NC(=O)OCC"),
    ("diad", "CC(C)OC(=O)N=NC(=O)OC(C)C"),
    ("dcc", "C1CCC(N=C=NC2CCCCC2)CC1"),
    ("tbaf", "[F-]"),
]


@dataclass
class BeamSearchPathway:
    """One bottom-up multi-step mechanistic pathway discovered by L2 Beam Search."""

    pathway_id: str
    reactant_smiles: str
    major_product_smiles: str
    all_product_smiles: str
    total_score: float
    depth: int
    steps: list[ElementaryPolarCandidate] = field(default_factory=list)
    is_closed_shell_neutral: bool = True
    aromaticity_gain: int = 0
    charge_neutralized: int = 0
    rationale_zh: str = ""
    bu_raw_score: float = 0.0
    bu_rank: int = -1
    l5_prob: float = 0.0
    l5_max_prob: float = 0.0
    l5_vote_frac: float = 0.0
    l5_rank: int = -1
    is_consensus: bool = False
    is_astar_unfolded: bool = False
    is_macro_only: bool = False
    jev_decision: str = ""
    jev_plausibility: float = 0.0
    jev_top_mechanisms: list[tuple[str, float]] = field(default_factory=list)
    jev_red_flags: list[str] = field(default_factory=list)
    macro_audit_flags: list[str] = field(default_factory=list)
    mech_plausibility_score: float = 0.0
    mech_plausibility_breakdown: dict[str, float] = field(default_factory=dict)
    routed_family: str = ""
    calibrated_prob: float = 0.0


def _canon(smi: str) -> str:
    try:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
    except Exception:
        pass
    return smi


def _mol_stats(frags: list[str]) -> tuple[int, int, int]:
    """Return `(total_abs_charge, total_aromatic_atoms, max_heavy_atoms)`."""
    abs_q = 0
    arom = 0
    max_h = 0
    for s in frags:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        for a in m.GetAtoms():
            abs_q += abs(a.GetFormalCharge())
            if a.GetIsAromatic():
                arom += 1
        h = m.GetNumHeavyAtoms()
        if h > max_h:
            max_h = h
    return abs_q, arom, max_h


def _heavy_skeleton_signature(mol: Chem.Mol) -> tuple[tuple[int, int], ...]:
    """Heavy-atom connectivity signature to distinguish real bond-making/breaking from pure H+ salts."""
    edges: list[tuple[int, int]] = []
    for b in mol.GetBonds():
        a1 = b.GetBeginAtom()
        a2 = b.GetEndAtom()
        if a1.GetAtomicNum() == 1 or a2.GetAtomicNum() == 1:
            continue
        z1, z2 = a1.GetAtomicNum(), a2.GetAtomicNum()
        bt = int(b.GetBondTypeAsDouble() * 2)
        edges.append((min(z1, z2) * 100 + max(z1, z2), bt))
    edges.sort()
    return tuple(edges)


def _is_closed_shell_octet_ok(smi: str) -> bool:
    """Return True if `smi` parses cleanly with 0 dummy atoms, 0 radicals, and valid 2nd-row octets."""
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None or m.GetNumAtoms() == 0:
        return False
    for a in m.GetAtoms():
        z = a.GetAtomicNum()
        if z == 0 or a.GetNumRadicalElectrons() != 0:
            return False
        val = int(a.GetTotalValence())
        if z == 6 and val > 4:
            return False
        if z == 7 and val > 4:
            return False
        if z == 8 and val > 3:
            return False
        if z == 9 and val > 2:
            return False
    return True


def _heavy_atom_subset_ok(init_frags: list[str], prod_smi: str) -> bool:
    """Return True if every heavy-atom element count in `prod_smi` <= reactant ensemble count."""
    rct_counts: Counter[int] = Counter()
    for s in init_frags:
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            continue
        for a in m.GetAtoms():
            if a.GetAtomicNum() > 1:
                rct_counts[a.GetAtomicNum()] += 1
    if not rct_counts:
        return True
    mp = Chem.MolFromSmiles(prod_smi) if prod_smi else None
    if mp is None:
        return False
    pc = Counter(a.GetAtomicNum() for a in mp.GetAtoms() if a.GetAtomicNum() > 1)
    return all(pc[z] <= rct_counts[z] for z in pc)


def compute_v6_terminal_scores(
    pathways: list[BeamSearchPathway],
    reagent_smiles_str: str = "",
) -> list[tuple[float, float]]:
    """Evaluate `l4b_v6` Graph Transformer terminal `(v_progress, p_stop)` scores with per-call SMILES cache."""
    if get_l4b_v6_session() is None:
        return [(0.5, 0.5)] * len(pathways)
    cache: dict[str, tuple[float, float]] = {}
    scores: list[tuple[float, float]] = []
    with suppress_rdkit_warnings():
        for bp in pathways:
            smi = bp.major_product_smiles
            if smi in cache:
                scores.append(cache[smi])
                continue
            vp, ps = 0.5, 0.5
            m = Chem.MolFromSmiles(smi) if smi else None
            if m is not None and 2 <= m.GetNumAtoms() <= 85:
                mh = build_reactive_explicit_h_mol(m, max_total_atoms=92)
                pr = predict_v6_all(mh, reagent_smiles_str)
                if pr is not None:
                    vp, ps = float(pr[4]), float(pr[5])
            cache[smi] = (vp, ps)
            scores.append((vp, ps))
    return scores


def _is_closed_shell_neutral(smi: str) -> bool:
    """Return True if `smi` is a net-neutral closed-shell molecule (allowing standard nitro/azide/N-oxide dipoles)."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return False
    net_q = 0
    for a in m.GetAtoms():
        if a.GetNumRadicalElectrons() != 0:
            return False
        q = a.GetFormalCharge()
        net_q += q
        if q != 0:
            z = a.GetAtomicNum()
            # Allow standard persistent resonance dipoles: nitro [N+](=O)[O-], azide [N-]=[N+]=N, N-oxide [n+][O-]
            if z == 7 and q == 1 and any(nb.GetAtomicNum() in (7, 8) for nb in a.GetNeighbors()):
                continue
            if z in (7, 8) and q == -1 and any(nb.GetAtomicNum() == 7 and nb.GetFormalCharge() == 1 for nb in a.GetNeighbors()):
                continue
            return False
    return net_q == 0


def _unstable_gem_intermediate_penalty(mol: Chem.Mol) -> float:
    """Penalize unstable tetrahedral intermediates (gem-halohydrin, gem-diol, chloro-hemiaminal) as final products."""
    pen = 0.0
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 6 and a.GetHybridization() == Chem.HybridizationType.SP3:
            nbs = a.GetNeighbors()
            n_oh = sum(1 for nb in nbs if nb.GetAtomicNum() == 8 and int(nb.GetTotalNumHs(includeNeighbors=True)) >= 1)
            n_on = sum(1 for nb in nbs if nb.GetAtomicNum() in (7, 8))
            n_hal = sum(1 for nb in nbs if nb.GetAtomicNum() in (17, 35, 53))
            if n_on >= 1 and n_hal >= 1:
                pen -= 2.8  # e.g. R-C(OH)(Cl)NHR -> collapses to amide + HCl
            elif n_oh >= 2:
                pen -= 2.2  # gem-diol hydrate -> collapses to carbonyl + H2O
    return pen


def _workup_neutralize_single_ion(smi: str) -> str | None:
    """Simulate mild aqueous workup neutralization of a singly-charged heteroatom conjugate acid/base.

    E.g. R-[NH2+]-R' -> R-NH-R', R-[OH+]-R' -> R-O-R', R-[O-] -> R-OH.
    Returns None if already neutral or multi-charged / carbon-centered ion.
    """
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    charged = [a for a in m.GetAtoms() if a.GetFormalCharge() != 0]
    if len(charged) != 1:
        return None
    a = charged[0]
    z = a.GetAtomicNum()
    q = a.GetFormalCharge()
    rw = Chem.RWMol(m)
    ra = rw.GetAtomWithIdx(a.GetIdx())
    if q == 1 and z in (7, 8, 16):
        cur_h = int(a.GetTotalNumHs(includeNeighbors=True))
        if cur_h < 1:
            return None
        ra.SetFormalCharge(0)
        ra.SetNumExplicitHs(cur_h - 1)
        ra.SetNoImplicit(True)
    elif q == -1 and z in (7, 8, 16):
        cur_h = int(a.GetTotalNumHs(includeNeighbors=True))
        ra.SetFormalCharge(0)
        ra.SetNumExplicitHs(cur_h + 1)
        ra.SetNoImplicit(True)
    else:
        return None
    try:
        pm = rw.GetMol()
        Chem.SanitizeMol(pm)
        return Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
    except Exception:
        return None


def _extract_initial_reagent_frags(reagent_smiles_str: str) -> list[str]:
    """Parse explicit SMILES tokens or common reagent keywords into elementary fragment SMILES."""
    frags: list[str] = []
    seen: set[str] = set()
    if not reagent_smiles_str:
        return frags

    from .llm_condition_parser import _NON_SMILES_PROSE_WORDS, is_already_pure_smiles_condition

    raw = reagent_smiles_str.strip()
    pure_smiles = is_already_pure_smiles_condition(raw)
    if pure_smiles:
        for tok in raw.split("."):
            t = tok.strip()
            if not t:
                continue
            m = Chem.MolFromSmiles(t)
            if m is not None:
                cs = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
                if cs not in seen:
                    seen.add(cs)
                    frags.append(cs)
    else:
        import re

        for tok in re.split(r"[\s,;，；、]+", raw):
            t = tok.strip().strip("()（）")
            if not t:
                continue
            if t.lower() in _NON_SMILES_PROSE_WORDS:
                continue
            # Avoid bare English/Roman letters like "I", "N", "O", "C" colliding with SMILES inside prose
            if t.isalpha() and t not in ("Cl", "Br", "CO", "CCO"):
                continue
            m = Chem.MolFromSmiles(t)
            if m is not None:
                cs = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
                if cs not in seen:
                    seen.add(cs)
                    frags.append(cs)

        low = raw.lower()
        for kw, smi in _TEXT_REAGENT_TO_SMILES:
            if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", low):
                for sub in smi.split("."):
                    cs = _canon(sub)
                    if cs and cs not in seen:
                        seen.add(cs)
                        frags.append(cs)

    # Strip spectator alkali counterions ([Na+], [K+], [Li+]) so alkoxides don't dead-end as covalent R-O-Na
    frags = [f for f in frags if f not in ("[Na+]", "[K+]", "[Li+]")]

    # Convert bare [H+] into chemically active proton donor: HBr/HCl/HI if halide present, else [OH3+]
    if "[H+]" in frags:
        frags = [f for f in frags if f != "[H+]"]
        paired = False
        for ion, hx in (("[Br-]", "Br"), ("[Cl-]", "Cl"), ("[I-]", "I")):
            if ion in frags:
                frags = [hx if f == ion else f for f in frags]
                paired = True
                break
        if not paired and "[OH3+]" not in frags:
            frags.append("[OH3+]")

    # Direction 4: Active Reaction Media Auto-Completion (ensure minimal proton-shuttle pair)
    fset = set(frags)
    low_raw = raw.lower()
    if ("[OH3+]" in fset or any(k in low_raw for k in ("h2so4", "tsoh", "ptsa", "h3o+", "酸性"))) and "O" not in fset:
        frags.append("O")
        fset.add("O")
    if "[OH-]" in fset and "O" not in fset:
        frags.append("O")
        fset.add("O")
    if "C[O-]" in fset and "CO" not in fset:
        frags.append("CO")
        fset.add("CO")
    if "CC[O-]" in fset and "CCO" not in fset:
        frags.append("CCO")
        fset.add("CCO")
    return frags


_PROTIC_SOLVENT_SMILES: frozenset[str] = frozenset({"O", "CO", "CCO", "CC(=O)O"})
_APROTIC_SOLVENT_SMILES: frozenset[str] = frozenset(
    {
        "ClCCl",
        "ClC(Cl)Cl",
        "ClC(Cl)(Cl)Cl",
        "Cc1ccccc1",
        "CCCCCC",
        "C1CCOC1",
        "CN(C)C=O",
        "CS(C)=O",
        "CC#N",
        "CCOCC",
        "CC(C)=O",
        "C1COCCO1",
        "CCOC(C)=O",
    }
)


def _bond_hist(mol: Chem.Mol) -> Counter[tuple[int, int, int]]:
    hist: Counter[tuple[int, int, int]] = Counter()
    for b in mol.GetBonds():
        z1 = b.GetBeginAtom().GetAtomicNum()
        z2 = b.GetEndAtom().GetAtomicNum()
        if z1 == 1 or z2 == 1:
            continue
        bo2 = int(round(b.GetBondTypeAsDouble() * 2.0))
        hist[(min(z1, z2), max(z1, z2), bo2)] += 1
    return hist


def _combined_bond_hist(smiles_list: list[str]) -> Counter[tuple[int, int, int]]:
    total: Counter[tuple[int, int, int]] = Counter()
    for s in smiles_list:
        m = Chem.MolFromSmiles(s) if s else None
        if m is not None:
            total.update(_bond_hist(m))
    return total


def _reaction_center_signature(
    init_sub_frags: list[str],
    cur_frags: list[str],
    history: list[ElementaryPolarCandidate],
    *,
    init_bond_hist: Counter[tuple[int, int, int]] | None = None,
    init_max_heavy: int | None = None,
) -> str:
    """Compute a fast site/bond-change signature to preserve reaction-center diversity in beam search."""
    first_step = history[0].step_type if history else "macro"
    major = _largest_organic_frag(".".join(cur_frags), set(init_sub_frags)) or (cur_frags[0] if cur_frags else "")
    m = Chem.MolFromSmiles(major) if major else None
    if m is None:
        return first_step
    if init_bond_hist is None:
        init_bond_hist = _combined_bond_hist(init_sub_frags)
    if init_max_heavy is None:
        init_max_heavy = max(
            (Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in init_sub_frags if Chem.MolFromSmiles(s) is not None),
            default=0,
        )
    prod_hist = _bond_hist(m)
    deltas: list[tuple[int, int, int, int]] = []
    for k in set(prod_hist.keys()) | set(init_bond_hist.keys()):
        d = prod_hist.get(k, 0) - init_bond_hist.get(k, 0)
        if d != 0:
            deltas.append((k[0], k[1], k[2], d))
    deltas.sort()
    h_bucket = (m.GetNumHeavyAtoms() - init_max_heavy) // 2
    delta_str = ",".join(f"{z1}-{z2}:{bo}:{d}" for z1, z2, bo, d in deltas[:6])
    return f"{first_step}|{delta_str}|hd:{h_bucket}"


def _select_beam_with_rc_quota(
    next_beam: list[tuple[float, str, list[str], list[ElementaryPolarCandidate], int, int]],
    beam_width: int,
    init_sub_frags: list[str],
    *,
    min_distinct_rc_frac: float = 0.5,
    init_bond_hist: Counter[tuple[int, int, int]] | None = None,
    init_max_heavy: int | None = None,
) -> list[tuple[float, str, list[str], list[ElementaryPolarCandidate], int, int]]:
    """Deduplicate frontier states by `cur_key` and reserve quota for distinct reaction centers."""
    if not next_beam or beam_width <= 0:
        return []
    best_by_key: dict[str, tuple[float, str, list[str], list[ElementaryPolarCandidate], int, int]] = {}
    for item in next_beam:
        cur_k = item[1]
        prev = best_by_key.get(cur_k)
        if prev is None or item[0] > prev[0]:
            best_by_key[cur_k] = item
    deduped = list(best_by_key.values())
    deduped.sort(key=lambda item: item[0], reverse=True)
    if len(deduped) <= beam_width and min_distinct_rc_frac <= 0.0:
        return deduped[:beam_width]

    if init_bond_hist is None:
        init_bond_hist = _combined_bond_hist(init_sub_frags)
    if init_max_heavy is None:
        init_max_heavy = max(
            (Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in init_sub_frags if Chem.MolFromSmiles(s) is not None),
            default=0,
        )

    groups: dict[str, list[tuple[float, str, list[str], list[ElementaryPolarCandidate], int, int]]] = {}
    for item in deduped:
        sig = _reaction_center_signature(
            init_sub_frags,
            item[2],
            item[3],
            init_bond_hist=init_bond_hist,
            init_max_heavy=init_max_heavy,
        )
        groups.setdefault(sig, []).append(item)

    ordered_groups = sorted(groups.values(), key=lambda g: g[0][0], reverse=True)
    quota = min(len(ordered_groups), max(2, int(beam_width * min_distinct_rc_frac))) if beam_width >= 2 else 1

    selected: list[tuple[float, str, list[str], list[ElementaryPolarCandidate], int, int]] = []
    chosen_keys: set[str] = set()
    for grp in ordered_groups[:quota]:
        rep = grp[0]
        selected.append(rep)
        chosen_keys.add(rep[1])

    for item in deduped:
        if len(selected) >= beam_width:
            break
        if item[1] not in chosen_keys:
            selected.append(item)
            chosen_keys.add(item[1])

    selected.sort(key=lambda item: item[0], reverse=True)
    return selected[:beam_width]


def _dedup_and_diversify_terminal(
    out: list[BeamSearchPathway],
    init_sub_frags: list[str],
    *,
    pool_limit: int = 14,
    rc_reserve: int = 3,
) -> list[BeamSearchPathway]:
    """Deduplicate identical products (preferring verified chains within 0.25) and reserve RC diversity."""
    if not out:
        return []
    by_prod: dict[str, BeamSearchPathway] = {}
    for bp in out:
        psmi = _canon(getattr(bp, "major_product_smiles", "") or "") or getattr(bp, "major_product_smiles", "")
        prev = by_prod.get(psmi)
        if prev is None:
            by_prod[psmi] = bp
            continue
        bp_macro = bool(getattr(bp, "is_macro_only", False))
        prev_macro = bool(getattr(prev, "is_macro_only", False))
        if prev_macro and not bp_macro and float(bp.total_score) >= float(prev.total_score) - 0.25:
            by_prod[psmi] = bp
        elif bp_macro and not prev_macro and float(prev.total_score) >= float(bp.total_score) - 0.25:
            continue
        elif float(bp.total_score) > float(prev.total_score):
            by_prod[psmi] = bp

    deduped = sorted(by_prod.values(), key=lambda p: float(p.total_score), reverse=True)
    if len(deduped) <= pool_limit or rc_reserve <= 0:
        return deduped

    init_bh = _combined_bond_hist(init_sub_frags)
    init_mh = max(
        (Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in init_sub_frags if Chem.MolFromSmiles(s) is not None),
        default=0,
    )
    sigs = [
        _reaction_center_signature(
            init_sub_frags,
            [getattr(bp, "major_product_smiles", "")],
            list(getattr(bp, "steps", []) or []),
            init_bond_hist=init_bh,
            init_max_heavy=init_mh,
        )
        for bp in deduped
    ]

    head = list(deduped[:pool_limit])
    head_sigs = set(sigs[:pool_limit])
    head_ids = {id(bp) for bp in head}

    tail_reps: list[BeamSearchPathway] = []
    for bp, sig in zip(deduped[pool_limit:], sigs[pool_limit:]):
        if sig not in head_sigs:
            tail_reps.append(bp)
            head_sigs.add(sig)
            if len(tail_reps) >= rc_reserve:
                break

    if not tail_reps:
        return deduped

    # Replace lowest-scoring duplicate-RC tail entries inside head[:pool_limit] so L6 sees diverse reaction centers
    sig_counts: Counter[str] = Counter(sigs[:pool_limit])
    replace_idxs: list[int] = []
    for idx in range(len(head) - 1, -1, -1):
        if sig_counts[sigs[idx]] > 1:
            replace_idxs.append(idx)
            sig_counts[sigs[idx]] -= 1
            if len(replace_idxs) >= len(tail_reps):
                break

    if replace_idxs:
        replaced_set = set(replace_idxs)
        kept_head = [bp for idx, bp in enumerate(head) if idx not in replaced_set] + tail_reps
        kept_ids = {id(bp) for bp in kept_head}
        rem_tail = [bp for bp in deduped if id(bp) not in kept_ids]
        return kept_head + rem_tail
    return deduped


def _l5_tautomer_family_key(smi: str) -> str:
    """Return a stable, CPU-only family key for keto/enol-like L5 duplicates."""
    if not smi:
        return ""
    try:
        from rdkit.Chem.MolStandardize import rdMolStandardize

        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            enum = rdMolStandardize.TautomerEnumerator()
            return Chem.MolToSmiles(enum.Canonicalize(mol), isomericSmiles=False, canonical=True)
    except Exception:
        pass
    return _canon(smi)


def select_l5_admission_indices(
    l5_preds: list[dict[str, Any]],
    init_sub_frags: list[str],
    admit_k: int,
    *,
    max_per_reaction_center: int = 2,
    tautomer_backup_ratio: float = 0.75,
) -> list[int]:
    """Select diverse L5 rows before A* unfolding.

    The selector is intentionally proposal-only: it never marks a pathway as
    elementary and does not change the score of any candidate.  A first pass
    keeps one representative per (reaction-center, tautomer-family) pair; a
    second pass admits at most one close-scoring alternative from the same
    reaction center, then fills remaining slots by probability.  This keeps
    repeated L5 variants from crowding out distinct bond edits while allowing
    a genuinely competitive constitutional alternative to survive.
    """
    if admit_k <= 0 or not l5_preds:
        return []
    limit = min(int(admit_k), len(l5_preds))
    init = [_canon(s) for s in init_sub_frags if s]
    init_bh = _combined_bond_hist(init)
    init_mh = max(
        (Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in init if Chem.MolFromSmiles(s) is not None),
        default=0,
    )

    rows: list[tuple[int, float, str, str]] = []
    seen_products: set[str] = set()
    for idx, item in enumerate(l5_preds):
        smi = str(item.get("smiles") or "").strip()
        canon = _canon(smi) if smi else ""
        if not canon or canon in seen_products:
            continue
        seen_products.add(canon)
        try:
            prob = float(item.get("prob", 0.0) or 0.0)
            vote = float(item.get("vote_frac", 1.0) or 1.0)
        except (TypeError, ValueError):
            prob, vote = 0.0, 1.0
        rank_score = max(0.0, prob) * max(0.25, min(1.0, vote))
        rc_sig = _reaction_center_signature(
            init,
            [canon],
            [],
            init_bond_hist=init_bh,
            init_max_heavy=init_mh,
        )
        taut_sig = _l5_tautomer_family_key(canon)
        rows.append((idx, rank_score, rc_sig, taut_sig))

    if len(rows) <= limit:
        return [r[0] for r in sorted(rows, key=lambda r: (-r[1], r[0]))]

    rows.sort(key=lambda r: (-r[1], r[0]))
    chosen: list[tuple[int, float, str, str]] = []
    chosen_keys: set[tuple[str, str]] = set()
    rc_counts: Counter[str] = Counter()
    primary_by_rc: dict[str, tuple[int, float, str, str]] = {}

    # Never let a proposal-only diversity heuristic displace the model's
    # original top-ranked row.  This makes the diagnostic non-destructive for
    # clear-margin cases while still allowing it to fill the remaining slots.
    top_row = next((row for row in rows if row[0] == 0), None)
    if top_row is not None:
        chosen.append(top_row)
        chosen_keys.add((top_row[2], top_row[3]))
        rc_counts[top_row[2]] += 1
        primary_by_rc[top_row[2]] = top_row

    # Primary representatives: one per reaction-center/tautomer family.
    for row in rows:
        idx, score, rc_sig, taut_sig = row
        key = (rc_sig, taut_sig)
        if idx == 0 or key in chosen_keys or rc_counts[rc_sig] >= 1:
            continue
        chosen.append(row)
        chosen_keys.add(key)
        rc_counts[rc_sig] += 1
        primary_by_rc[rc_sig] = row
        if len(chosen) >= limit:
            return [r[0] for r in chosen]

    # Optional same-center backup, only when it is close to the primary.
    for row in rows:
        if len(chosen) >= limit:
            break
        idx, score, rc_sig, taut_sig = row
        key = (rc_sig, taut_sig)
        primary = primary_by_rc.get(rc_sig)
        if key in chosen_keys or primary is None or rc_counts[rc_sig] >= max_per_reaction_center:
            continue
        if score < float(primary[1]) * float(tautomer_backup_ratio):
            continue
        chosen.append(row)
        chosen_keys.add(key)
        rc_counts[rc_sig] += 1

    # Fill unused capacity by score, retaining deterministic original-rank order.
    for row in rows:
        if len(chosen) >= limit:
            break
        idx, _score, rc_sig, taut_sig = row
        key = (rc_sig, taut_sig)
        if key in chosen_keys:
            continue
        chosen.append(row)
        chosen_keys.add(key)

    return [r[0] for r in chosen[:limit]]


def _extract_role_aware_reagent_frags(
    reagent_smiles_str: str,
    parsed_cond_json: dict[str, Any] | None = None,
) -> dict[str, list[str]]:
    """Split reagents into 5 explicit chemical roles and build clean L2/L5/L6 fragment lists."""
    from .llm_condition_parser import _SPECTATOR_ION_SMILES

    roles: dict[str, list[str]] = {
        "active": [],
        "catalyst": [],
        "solvent": [],
        "workup": [],
        "spectator": [],
        "l2_frags": [],
    }

    def _add_unique(bucket: str, smi: str) -> None:
        cs = _canon(smi)
        if cs and cs not in roles[bucket]:
            roles[bucket].append(cs)

    is_anhydrous = False
    has_parsed_roles = False
    if isinstance(parsed_cond_json, dict) and parsed_cond_json:
        sw = parsed_cond_json.get("switches") if isinstance(parsed_cond_json.get("switches"), dict) else {}
        is_anhydrous = bool(sw.get("is_anhydrous", False))
        for tok in parsed_cond_json.get("spectator_ions") or []:
            _add_unique("spectator", str(tok))
        for k, target_role in (
            ("active_reagent_smiles", "active"),
            ("catalyst_smiles", "catalyst"),
            ("solvent_smiles", "solvent"),
            ("workup_smiles", "workup"),
        ):
            for tok in parsed_cond_json.get(k) or []:
                cs = _canon(str(tok))
                if not cs:
                    continue
                if cs in _SPECTATOR_ION_SMILES:
                    _add_unique("spectator", cs)
                elif target_role == "active" and cs in _APROTIC_SOLVENT_SMILES:
                    _add_unique("solvent", cs)
                else:
                    _add_unique(target_role, cs)
        has_parsed_roles = any(roles[r] for r in ("active", "catalyst", "solvent", "workup"))

    if not has_parsed_roles and reagent_smiles_str:
        for tok in _extract_initial_reagent_frags(reagent_smiles_str):
            cs = _canon(tok)
            if not cs:
                continue
            if cs in _SPECTATOR_ION_SMILES:
                _add_unique("spectator", cs)
            elif cs in _APROTIC_SOLVENT_SMILES:
                _add_unique("solvent", cs)
            else:
                _add_unique("active", cs)

    # Build L2 elementary reactant co-fragments: active + small catalysts + protic solvents (exclude aprotic & spectators)
    for s in roles["active"]:
        _add_unique("l2_frags", s)
    for s in roles["catalyst"]:
        m = Chem.MolFromSmiles(s)
        if m is not None and m.GetNumHeavyAtoms() <= 24:
            _add_unique("l2_frags", s)
    for s in roles["solvent"]:
        if s in _PROTIC_SOLVENT_SMILES:
            _add_unique("l2_frags", s)
    if not roles["l2_frags"] and not is_anhydrous:
        for s in roles["workup"]:
            _add_unique("l2_frags", s)

    # Ensure minimal proton-shuttle pair when ionic acid/base is present in l2_frags
    l2_set = set(roles["l2_frags"])
    if ("[OH3+]" in l2_set or "[OH-]" in l2_set) and "O" not in l2_set:
        _add_unique("l2_frags", "O")
    if "C[O-]" in l2_set and "CO" not in l2_set:
        _add_unique("l2_frags", "CO")
    if "CC[O-]" in l2_set and "CCO" not in l2_set:
        _add_unique("l2_frags", "CCO")
    return roles


def _count_substrate_reactive_centers(init_sub_frags: list[str]) -> int:
    count = 0
    for s in init_sub_frags:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        for a in m.GetAtoms():
            z = a.GetAtomicNum()
            if z in (7, 8, 9, 15, 16, 17, 35, 53) and not a.GetIsAromatic():
                count += 1
        for b in m.GetBonds():
            if not b.GetIsAromatic() and b.GetBondTypeAsDouble() >= 1.9:
                count += 1
    return count


def _compute_adaptive_beam_budget(
    init_sub_frags: list[str],
    parsed_cond_json: dict[str, Any] | None,
    base_beam_width: int,
    base_max_depth: int,
    base_expand: int,
    base_elapsed_ms: float,
) -> dict[str, Any]:
    """Scale beam width/depth/time and L5 admission based on substrate complexity & condition confidence."""
    max_heavy = max(
        (Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in init_sub_frags if Chem.MolFromSmiles(s) is not None),
        default=0,
    )
    n_steps_hint = 0
    cond_conf = 1.0
    has_cat = False
    if isinstance(parsed_cond_json, dict) and parsed_cond_json:
        n_steps_hint = len(parsed_cond_json.get("step_sequence") or [])
        try:
            cond_conf = float(parsed_cond_json.get("confidence", 1.0))
        except Exception:
            cond_conf = 1.0
        has_cat = bool(parsed_cond_json.get("catalyst_smiles"))
    n_reactive_fg = _count_substrate_reactive_centers(init_sub_frags)

    if max_heavy <= 14 and n_steps_hint <= 1 and cond_conf >= 0.80 and not has_cat and n_reactive_fg <= 2:
        return {
            "tier": "simple",
            "beam_width": min(base_beam_width, 6),
            "max_depth": min(base_max_depth, 5),
            "max_expand": min(base_expand, 6),
            "elapsed_ms": float(base_elapsed_ms) * 0.85,
            "l5_admit_k": 4,
            "astar_k": 4,
        }
    if max_heavy >= 22 or n_steps_hint >= 2 or cond_conf < 0.70 or (has_cat and n_reactive_fg >= 3):
        return {
            "tier": "complex",
            "beam_width": max(base_beam_width, 10),
            "max_depth": max(base_max_depth, 7),
            "max_expand": max(base_expand, 8),
            "elapsed_ms": min(max(float(base_elapsed_ms) * 1.55, 800.0), 1000.0),
            "l5_admit_k": 6,
            "astar_k": 5,
        }
    return {
        "tier": "standard",
        "beam_width": base_beam_width,
        "max_depth": base_max_depth,
        "max_expand": base_expand,
        "elapsed_ms": float(base_elapsed_ms),
        "l5_admit_k": 4,
        "astar_k": 4,
    }


def run_elementary_beam_search(
    frag_smiles_list: list[str],
    reagent_smiles_str: str = "",
    *,
    beam_width: int = 8,
    max_depth: int = 6,
    max_expand_per_state: int = 6,
    max_elapsed_ms: float = 550.0,
    max_results: int = 6,
    use_l4a_reranker: bool = True,
    use_l4b_gnn: bool = True,
    use_l4c_pathway_reranker: bool = True,
    use_l4c_dual_reranker: bool = True,
    use_l6_chem_jev: bool = True,
    admit_low_conf_macro: bool = False,
    use_l5_macro: bool = True,
    parsed_cond_json: dict[str, Any] | None = None,
    adaptive_beam: bool = True,
    polar_edit_model: str | None = None,
) -> list[BeamSearchPathway]:
    """Run bottom-up multi-step polar elementary Beam Search (L2).

    Parameters
    ----------
    frag_smiles_list:
        Canonical SMILES of input substrate fragment(s).
    reagent_smiles_str:
        Reagent SMILES or condition string (converted into explicit elementary fragments).
    beam_width:
        Number of top frontier states retained per depth level.
    max_depth:
        Maximum number of elementary electron-flow steps (typically 4–8).
    max_expand_per_state:
        Top elementary transitions expanded per frontier state.
    max_elapsed_ms:
        Hard wall-clock budget in milliseconds (pure CPU).
    """
    if use_l4b_gnn:
        get_l4b_v4_session()
    t0 = time.perf_counter()
    with suppress_rdkit_warnings():
        init_sub_frags = [_canon(s) for s in frag_smiles_list if Chem.MolFromSmiles(s) is not None]
        if not init_sub_frags:
            return []
        effective_reag_str = reagent_smiles_str
        if parsed_cond_json and isinstance(parsed_cond_json, dict):
            l5_reag = str(parsed_cond_json.get("l5_reagent_smiles") or "").strip()
            if l5_reag:
                effective_reag_str = l5_reag
        role_map = _extract_role_aware_reagent_frags(effective_reag_str, parsed_cond_json)
        reag_frags = role_map["l2_frags"]
        l5_solvent_str = ".".join(role_map["solvent"])

        is_complex_tier = False
        if adaptive_beam:
            budget = _compute_adaptive_beam_budget(
                init_sub_frags,
                parsed_cond_json,
                beam_width,
                max_depth,
                max_expand_per_state,
                max_elapsed_ms,
            )
            beam_width = int(budget["beam_width"])
            max_depth = int(budget["max_depth"])
            max_expand_per_state = int(budget["max_expand"])
            max_elapsed_ms = float(budget["elapsed_ms"])
            l5_admit_k = int(budget["l5_admit_k"])
            astar_k = int(budget["astar_k"])
            is_complex_tier = budget.get("tier") == "complex"
        else:
            l5_admit_k = 4
            astar_k = 4

        from .rc_multistep_predictor import predict_intermediate_progress
        from .reaction_center_constraints import (
            compute_reaction_center_priors,
            modulate_l4b_matrices_with_rc_prior,
            score_candidate_rc_alignment,
        )
        from .reaction_family_router import classify_reaction_families

        raw_cond_for_routing = str(
            (parsed_cond_json or {}).get("raw_conditions") if isinstance(parsed_cond_json, dict) else ""
        ).strip() or effective_reag_str
        family_weights = classify_reaction_families(
            init_sub_frags,
            raw_cond_for_routing,
            parsed_cond_json,
            top_k=3,
        )
        main_sub_mol = max(
            (m for s in init_sub_frags for m in [Chem.MolFromSmiles(s)] if m is not None),
            key=lambda m: m.GetNumHeavyAtoms(),
            default=None,
        )
        init_rc_priors = compute_reaction_center_priors(
            main_sub_mol,
            raw_cond_for_routing,
            parsed_cond_json,
            family_weights=family_weights,
        )
        init_sub_rings = sum(
            m.GetRingInfo().NumRings() for s in init_sub_frags for m in [Chem.MolFromSmiles(s)] if m is not None
        )
        init_sub_heavy_sum = max(
            1,
            sum(m.GetNumHeavyAtoms() for s in init_sub_frags for m in [Chem.MolFromSmiles(s)] if m is not None),
        )

        init_frags = list(init_sub_frags)
        for rf in reag_frags:
            if rf not in init_frags:
                init_frags.append(rf)

        init_frag_set = set(init_frags)
        init_abs_q, init_arom, init_max_heavy = _mol_stats(init_frags)
        init_bond_hist = _combined_bond_hist(init_sub_frags)
        init_sub_max_heavy = max(
            (Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in init_sub_frags if Chem.MolFromSmiles(s) is not None),
            default=0,
        )
        init_skeletons: set[tuple[tuple[int, int], ...]] = set()
        for s in init_sub_frags:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                init_skeletons.add(_heavy_skeleton_signature(m))

        init_key = ".".join(sorted(init_frags))
        rct_all_smi = ".".join(init_sub_frags)
        is_elem_input = (init_abs_q > 0) or is_elementary_polar_input(init_frags, effective_reag_str)

        # Beam element: (path_score, state_key, frags, history, abs_q, arom)
        beam: list[tuple[float, str, list[str], list[ElementaryPolarCandidate], int, int]] = [
            (0.0, init_key, init_frags, [], init_abs_q, init_arom)
        ]
        visited_best: dict[str, float] = {init_key: 0.0}
        terminal_by_prod: dict[str, BeamSearchPathway] = {}
        gnn_cache: dict[str, tuple[Any, Any, Any, float, float] | None] = {}

        for depth in range(1, max_depth + 1):
            if depth > 1 and (time.perf_counter() - t0) * 1000.0 > max_elapsed_ms:
                break
            next_beam: list[tuple[float, str, list[str], list[ElementaryPolarCandidate], int, int]] = []

            for cur_score, cur_key, cur_frags, history, cur_abs_q, cur_arom in beam:
                if depth > 1 and (time.perf_counter() - t0) * 1000.0 > max_elapsed_ms:
                    break

                # Expand current multiset using polar_elementary_engine (+ L4a neural reranker)
                cands = list(
                    run_polar_elementary_engine(
                        cur_frags, [], _EmptyCond(), use_l4a_reranker=use_l4a_reranker
                    )[: max_expand_per_state + 4]
                )

                # L4b Primary ΔBE Policy Backbone:
                #   - v5 (52.41M Explicit-H + FiLM Multi-Bond GNN, trained on full 90.7K multi-source corpus)
                #   - v6 (33.73M Edge-Biased Graph Transformer) is reserved for terminal-state Stop/Value scoring
                #     so inner beam expansion stays fast and reaches depth 4–6 without hitting time budget.
                state_mol = None
                state_v_prog = 0.5
                state_p_stop = 0.0
                if use_l4b_gnn and depth <= 5:
                    state_mol = Chem.MolFromSmiles(".".join(cur_frags))
                    if state_mol is not None and 2 <= state_mol.GetNumAtoms() <= 85:
                        v4_sess = get_l4b_v4_session()
                        if v4_sess is not None:
                            cache_k = f"{cur_key}||{(effective_reag_str or '').strip()}"
                            if cache_k in gnn_cache:
                                cached_v4 = gnn_cache[cache_k]
                            else:
                                mol_h = build_reactive_explicit_h_mol(state_mol, max_total_atoms=92)
                                v4_preds = predict_v4_policy_and_value(mol_h, effective_reag_str)
                                cached_v4 = (
                                    (mol_h, v4_preds[0], v4_preds[1], float(v4_preds[2]), float(v4_preds[3]))
                                    if v4_preds is not None
                                    else None
                                )
                                gnn_cache[cache_k] = cached_v4
                            if cached_v4 is not None:
                                mol_h, brk_p_ens, frm_p_ens, state_v_prog, state_p_stop = cached_v4
                                brk_p_mod, frm_p_mod = modulate_l4b_matrices_with_rc_prior(
                                    mol_h,
                                    brk_p_ens,
                                    frm_p_ens,
                                    conditions_text=raw_cond_for_routing,
                                    parsed_cond_json=parsed_cond_json,
                                    family_weights=family_weights,
                                    strength=0.26,
                                )

                                for c in cands:
                                    gnn_prior = compute_gnn_transition_prior(
                                        mol_h, brk_p_mod, frm_p_mod, c.all_product_smiles
                                    )
                                    c.score = round(c.score + 0.95 * gnn_prior + 0.35 * (state_v_prog - 0.5), 4)

                                existing_rhs = {
                                    ".".join(sorted(_canon(t) for t in c.all_product_smiles.split(".") if t.strip()))
                                    for c in cands
                                }
                                rct_joined = ".".join(cur_frags)

                                gnn_props = propose_gnn_v4_alternating_steps(
                                    cur_frags,
                                    effective_reag_str,
                                    max_proposals=6,
                                    cached_preds=(mol_h, brk_p_mod, frm_p_mod, state_v_prog, state_p_stop),
                                )
                                for gp in gnn_props:
                                    rhs_key = ".".join(
                                        sorted(_canon(t) for t in gp["all_product_smiles"].split(".") if t.strip())
                                    )
                                    if rhs_key in existing_rhs:
                                        continue
                                    existing_rhs.add(rhs_key)
                                    gp_score = round(6.15 + 3.30 * float(gp["prob"]), 4)
                                    cands.append(
                                        ElementaryPolarCandidate(
                                            step_type="l4b_v5_explicit_h",
                                            name_zh="L4b 显式氢图神经基元推演",
                                            name_en="L4b Explicit-H Bond-Flow GNN",
                                            reactant_smiles=rct_joined,
                                            major_product_smiles=gp["major_product_smiles"],
                                            all_product_smiles=gp["all_product_smiles"],
                                            score=gp_score,
                                            rationale_zh=f"L4b 显式氢图神经网络（5241万参数）预测断键/成键概率 {gp['prob']:.2f}（{gp['label']}），经严格电子守恒校验。",
                                        )
                                    )
                                cands.sort(key=lambda c: c.score, reverse=True)
                        else:
                            preds = predict_bond_flow_matrices(state_mol)
                            if preds is not None:
                                brk_p, frm_p = preds
                                for c in cands:
                                    gnn_prior = compute_gnn_transition_prior(
                                        state_mol, brk_p, frm_p, c.all_product_smiles
                                    )
                                    c.score = round(c.score + 0.85 * gnn_prior, 4)

                                existing_rhs = {
                                    ".".join(sorted(_canon(t) for t in c.all_product_smiles.split(".") if t.strip()))
                                    for c in cands
                                }
                                gnn_props = propose_gnn_elementary_steps(
                                    cur_frags,
                                    max_proposals=4,
                                    cached_preds=(state_mol, brk_p, frm_p),
                                )
                                rct_joined = ".".join(cur_frags)
                                for gp in gnn_props:
                                    rhs_key = ".".join(
                                        sorted(_canon(t) for t in gp["all_product_smiles"].split(".") if t.strip())
                                    )
                                    if rhs_key in existing_rhs:
                                        continue
                                    existing_rhs.add(rhs_key)
                                    gp_score = round(6.0 + 3.2 * float(gp["prob"]), 4)
                                    cands.append(
                                        ElementaryPolarCandidate(
                                            step_type="l4b_gnn_bond_flow",
                                            name_zh="L4b 键电子流 GNN 基元推演",
                                            name_en="L4b GNN Bond-Electron Flow",
                                            reactant_smiles=rct_joined,
                                            major_product_smiles=gp["major_product_smiles"],
                                            all_product_smiles=gp["all_product_smiles"],
                                            score=gp_score,
                                            rationale_zh=f"L4b 键电子流图神经网络预测断键/成键概率 {gp['prob']:.2f}（{gp['label']}），经异裂电荷守恒与八隅体校验。",
                                        )
                                    )
                                cands.sort(key=lambda c: c.score, reverse=True)

                if not cands:
                    continue

                prev_step_type = history[-1].step_type if history else ""
                for cand in cands[:max_expand_per_state]:
                    next_frags = [
                        _canon(tok)
                        for tok in cand.all_product_smiles.split(".")
                        if tok.strip() and Chem.MolFromSmiles(tok.strip()) is not None
                    ]
                    if not next_frags:
                        continue
                    next_key = ".".join(sorted(next_frags))
                    if next_key == cur_key or next_key == init_key:
                        continue

                    next_abs_q, next_arom, _ = _mol_stats(next_frags)
                    charge_gain = 1.15 * (cur_abs_q - next_abs_q)
                    arom_gain = 0.45 * (next_arom - cur_arom)

                    # Entropic / thermodynamic bonus for newly expelled stable small neutral molecules
                    cur_fset = set(cur_frags)
                    expelled_bonus = 0.0
                    for nf in next_frags:
                        if nf in _STABLE_EXPELLED_NEUTRALS and nf not in cur_fset:
                            expelled_bonus += 0.65

                    # Avoid unproductive consecutive proton-transfer loops
                    pt_loop_pen = -1.2 if (prev_step_type == "proton_transfer" and cand.step_type == "proton_transfer") else 0.0

                    # Normalize step score around ~8.5 baseline so cumulative path score reflects genuine thermodynamic progress
                    rc_prog_bonus = 0.0
                    major_preview = _largest_organic_frag(cand.all_product_smiles, init_frag_set)
                    if major_preview and major_preview not in init_frag_set:
                        pm_prev = Chem.MolFromSmiles(major_preview)
                        if pm_prev is not None:
                            prog_val = predict_intermediate_progress(
                                next_abs_q,
                                init_abs_q,
                                next_arom - init_arom,
                                pm_prev.GetRingInfo().NumRings() - init_sub_rings,
                                float(pm_prev.GetNumHeavyAtoms() - init_sub_heavy_sum) / float(init_sub_heavy_sum),
                                depth,
                                next_abs_q == 0,
                            )
                            rc_al = score_candidate_rc_alignment(init_sub_frags, major_preview, init_rc_priors)
                            rc_prog_bonus = 0.25 * (prog_val - 0.5) + 0.25 * (rc_al - 0.5)

                    step_delta = (cand.score - 7.8) * 0.55 + charge_gain + arom_gain + expelled_bonus + pt_loop_pen + rc_prog_bonus - 0.30
                    new_score = cur_score + step_delta

                    if next_key in visited_best and visited_best[next_key] >= new_score - 1e-4:
                        continue
                    visited_best[next_key] = new_score

                    new_history = history + [cand]
                    next_beam.append((new_score, next_key, next_frags, new_history, next_abs_q, next_arom))

                    # Check if this state yields a valid transformed major product
                    major = _largest_organic_frag(cand.all_product_smiles, init_frag_set)
                    if not major or major in init_frag_set:
                        continue
                    major_mol = Chem.MolFromSmiles(major)
                    if major_mol is None:
                        continue

                    # Depth-1 elementary polar terminal: preserve direct elementary step outcomes
                    # (including ionic intermediates & proton transfers) when input is an elementary pair.
                    # Give neutral closed-shell products a clear thermodynamic preference over unfinished charged intermediates.
                    if depth == 1 and is_elem_input:
                        is_neut_d1 = _is_closed_shell_neutral(major)
                        elem_score = cand.score * 0.85 + (0.75 if is_neut_d1 else -0.35)
                        prev_term = terminal_by_prod.get(major)
                        if prev_term is None or elem_score > prev_term.total_score:
                            terminal_by_prod[major] = BeamSearchPathway(
                                pathway_id=f"l2_beam_1step_elem_{len(terminal_by_prod) + 1}",
                                reactant_smiles=rct_all_smi,
                                major_product_smiles=major,
                                all_product_smiles=cand.all_product_smiles,
                                total_score=round(elem_score, 4),
                                depth=1,
                                steps=new_history,
                                is_closed_shell_neutral=is_neut_d1,
                                aromaticity_gain=next_arom - init_arom,
                                charge_neutralized=max(0, init_abs_q - next_abs_q),
                                rationale_zh=f"L2+L4 极性基元单步推演：{cand.name_zh}。",
                            )

                    if major_mol.GetNumHeavyAtoms() < max(2, init_max_heavy // 3):
                        continue

                    is_neutral = _is_closed_shell_neutral(major)
                    term_smi = major
                    term_mol = major_mol
                    workup_pen = 0.0
                    if not is_neutral:
                        neut = _workup_neutralize_single_ion(major)
                        if neut is not None and neut not in init_frag_set:
                            nm = Chem.MolFromSmiles(neut)
                            if nm is not None and _is_closed_shell_neutral(neut):
                                term_smi = neut
                                term_mol = nm
                                is_neutral = True
                                workup_pen = -0.20

                    skel_changed = _heavy_skeleton_signature(term_mol) not in init_skeletons

                    # Accept neutral closed-shell transformed products (with bond-skeleton change)
                    if is_neutral and skel_changed:
                        # Average step quality + net thermodynamic progress + neutral termination bonus
                        avg_step = sum(s.score for s in new_history) / len(new_history)
                        net_charge_neutralized = max(0, init_abs_q - next_abs_q)
                        net_arom_gain = next_arom - init_arom
                        gem_pen = _unstable_gem_intermediate_penalty(term_mol)
                        term_score = (
                            0.65 * avg_step
                            + 0.35 * max(-2.0, min(6.0, new_score))
                            + 1.10  # closed-shell neutral product bonus
                            + 0.35 * max(0, net_arom_gain)
                            + gem_pen
                            + workup_pen
                            - 0.12 * (depth - 1)
                        )
                        prev_term = terminal_by_prod.get(term_smi)
                        if prev_term is None or term_score > prev_term.total_score:
                            step_names = " → ".join(s.name_zh for s in new_history)
                            if workup_pen < 0:
                                step_names += " → 后处理质子中和"
                            terminal_by_prod[term_smi] = BeamSearchPathway(
                                pathway_id=f"l2_beam_{depth}step_{len(terminal_by_prod) + 1}",
                                reactant_smiles=rct_all_smi,
                                major_product_smiles=term_smi,
                                all_product_smiles=cand.all_product_smiles,
                                total_score=round(term_score, 4),
                                depth=depth,
                                steps=new_history,
                                is_closed_shell_neutral=True,
                                aromaticity_gain=net_arom_gain,
                                charge_neutralized=net_charge_neutralized,
                                rationale_zh=f"L2 极性基元 {depth} 步束搜索自底向上推导：{step_names}。",
                            )

            if not next_beam:
                break
            beam = _select_beam_with_rc_quota(
                next_beam,
                beam_width,
                init_sub_frags,
                init_bond_hist=init_bond_hist,
                init_max_heavy=init_sub_max_heavy,
            )

    out = list(terminal_by_prod.values())
    out.sort(key=lambda p: p.total_score, reverse=True)

    # L4c Pathway-Level Listwise Reranker on Top-10 bottom-up candidates (pure-NumPy, < 2ms)
    if use_l4c_pathway_reranker and len(out) >= 2:
        from .l4_pathway_reranker import extract_pathway_group_features, get_l4c_pathway_reranker

        l4c = get_l4c_pathway_reranker()
        if l4c is not None and l4c.blend_alpha > 0.0:
            pool = out[:10]
            try:
                feats = extract_pathway_group_features(pool, init_frags, v6_scores=None)
                nn_sc = l4c.score_batch(feats)
                for bp, ns in zip(pool, nn_sc):
                    bp.total_score = round(float(bp.total_score) + l4c.blend_alpha * float(ns), 4)
                pool.sort(key=lambda p: p.total_score, reverse=True)
                out = pool + out[10:]
            except Exception:
                pass

    for idx_bu, bp in enumerate(out):
        bp.bu_raw_score = float(bp.total_score)
        bp.bu_rank = idx_bu

    # L5 Dual-Track Fusion: 149M Macro Reaction Transformer + A* Elementary Unfolding + MechGate
    dual_reranker = None
    if use_l4c_dual_reranker:
        from .l4_pathway_reranker import get_l4c_dual_track_reranker

        dual_reranker = get_l4c_dual_track_reranker()
    jev_active = False
    if use_l6_chem_jev:
        from .l6_chem_jev_lite import get_l6_chem_jev_lite

        jev_active = get_l6_chem_jev_lite() is not None
    min_macro_prob = 0.15 if (admit_low_conf_macro or dual_reranker is not None or jev_active) else 0.45

    l5_top_prob = 0.0
    if use_l5_macro:
        try:
            from .l5_macro_transformer import get_l5_macro_predictor, predict_macro_products_beam

            if get_l5_macro_predictor() is not None:
                l5_rct_smi = ".".join(sorted(init_sub_frags))
                l5_tta_views = max(1, int(os.environ.get("ORGCHEM_L5_TTA_VIEWS", "4")))
                l5_beam_sz = max(5, int(os.environ.get("ORGCHEM_L5_BEAM_SIZE", "8")))
                l5_lp = float(os.environ.get("ORGCHEM_L5_LENGTH_PENALTY", "0.6"))
                l5_preds = predict_macro_products_beam(
                    l5_rct_smi,
                    effective_reag_str,
                    beam_size=max(l5_beam_sz, l5_admit_k),
                    max_new_tokens=112,
                    length_penalty=l5_lp,
                    tta_views=l5_tta_views,
                    include_merged_reagent_view=True,
                    return_rich=True,
                    solvent_smiles=l5_solvent_str,
                )
                if l5_preds:
                    l5_top_prob = float(l5_preds[0]["prob"])
                    if l5_top_prob < 0.50:
                        l5_admit_k = min(len(l5_preds), max(l5_admit_k, 6))
                l5_admit_indices = list(range(min(l5_admit_k, len(l5_preds))))
                if os.environ.get("ORGCHEM_L5_RC_MMR", "0").strip().lower() in {"1", "true", "on"}:
                    l5_admit_indices = select_l5_admission_indices(
                        l5_preds,
                        init_sub_frags,
                        l5_admit_k,
                    )
                by_prod = {bp.major_product_smiles: bp for bp in out}
                top_bu_score = float(out[0].total_score) if out else 9.0
                init_net_q = 0
                for s in init_sub_frags:
                    ms = Chem.MolFromSmiles(s)
                    if ms is not None:
                        init_net_q += sum(a.GetFormalCharge() for a in ms.GetAtoms())

                for admit_pos, rank_i in enumerate(l5_admit_indices):
                    pred_item = l5_preds[rank_i]
                    p_smi = str(pred_item["smiles"])
                    p_prob = float(pred_item["prob"])
                    p_max_prob = float(pred_item.get("max_prob", p_prob))
                    p_vote_frac = float(pred_item.get("vote_frac", 1.0))
                    if not p_smi or p_smi in init_frag_set:
                        continue
                    pm = Chem.MolFromSmiles(p_smi)
                    if pm is None or pm.GetNumHeavyAtoms() < 2:
                        continue

                    if p_smi in by_prod:
                        # Case 1 (Consensus Hit): both bottom-up L2+L4b GNN AND L5 149M Transformer agree!
                        bp_hit = by_prod[p_smi]
                        bp_hit.l5_prob = p_prob
                        bp_hit.l5_max_prob = p_max_prob
                        bp_hit.l5_vote_frac = p_vote_frac
                        bp_hit.l5_rank = rank_i
                        bp_hit.is_consensus = True
                        bp_hit.total_score = round(
                            bp_hit.total_score + 2.2 + 2.2 * p_prob - 0.30 * rank_i, 4
                        )
                        if "L5" not in bp_hit.rationale_zh:
                            bp_hit.rationale_zh += f"（获 L5 1.49亿参数 Macro Transformer 共识验证，置信度 {p_prob:.2f}）"
                        continue

                    # Case 2 (Bidirectional ΔBE / A* Elementary Unfolding): verify Top-K L5 proposals
                    chain = None
                    if admit_pos < astar_k:
                        chain = unfold_macro_pathway_to_elementary_chain(
                            init_sub_frags,
                            effective_reag_str,
                            p_smi,
                            beam_width=6,
                            max_depth=6,
                            max_elapsed_ms=130.0,
                            gnn_cache=gnn_cache,
                            parsed_cond_json=parsed_cond_json,
                        )
                    if chain:
                        step_names = " → ".join(s.name_zh for s in chain)
                        # Calibrated relative to bottom-up top score so verified A* paths compete cleanly for Top-1,
                        # while guarding against low-confidence single-substrate distractors leapfrogging bimolecular hits.
                        unf_sc = round(top_bu_score - 0.25 + 1.35 * p_prob - 0.40 * rank_i, 4)
                        if rank_i >= 1 and p_prob < 0.30 and len(init_sub_frags) >= 2 and l5_top_prob >= 0.35:
                            try:
                                from .cgr_bidirectional_be import reconstruct_unmapped_cgr

                                cgr_cand = reconstruct_unmapped_cgr(
                                    init_sub_frags, effective_reag_str, p_smi, parsed_cond_json
                                )
                                cgr_top0 = reconstruct_unmapped_cgr(
                                    init_sub_frags, effective_reag_str, str(l5_preds[0]["smiles"]), parsed_cond_json
                                )
                                if (
                                    cgr_cand.total_reactive_co_subs >= 2
                                    and cgr_cand.co_sub_incorporated_ratio < 0.99
                                    and cgr_top0.co_sub_incorporated_ratio >= 0.99
                                ):
                                    unf_sc = round(min(unf_sc, top_bu_score - 0.55 - 0.35 * rank_i + 0.40 * p_prob), 4)
                            except Exception:
                                pass
                        bp_new = BeamSearchPathway(
                            pathway_id=f"l5_unfolded_{rank_i + 1}",
                            reactant_smiles=rct_all_smi,
                            major_product_smiles=p_smi,
                            all_product_smiles=chain[-1].all_product_smiles,
                            total_score=unf_sc,
                            depth=len(chain),
                            steps=chain,
                            is_closed_shell_neutral=_is_closed_shell_neutral(p_smi),
                            aromaticity_gain=0,
                            charge_neutralized=0,
                            rationale_zh=f"L5 1.49亿参数 Macro Transformer 提议（置信度 {p_prob:.2f}）并经 A* 基元展开验证：{step_names}。",
                            bu_raw_score=top_bu_score,
                            bu_rank=-1,
                            l5_prob=p_prob,
                            l5_max_prob=p_max_prob,
                            l5_vote_frac=p_vote_frac,
                            l5_rank=rank_i,
                            is_astar_unfolded=True,
                        )
                        out.append(bp_new)
                        by_prod[p_smi] = bp_new
                    else:
                        is_neut = _is_closed_shell_neutral(p_smi)
                        octet_ok = _is_closed_shell_octet_ok(p_smi)
                        shell_ok = octet_ok and (is_neut if (init_net_q == 0 and not is_elem_input) else True)
                        if p_prob >= min_macro_prob and shell_ok:
                            # Case 3 (Macro-only): fallback heuristic when dual reranker is absent;
                            # when dual reranker is active, it scores all candidates post-fusion.
                            if p_prob >= 0.88 and rank_i == 0 and is_neut and init_net_q == 0:
                                mac_sc = round(top_bu_score + 0.35, 4)
                            else:
                                mac_sc = round(top_bu_score - 0.55 - 0.35 * rank_i + 0.40 * p_prob, 4)
                            macro_step = ElementaryPolarCandidate(
                                step_type="l5_macro_transformer",
                                name_zh="L5 宏观反应 Transformer 推演",
                                name_en="L5 149M Macro Reaction Transformer",
                                reactant_smiles=rct_all_smi,
                                major_product_smiles=p_smi,
                                all_product_smiles=p_smi,
                                score=round(8.8 + 1.8 * p_prob, 4),
                                rationale_zh=f"L5 1.49亿参数 Macro Reaction Transformer 预测终产物（置信度 {p_prob:.2f}）。",
                            )
                            bp_mac = BeamSearchPathway(
                                pathway_id=f"l5_macro_{rank_i + 1}",
                                reactant_smiles=rct_all_smi,
                                major_product_smiles=p_smi,
                                all_product_smiles=p_smi,
                                total_score=mac_sc,
                                depth=1,
                                steps=[macro_step],
                                is_closed_shell_neutral=is_neut,
                                aromaticity_gain=0,
                                charge_neutralized=0,
                                rationale_zh=f"L5 1.49亿参数 Macro Reaction Transformer 直接预测主产物（置信度 {p_prob:.2f}）。",
                                bu_raw_score=top_bu_score,
                                bu_rank=-1,
                                l5_prob=p_prob,
                                l5_max_prob=p_max_prob,
                                l5_vote_frac=p_vote_frac,
                                l5_rank=rank_i,
                                is_macro_only=True,
                            )
                            out.append(bp_mac)
                            by_prod[p_smi] = bp_mac

        except Exception:
            pass

    # Phase 2 Supplemental Generators: #1 Fukuyama/Multi-Step RC Generator & #12 Tier-1 Template Supplement
    # Ionic activating reagents can make a complex total-synthesis substrate
    # look like an elementary polar input.  Keep the polar beam, while also
    # admitting the condition-routed macro/RC generators whenever the input
    # carries explicit multi-step or named total-synthesis cues.
    parsed_tags = {
        str(t).strip().lower()
        for t in ((parsed_cond_json or {}).get("detected_reagent_tags") or [])
        if t
    }
    has_total_synthesis_cue = (
        len((parsed_cond_json or {}).get("step_sequence") or []) >= 2
        or bool(
            parsed_tags
            & {
                "curtius",
                "diazotization",
                "azo_coupling",
                "diazomethane",
                "methyl_esterification",
                "phsecl",
                "selenoxide",
                "metathesis",
                "smi2",
            }
        )
    )
    if (not is_elem_input) or is_complex_tier or has_total_synthesis_cue:
        top_bu_ref = max((float(bp.total_score) for bp in out), default=9.0)
        existing_prods_set = {
            _canon(getattr(bp, "major_product_smiles", "") or "")
            for bp in out
            if getattr(bp, "major_product_smiles", "")
        }
        def _admit_target_proposal_with_astar(
            cand_bp: BeamSearchPathway,
            *,
            attempt_unfold: bool,
            budget_ms: float = 95.0,
        ) -> None:
            cs = _canon(getattr(cand_bp, "major_product_smiles", "") or "")
            if not cs or cs in existing_prods_set:
                return
            if attempt_unfold:
                interms = [
                    str(getattr(st, "major_product_smiles", "") or "").strip()
                    for st in (getattr(cand_bp, "steps", []) or [])[:-1]
                    if str(getattr(st, "major_product_smiles", "") or "").strip()
                ]
                chain = _unfold_staged_macro_pathway_to_elementary_chain(
                    init_sub_frags,
                    effective_reag_str,
                    cs,
                    parsed_cond_json=parsed_cond_json,
                    intermediate_smiles=interms,
                    beam_width=6,
                    max_depth=6,
                    max_elapsed_ms=budget_ms,
                    gnn_cache=gnn_cache,
                )
                if chain:
                    step_names = " → ".join(s.name_zh for s in chain)
                    cand_bp.steps = chain
                    cand_bp.depth = len(chain)
                    cand_bp.all_product_smiles = chain[-1].all_product_smiles
                    cand_bp.is_astar_unfolded = True
                    cand_bp.is_macro_only = False
                    cand_bp.total_score = round(float(cand_bp.total_score) + 0.35, 4)
                    cand_bp.rationale_zh += f"（已通过 A* ΔBE 基元展开验证：{step_names}）"
                else:
                    cand_bp.is_macro_only = True
                    cand_bp.is_astar_unfolded = False
            else:
                cand_bp.is_macro_only = True
                cand_bp.is_astar_unfolded = False
            out.append(cand_bp)
            existing_prods_set.add(cs)

        try:
            from .fukuyama_rc_generator import generate_fukuyama_rc_candidates

            rc_cands = generate_fukuyama_rc_candidates(
                init_sub_frags,
                effective_reag_str,
                parsed_cond_json,
                family_weights=family_weights,
                rc_priors=init_rc_priors,
                top_bu_score=top_bu_ref,
                max_candidates=8 if has_total_synthesis_cue else (6 if is_complex_tier else 4),
                existing_prods=existing_prods_set,
            )
            for idx, rcp in enumerate(rc_cands):
                _admit_target_proposal_with_astar(rcp, attempt_unfold=(idx < 3))
        except Exception:
            pass

        if l5_top_prob < 0.75 or is_complex_tier:
            try:
                from .template_retrieval_supplement import propose_template_supplement_pathways

                tpl_cands = propose_template_supplement_pathways(
                    init_sub_frags,
                    effective_reag_str,
                    parsed_cond_json,
                    family_weights=family_weights,
                    rc_priors=init_rc_priors,
                    top_bu_score=top_bu_ref,
                    max_proposals=3,
                    existing_prods=existing_prods_set,
                )
                for idx, tp in enumerate(tpl_cands):
                    _admit_target_proposal_with_astar(tp, attempt_unfold=(idx < 2))
            except Exception:
                pass

    if polar_edit_model:
        # The model predicts net edits only. Keep every new target macro-only and
        # preserve existing routes to the same product, including verified chains.
        from .polar_edit_decoder import propose_polar_edits

        present = {_canon(p.major_product_smiles) for p in out}
        start_score = min((p.total_score for p in out), default=0.0)
        for rank, target in enumerate(propose_polar_edits(init_key, polar_edit_model), start=1):
            key = _canon(target.major)
            if not key or key in present or key in init_frag_set:
                continue
            present.add(key)
            note = f"图模型预测 {len(target.edits)} 处净键级变化，尚未验证基元路径。"
            # Place after existing candidates before L6. Log weights across policies are incomparable.
            score = start_score - rank * 0.01
            macro = ElementaryPolarCandidate(
                step_type='polar_edit_macro', name_zh='极性反应净键级变化', name_en='Net polar graph edits',
                reactant_smiles=init_key, major_product_smiles=target.major,
                all_product_smiles=target.product, score=score, rationale_zh=note,
            )
            out.append(BeamSearchPathway(
                pathway_id=f'polar_edit_macro_{rank}', reactant_smiles=init_key,
                major_product_smiles=target.major, all_product_smiles=target.product, depth=1,
                steps=[macro], total_score=score, is_closed_shell_neutral=_is_closed_shell_neutral(target.major),
                rationale_zh=note, is_macro_only=True, macro_audit_flags=list(target.macro_flags),
            ))

    l6_pool_cap = 18 if (is_complex_tier or len(out) > 14) else 14
    out = _dedup_and_diversify_terminal(out, init_sub_frags, pool_limit=l6_pool_cap, rc_reserve=3)

    # Unified Post-Fusion Decision Stage: L6 Chem-Jev-Lite (preferred) or L4c-v2 fallback
    jev_reranked = None
    if jev_active and len(out) >= 2:
        from .l6_chem_jev_lite import score_and_route_with_chem_jev

        pool = out[:l6_pool_cap]
        try:
            v6_scores = compute_v6_terminal_scores(pool, effective_reag_str)
            jev_reranked = score_and_route_with_chem_jev(
                pool,
                init_sub_frags,
                init_frags,
                reagent_smiles_str=effective_reag_str,
                v6_scores=v6_scores,
                parsed_cond_json=parsed_cond_json,
            )
        except Exception:
            jev_reranked = None

    if jev_reranked is not None:
        out = jev_reranked + out[l6_pool_cap:]
    elif use_l4c_dual_reranker and dual_reranker is not None and len(out) >= 2:
        from .l4_pathway_reranker import extract_dual_track_group_features

        pool = out[:l6_pool_cap]
        try:
            v6_scores = compute_v6_terminal_scores(pool, effective_reag_str)
            feats = extract_dual_track_group_features(pool, init_frags, v6_scores=v6_scores)
            nn_sc = dual_reranker.score_batch(feats)
            raw_w = dual_reranker.raw_weight
            alpha = dual_reranker.blend_alpha
            for bp, ns in zip(pool, nn_sc):
                bp.total_score = round(raw_w * float(bp.total_score) + alpha * float(ns), 4)
            pool.sort(key=lambda p: p.total_score, reverse=True)
            out = pool + out[l6_pool_cap:]
        except Exception:
            pass

    return out[:max_results]


def _tanimoto_to_target(smi: str, target_fp: Any) -> float:
    """Fast Morgan fingerprint Tanimoto similarity heuristic to guide A* unfolding toward `target_fp`."""
    try:
        from rdkit import DataStructs
        from rdkit.Chem import AllChem

        m = Chem.MolFromSmiles(smi)
        if m is None:
            return 0.0
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
        return float(DataStructs.TanimotoSimilarity(fp, target_fp))
    except Exception:
        return 0.0


def _bond_hist_sim(smi: str, tgt_hist: Counter[tuple[int, int, int]]) -> float:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return 0.0
    h = _bond_hist(m)
    if not h or not tgt_hist:
        return 0.0
    inter = sum((h & tgt_hist).values())
    union = sum((h | tgt_hist).values())
    return float(inter) / float(max(1, union))


def _build_workup_step(
    prev_frags: list[str],
    ion_frag: str,
    neutral_frag: str,
) -> ElementaryPolarCandidate | None:
    """Construct a charge- and mass-conserving mild aqueous workup proton-transfer step."""
    m_ion = Chem.MolFromSmiles(ion_frag)
    if m_ion is None:
        return None
    net_q = sum(a.GetFormalCharge() for a in m_ion.GetAtoms())
    if net_q not in (1, -1):
        return None

    replaced = False
    rhs_frags: list[str] = []
    for f in prev_frags:
        if not replaced and f == ion_frag:
            rhs_frags.append(neutral_frag)
            replaced = True
        else:
            rhs_frags.append(f)
    if not replaced:
        return None

    if net_q == 1:
        # BH+ + H2O -> B + H3O+
        lhs_frags = list(prev_frags) + ["O"]
        rhs_frags.append("[OH3+]")
    else:
        # A- + H2O -> AH + OH-
        lhs_frags = list(prev_frags) + ["O"]
        rhs_frags.append("[OH-]")

    lhs_smi = ".".join(lhs_frags)
    rhs_smi = ".".join(rhs_frags)
    from .mechanism_chain_validator import audit_reaction_step

    sa = audit_reaction_step(f"{lhs_smi}>>{rhs_smi}", step_index=1)
    if not (sa.sanitized_ok and sa.octet_ok and sa.closed_shell_ok and sa.charge_conserved and sa.non_trivial_ok):
        return None
    return ElementaryPolarCandidate(
        step_type="workup_proton_transfer",
        name_zh="后处理质子中和",
        name_en="Aqueous Workup Proton Transfer",
        score=7.5,
        reactant_smiles=lhs_smi,
        major_product_smiles=neutral_frag,
        all_product_smiles=rhs_smi,
        rationale_zh="水相后处理质子转移使单一带电杂原子中间体转化为中性闭壳产物，保持质量与电荷严格守恒。",
    )


def unfold_macro_pathway_to_elementary_chain(
    frag_smiles_list: list[str],
    reagent_smiles_str: str,
    target_product_smiles: str,
    *,
    beam_width: int = 8,
    max_depth: int = 6,
    max_elapsed_ms: float = 280.0,
    gnn_cache: dict[str, tuple[Any, Any, Any, float, float] | None] | None = None,
    parsed_cond_json: dict[str, Any] | None = None,
) -> list[ElementaryPolarCandidate] | None:
    """Goal-directed heuristic beam search that unfolds a 1-step macro `R >> P` into real elementary intermediates.

    Uses Bidirectional ΔBE Meet-in-the-Middle unfolding first (`CGR-BiBE-ESM`),
    falling back to forward-only Morgan Tanimoto + bond-histogram + L4b GNN beam
    search so macro predictions expand into MechGate-verified elementary chains.
    """
    from rdkit.Chem import AllChem

    if gnn_cache is None:
        gnn_cache = {}
    if os.environ.get("ORGCHEM_BIBE_UNFOLD", "1").strip() != "0":
        try:
            from .cgr_bidirectional_be import unfold_bidirectional_be_chain

            return unfold_bidirectional_be_chain(
                frag_smiles_list,
                reagent_smiles_str,
                target_product_smiles,
                parsed_cond_json=parsed_cond_json,
                beam_width=min(beam_width, 8),
                max_forward_depth=min(5, max_depth),
                max_elapsed_ms=float(max_elapsed_ms),
                gnn_cache=gnn_cache,
            )
        except Exception:
            pass

    v4_sess = get_l4b_v4_session()
    t0 = time.perf_counter()
    with suppress_rdkit_warnings():
        tgt_canon = _canon(target_product_smiles)
        tgt_mol = Chem.MolFromSmiles(tgt_canon)
        if tgt_mol is None:
            return None
        tgt_fp = AllChem.GetMorganFingerprintAsBitVect(tgt_mol, 2, nBits=1024)
        tgt_hist = _bond_hist(tgt_mol)

        init_sub_frags = [_canon(s) for s in frag_smiles_list if Chem.MolFromSmiles(s) is not None]
        if not init_sub_frags:
            return None
        reag_frags = _extract_role_aware_reagent_frags(reagent_smiles_str, None)["l2_frags"]
        init_frags = list(init_sub_frags)
        for rf in reag_frags:
            if rf not in init_frags:
                init_frags.append(rf)

        init_frag_set = set(init_frags)
        init_key = ".".join(sorted(init_frags))
        beam: list[tuple[float, str, list[str], list[ElementaryPolarCandidate]]] = [(0.0, init_key, init_frags, [])]
        # Keep the best goal-directed score seen for each state.  A plain set
        # permanently discarded a state after its first arrival, even when a
        # later path reached the same state with a better target similarity.
        visited_best: dict[str, float] = {init_key: 0.0}

        for depth in range(1, max_depth + 1):
            if depth > 1 and (time.perf_counter() - t0) * 1000.0 > max_elapsed_ms:
                break
            next_beam: list[tuple[float, str, list[str], list[ElementaryPolarCandidate]]] = []
            next_best_by_key: dict[str, tuple[float, str, list[str], list[ElementaryPolarCandidate]]] = {}
            for cur_h, cur_key, cur_frags, history in beam:
                if depth > 1 and (time.perf_counter() - t0) * 1000.0 > max_elapsed_ms:
                    break
                cands = list(run_polar_elementary_engine(cur_frags, [], _EmptyCond())[:6])

                if v4_sess is not None:
                    state_mol = Chem.MolFromSmiles(".".join(cur_frags))
                    if state_mol is not None and 2 <= state_mol.GetNumAtoms() <= 85:
                        cache_k = f"{cur_key}||{(reagent_smiles_str or '').strip()}"
                        if cache_k in gnn_cache:
                            cached_v4 = gnn_cache[cache_k]
                        else:
                            mol_h = build_reactive_explicit_h_mol(state_mol, max_total_atoms=92)
                            v4_preds = predict_v4_policy_and_value(mol_h, reagent_smiles_str)
                            cached_v4 = (
                                (mol_h, v4_preds[0], v4_preds[1], float(v4_preds[2]), float(v4_preds[3]))
                                if v4_preds is not None
                                else None
                            )
                            gnn_cache[cache_k] = cached_v4
                        if cached_v4 is not None:
                            mol_h, brk_p, frm_p, _, _ = cached_v4
                            for c in cands:
                                gp = compute_gnn_transition_prior(mol_h, brk_p, frm_p, c.all_product_smiles)
                                c.score = round(c.score + 0.85 * gp, 4)
                            existing_rhs = {
                                ".".join(sorted(_canon(t) for t in c.all_product_smiles.split(".") if t.strip()))
                                for c in cands
                            }
                            rct_joined = ".".join(cur_frags)
                            for gprop in propose_gnn_v4_alternating_steps(
                                cur_frags,
                                reagent_smiles_str,
                                max_proposals=5,
                                cached_preds=cached_v4,
                            ):
                                rhs_k = ".".join(
                                    sorted(_canon(t) for t in gprop["all_product_smiles"].split(".") if t.strip())
                                )
                                if rhs_k in existing_rhs:
                                    continue
                                existing_rhs.add(rhs_k)
                                cands.append(
                                    ElementaryPolarCandidate(
                                        step_type="l4b_v5_explicit_h",
                                        name_zh="L4b 显式氢图神经基元推演",
                                        name_en="L4b Explicit-H Bond-Flow GNN",
                                        reactant_smiles=rct_joined,
                                        major_product_smiles=gprop["major_product_smiles"],
                                        all_product_smiles=gprop["all_product_smiles"],
                                        score=round(6.15 + 3.30 * float(gprop["prob"]), 4),
                                        rationale_zh=f"L4b 显式氢图神经网络预测断键/成键概率 {gprop['prob']:.2f}（{gprop['label']}）。",
                                    )
                                )
                            cands.sort(key=lambda c: c.score, reverse=True)

                for cand in cands[:8]:
                    next_frags = [
                        _canon(tok)
                        for tok in cand.all_product_smiles.split(".")
                        if tok.strip() and Chem.MolFromSmiles(tok.strip()) is not None
                    ]
                    if not next_frags:
                        continue
                    next_key = ".".join(sorted(next_frags))
                    new_hist = history + [cand]

                    # Direct exact hit on target product (or via balanced workup neutralization)
                    for nf in next_frags:
                        if nf == tgt_canon:
                            return new_hist
                        neut = _workup_neutralize_single_ion(nf)
                        if neut == tgt_canon:
                            wk = _build_workup_step(next_frags, nf, tgt_canon)
                            if wk is not None:
                                return new_hist + [wk]

                    major = _largest_organic_frag(cand.all_product_smiles, init_frag_set)
                    sim_fp = _tanimoto_to_target(major, tgt_fp)
                    sim_bh = _bond_hist_sim(major, tgt_hist)
                    h_score = 3.2 * sim_fp + 1.4 * sim_bh + 0.15 * cand.score
                    if visited_best.get(next_key, float("-inf")) >= h_score - 1e-4:
                        continue
                    visited_best[next_key] = h_score
                    next_best_by_key[next_key] = (h_score, next_key, next_frags, new_hist)

            next_beam = list(next_best_by_key.values())
            if not next_beam:
                break
            next_beam.sort(key=lambda x: x[0], reverse=True)
            beam = next_beam[:beam_width]
    return None


def _unfold_staged_macro_pathway_to_elementary_chain(
    init_sub_frags: list[str],
    effective_reag_str: str,
    target_product_smiles: str,
    *,
    parsed_cond_json: dict[str, Any] | None = None,
    intermediate_smiles: list[str] | None = None,
    beam_width: int = 6,
    max_depth: int = 6,
    max_elapsed_ms: float = 110.0,
    gnn_cache: dict[str, tuple[Any, Any, Any, float, float] | None] | None = None,
) -> list[ElementaryPolarCandidate] | None:
    """Unfold multi-stage macro proposals stage-by-stage via ΔBE A*, falling back to direct A* unfolding."""
    if gnn_cache is None:
        gnn_cache = {}
    step_seq = [
        str(s).strip()
        for s in ((parsed_cond_json or {}).get("step_sequence") or [])
        if str(s).strip()
    ]
    interms = [str(s).strip() for s in (intermediate_smiles or []) if str(s).strip()]
    if len(step_seq) >= 2 and interms:
        from .llm_condition_parser import deterministic_condition_parse

        r1 = deterministic_condition_parse(step_seq[0]).l5_reagent_smiles.strip() or effective_reag_str
        r2 = deterministic_condition_parse("; ".join(step_seq[1:])).l5_reagent_smiles.strip() or effective_reag_str
        sub_depth = max(4, max_depth - 1)
        half_ms = max(20.0, float(max_elapsed_ms) * 0.5)
        chain1 = unfold_macro_pathway_to_elementary_chain(
            init_sub_frags,
            r1,
            interms[0],
            beam_width=beam_width,
            max_depth=sub_depth,
            max_elapsed_ms=half_ms,
            gnn_cache=gnn_cache,
        )
        if chain1:
            chain2 = unfold_macro_pathway_to_elementary_chain(
                [interms[0]],
                r2,
                target_product_smiles,
                beam_width=beam_width,
                max_depth=sub_depth,
                max_elapsed_ms=half_ms,
                gnn_cache=gnn_cache,
            )
            if chain2:
                return chain1 + chain2

    return unfold_macro_pathway_to_elementary_chain(
        init_sub_frags,
        effective_reag_str,
        target_product_smiles,
        beam_width=beam_width,
        max_depth=max_depth,
        max_elapsed_ms=max_elapsed_ms,
        gnn_cache=gnn_cache,
    )

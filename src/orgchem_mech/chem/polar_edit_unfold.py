"""Request an independently generated elementary chain for an audited net edit proposal."""
from __future__ import annotations

from collections import Counter

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .elementary_beam_search import BeamSearchPathway, unfold_macro_pathway_to_elementary_chain
from .forward_predictor import PredictedPathwayCandidate, _beam_pathway_to_candidate, parse_condition_profile
from .mechanism_chain_validator import audit_predicted_pathway
from .polar_edit_decoder import Proposal
from .polar_edit_model import canonical


def _inventory(mol):
    return Chem.GetFormalCharge(mol), rdMolDescriptors.CalcMolFormula(mol, separateIsotopes=True)


def unfold_polar_proposal(smiles: str, proposal: Proposal, *, budget_ms: float = 110.,
                          counts: Counter | None = None) -> PredictedPathwayCandidate | None:
    """Preserve complete state identity, including stoichiometry and all byproducts, at every step."""
    counts = Counter() if counts is None else counts
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or budget_ms <= 0:
        raise ValueError('Expected valid reactants and a positive time budget')
    initial = canonical(mol)
    chain = unfold_macro_pathway_to_elementary_chain(
        initial.split('.'), '', proposal.major, max_elapsed_ms=budget_ms,
    )
    if not chain:
        counts['no_chain'] += 1
        return None
    expected = initial
    for step in chain:
        lhs = Chem.MolFromSmiles(step.reactant_smiles)
        rhs = Chem.MolFromSmiles(step.all_product_smiles)
        if lhs is None or rhs is None or canonical(lhs) != expected:
            counts['incomplete_state'] += 1
            return None
        if _inventory(lhs) != _inventory(rhs):
            counts['inventory_mismatch'] += 1
            return None
        expected = canonical(rhs)
    if expected != proposal.product or proposal.major not in expected.split('.'):
        counts['different_products'] += 1
        return None
    path = BeamSearchPathway(
        pathway_id='l2_beam_polar_edit_unfolded', reactant_smiles=initial,
        major_product_smiles=proposal.major, all_product_smiles=expected,
        total_score=0., depth=len(chain), steps=chain, is_astar_unfolded=True,
        is_closed_shell_neutral=Chem.GetFormalCharge(Chem.MolFromSmiles(proposal.major)) == 0,
        rationale_zh='搜索得到的基元路径与图模型预测的完整产物一致。',
    )
    candidate = _beam_pathway_to_candidate(path, parse_condition_profile(''))
    report = audit_predicted_pathway(candidate, raise_on_macro_error=True)
    if (not report.passed_strict_gate or report.step_count != len(chain)
            or not all(a.charge_conserved and a.electron_parity_ok and a.non_trivial_ok for a in report.step_audits)):
        counts['audit_rejected'] += 1
        return None
    counts['unfolded'] += 1
    counts['unfolded_macro_flags'] += int(not report.macro_conservation_ok)
    candidate.macro_audit_flags = list(report.macro_conservation_issues)
    candidate.overall_rxn_smiles = f'{initial}>>{expected}'
    candidate.byproduct_smiles = expected.split('.')
    candidate.byproduct_smiles.remove(proposal.major)
    return candidate

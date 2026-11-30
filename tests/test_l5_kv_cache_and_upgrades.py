"""Unit tests for Phase 1 upgrades: L5 KV-cache equivalence, batched multi-view
decoding, 6-electron cyclic pericyclic conservation, and GNN-guided A* unfolding +
balanced workup MechGate validation.
"""

from __future__ import annotations

from rdkit import Chem
import torch

from orgchem_mech.chem.elementary_beam_search import (
    _build_workup_step,
    unfold_macro_pathway_to_elementary_chain,
)
from orgchem_mech.chem.forward_predictor import (
    _beam_pathway_to_candidate,
    parse_condition_profile,
)
from orgchem_mech.chem.l4_explicit_h_gnn import infer_conditions_from_smiles
from orgchem_mech.chem.l5_macro_transformer import (
    BOS_ID,
    MacroReactionTransformer,
    PAD_ID,
    _build_tta_input_views,
    _beam_decode_batch,
    SmilesVocab,
)
from orgchem_mech.chem.mechanism_chain_validator import (
    audit_predicted_pathway,
    audit_reaction_step,
)


def test_l5_kv_cache_numerical_equivalence_fp32() -> None:
    torch.manual_seed(7)
    vocab_sz = 32
    model = MacroReactionTransformer(
        vocab_size=vocab_sz,
        d_model=48,
        n_heads=4,
        n_enc_layers=2,
        n_dec_layers=3,
        d_ff=96,
        dropout=0.0,
        max_len=64,
    )
    model.eval()

    # Batch=2 with distinct padding lengths to verify memory_attn_mask handling
    src_ids = torch.tensor(
        [
            [1, 5, 8, 12, 7, 2, 0, 0],
            [1, 9, 4, 15, 19, 11, 6, 2],
        ],
        dtype=torch.long,
    )
    src_pad = src_ids.eq(PAD_ID)
    tgt_seq = torch.tensor(
        [
            [1, 6, 10, 14, 18, 22, 7, 9, 11, 13, 17, 21, 5, 8, 12, 16, 20, 24, 15, 19],
            [1, 12, 9, 7, 15, 21, 18, 4, 6, 10, 14, 13, 11, 8, 22, 19, 5, 17, 16, 20],
        ],
        dtype=torch.long,
    )

    with torch.no_grad():
        mem = model.encode(src_ids, src_pad)
        ref_logits = model.decode(tgt_seq, mem, src_pad)  # [2, 20, V]

        cross_kv = model.precompute_cross_kv(mem)
        memory_attn_mask = torch.where(src_pad, float("-inf"), 0.0)[:, None, None, :]
        self_kv_caches = [None] * len(model.decoder.layers)

        cached_steps = []
        for step_idx in range(tgt_seq.size(1)):
            step_logits = model.decode_step_cached(
                tgt_seq[:, step_idx],
                step_idx,
                cross_kv,
                memory_attn_mask,
                self_kv_caches,
            )
            cached_steps.append(step_logits)
        cached_logits = torch.stack(cached_steps, dim=1)

    max_diff = float((ref_logits - cached_logits).abs().max().item())
    assert max_diff < 1e-4, f"KV-cache mismatch: max_abs_diff={max_diff}"


def test_l5_batched_multiview_tta_views_and_decode() -> None:
    views = _build_tta_input_views(
        "CC(=O)Cl.CCN",
        "CCN(CC)CC",
        tta_views=6,
        include_merged_reagent_view=True,
    )
    assert len(views) == 6
    assert views[0] == "CC(=O)Cl.CCN>CCN(CC)CC"
    assert views[1] == "CC(=O)Cl.CCN.CCN(CC)CC"

    tokens = ["<pad>", "<bos>", "<eos>", "<unk>", "C", "O", "N", "Cl", "=", "(", ")", ".", ">"]
    vocab = SmilesVocab(tokens)
    model = MacroReactionTransformer(
        vocab_size=len(vocab),
        d_model=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=1,
        d_ff=64,
        dropout=0.0,
        max_len=64,
    )
    model.eval()
    per_view = _beam_decode_batch(
        model,
        vocab,
        torch.device("cpu"),
        views[:2],
        beam_size=3,
        max_new_tokens=12,
        length_penalty=0.6,
    )
    assert len(per_view) == 2


def test_infer_conditions_from_smiles_and_workup_mechgate() -> None:
    cond = infer_conditions_from_smiles("CC(=O)O.O.[OH3+]")
    assert "hcl" in cond and "h2o" in cond

    wk = _build_workup_step(["CC[NH2+]C(C)=O", "[Cl-]"], "CC[NH2+]C(C)=O", "CCNC(C)=O")
    assert wk is not None
    sa = audit_reaction_step(f"{wk.reactant_smiles}>>{wk.all_product_smiles}", step_index=1)
    assert sa.sanitized_ok and sa.octet_ok and sa.closed_shell_ok and sa.charge_conserved

    chain = unfold_macro_pathway_to_elementary_chain(["CC(=O)Cl", "CCN"], "", "CCNC(C)=O")
    assert chain is not None and len(chain) >= 1
    from orgchem_mech.chem.elementary_beam_search import BeamSearchPathway

    bp = BeamSearchPathway(
        pathway_id="l5_unfolded_1",
        reactant_smiles="CC(=O)Cl.CCN",
        major_product_smiles="CCNC(C)=O",
        all_product_smiles=chain[-1].all_product_smiles,
        total_score=9.5,
        depth=len(chain),
        steps=chain,
    )
    cand = _beam_pathway_to_candidate(bp, parse_condition_profile(""))
    rep = audit_predicted_pathway(cand)
    assert rep.passed_strict_gate is True, f"MechGate issues: {rep.issues}"


def test_pericyclic6_conservation_in_gnn_decoder() -> None:
    # Verify 1,3-butadiene + ethylene 6-electron cycloaddition step conserves valence/charge/atoms
    from orgchem_mech.chem.l4_explicit_h_gnn import _octet_and_stability_ok_v4

    mol = Chem.MolFromSmiles("C=CC=C.C=C")
    assert mol is not None
    # Simulate 3 breaks [(1,2)? no: 0=1-2=3 + 4=5 -> break (0,1),(2,3),(4,5), form (1,2),(3,4),(5,0)]
    rw = Chem.RWMol(mol)
    for u, v in [(0, 1), (2, 3), (4, 5)]:
        b = rw.GetBondBetweenAtoms(u, v)
        assert b is not None and b.GetBondType() == Chem.BondType.DOUBLE
        b.SetBondType(Chem.BondType.SINGLE)
    for u, v in [(1, 2), (3, 4), (5, 0)]:
        b = rw.GetBondBetweenAtoms(u, v)
        if b is None:
            rw.AddBond(u, v, Chem.BondType.SINGLE)
        else:
            b.SetBondType(Chem.BondType.DOUBLE)
    pm = rw.GetMol()
    Chem.SanitizeMol(pm)
    assert _octet_and_stability_ok_v4(pm, mol)
    assert Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True) == "C1=CCCCC1"


def test_dual_track_features_and_conservation_helpers(tmp_path) -> None:
    import json
    import numpy as np
    from orgchem_mech.chem.elementary_beam_search import (
        BeamSearchPathway,
        _heavy_atom_subset_ok,
        _is_closed_shell_octet_ok,
    )
    from orgchem_mech.chem.l4_pathway_reranker import (
        L4cPathwayReranker,
        extract_dual_track_group_features,
    )

    assert _is_closed_shell_octet_ok("CC[O-]") is True
    assert _is_closed_shell_octet_ok("C[CH2]") is False
    assert _heavy_atom_subset_ok(["CCO", "Br"], "CCBr") is True
    assert _heavy_atom_subset_ok(["CCO", "Br"], "CC[Si](C)(C)C") is False

    p1 = BeamSearchPathway(
        pathway_id="l5_unfolded_1",
        reactant_smiles="CCO.Br",
        major_product_smiles="CCBr",
        all_product_smiles="CCBr.O",
        total_score=9.8,
        depth=2,
        bu_raw_score=9.1,
        bu_rank=0,
        l5_prob=0.82,
        l5_max_prob=0.88,
        l5_vote_frac=0.75,
        l5_rank=0,
        is_consensus=True,
    )
    p2 = BeamSearchPathway(
        pathway_id="l5_macro_2",
        reactant_smiles="CCO.Br",
        major_product_smiles="CC[Si](C)(C)C",
        all_product_smiles="CC[Si](C)(C)C",
        total_score=7.2,
        depth=1,
        bu_raw_score=9.1,
        bu_rank=-1,
        l5_prob=0.18,
        l5_max_prob=0.25,
        l5_vote_frac=0.25,
        l5_rank=1,
        is_macro_only=True,
    )
    feats = extract_dual_track_group_features([p1, p2], ["CCO", "Br"], v6_scores=[(0.9, 0.8), (0.3, 0.2)])
    assert feats.shape == (2, 50)
    assert feats[0, 49] == 1.0  # element subset conserved
    assert feats[1, 49] == 0.0  # hallucinated Si flagged
    assert feats[0, 42] == 1.0  # is_consensus
    assert feats[0, 47] == 0.0  # l5_prob - max_l5_prob

    ckpt = {
        "mean": np.zeros(50, dtype=np.float32).tolist(),
        "std": np.ones(50, dtype=np.float32).tolist(),
        "layers": [{"w": np.ones((50, 1), dtype=np.float32).tolist(), "b": [0.0]}],
        "blend_alpha": 1.2,
        "raw_weight": 0.0,
    }
    p_json = tmp_path / "dual_test.json"
    p_json.write_text(json.dumps(ckpt), encoding="utf-8")
    reranker = L4cPathwayReranker(p_json)
    scores = reranker.score_batch(feats)
    assert scores.shape == (2,)
    assert reranker.raw_weight == 0.0 and reranker.blend_alpha == 1.2

"""Equivalence and regression tests for Task 3 intra-problem recursive search optimizations."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from orgchem_mech.chem import macro_conservation_audit as mca  # noqa: E402
from orgchem_mech.chem import mechanism_chain_validator as mcv  # noqa: E402
from orgchem_mech.chem import polar_edit_decoder as dec  # noqa: E402
from orgchem_mech.chem import polar_edit_graph as peg  # noqa: E402
from orgchem_mech.chem.polar_step_model import PolarStepNet  # noqa: E402
from scripts import bench_polar_search_speed as bench  # noqa: E402
from scripts import eval_polar_steps as ev  # noqa: E402


@pytest.mark.parametrize(
    "smiles",
    [
        "CBr.[OH-]",
        "c1ccc(Br)cc1.[OH-]",
        "[NH4+].C[O-]",
        "CC(=O)OC.O",
    ],
)
def test_optimized_graph_and_audit_match_uncached_exactly(smiles):
    g = peg.make_graph(smiles)
    assert g.formal_charge is not None and g.formula is not None
    cand = SimpleNamespace(
        pathway_id="polar_edit_proposal",
        reactant_smiles=smiles,
        major_product_smiles=smiles.split(".")[0],
        steps_raw=[("", "", f"{smiles}>>{smiles}", "")],
        is_macro_only=True,
    )
    cache = {}
    uncached = asdict(mcv.audit_predicted_pathway(cand, raise_on_macro_error=True, compute_plausibility=False))
    cached_1 = asdict(
        mcv.audit_predicted_pathway(cand, raise_on_macro_error=True, compute_plausibility=False, mol_cache=cache)
    )
    cached_2 = asdict(
        mcv.audit_predicted_pathway(cand, raise_on_macro_error=True, compute_plausibility=False, mol_cache=cache)
    )
    assert uncached == cached_1 == cached_2

    m_uncached = asdict(mca.audit_macro_conservation(smiles.split("."), "", cand))
    m_cached = asdict(mca.audit_macro_conservation(smiles.split("."), "", cand, mol_cache=cache))
    assert m_uncached == m_cached


def test_recursive_dedup_matches_baseline_fast_and_isolates_across_problems():
    torch.manual_seed(11)
    model = PolarStepNet().eval()
    for smiles in ("CBr.[OH-]", "CC(=O)C.O"):
        c_base, c_opt = Counter(), Counter()
        perf = Counter()
        out_base = ev.recursive(model, smiles, c_base, fast=True, dedup_intra=False)
        out_opt = ev.recursive(model, smiles, c_opt, fast=True, dedup_intra=True, perf_counts=perf)
        bench.assert_zero_diff("unit", 11, 1, (out_base[0], out_base[2], c_base), (out_opt[0], out_opt[2], c_opt))


def test_diff_checker_detects_any_mismatch():
    base_root = [dec.Proposal("CO.[Br-]", "CO", ((0, 1, -1),), ((0, 1),), -1.0, ())]
    base_snaps = [(1.0, [(("CO.[Br-]",), -1.0)])]
    base_cnt = Counter({"attempts": 4, "accepted": 1})
    with pytest.raises(AssertionError, match="Expansion snapshot mismatch"):
        bench.assert_zero_diff(
            "x",
            42,
            1,
            (base_root, base_snaps, base_cnt),
            (base_root, [(1.0, [(("CO.[Br-]",), -1.1)])], base_cnt),
        )
    with pytest.raises(AssertionError, match="counter mismatch"):
        bench.assert_zero_diff(
            "x",
            42,
            1,
            (base_root, base_snaps, base_cnt),
            (base_root, base_snaps, Counter({"attempts": 4, "accepted": 2})),
        )


def test_process_peak_rss_mib_returns_positive_value_on_windows():
    import os
    if os.name == "nt":
        rss = bench._process_peak_rss_mib()
        assert rss is not None and rss > 0.0

"""Build Tier-1 Reaction-Center Template Bank (`models/tier1_rc_templates.json`, #12).

Strictly zero-leakage: excludes ALL Tier-2 Dev-918 / NL-Cond and Tier-3
`sealed_vault_v2` canonical substrate keys and IDs. Extracts general local
reaction-center SMIRKS templates (radius-1 atom neighborhoods around changing
atoms) from:
  1. Unsealed Fukuyama `mapped_rxn.json` overall macro reactions
  2. Tier-1 training splits (`l4c_dual_oof_pool.jsonl`, `rsi_train_pool.jsonl[:400]`,
     sampled `jev_10x_oof_pool.jsonl`) annotated with reaction family & reagent tags.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from orgchem_mech.chem.llm_condition_parser import deterministic_condition_parse  # noqa: E402
from orgchem_mech.chem.reaction_family_router import classify_reaction_families  # noqa: E402
from orgchem_mech.chem.rdkit_utils import suppress_rdkit_warnings  # noqa: E402
from train_multistep_rc_predictor import _build_forbidden_sets, _canon_key, _extract_conditions_from_mech  # noqa: E402


def _extract_rc_smirks_radius1(lhs_m: Chem.Mol, rhs_m: Chem.Mol) -> str | None:
    """Extract a minimal radius-1 SMIRKS template around mapped changing bonds/atoms."""
    lhs_bm: dict[tuple[int, int], int] = {}
    for b in lhs_m.GetBonds():
        m1, m2 = b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()
        if m1 > 0 and m2 > 0 and b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1:
            lhs_bm[(min(m1, m2), max(m1, m2))] = int(round(b.GetBondTypeAsDouble() * 2))

    rhs_bm: dict[tuple[int, int], int] = {}
    for b in rhs_m.GetBonds():
        m1, m2 = b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()
        if m1 > 0 and m2 > 0 and b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1:
            rhs_bm[(min(m1, m2), max(m1, m2))] = int(round(b.GetBondTypeAsDouble() * 2))

    changed_maps: set[int] = set()
    for k in set(lhs_bm.keys()) | set(rhs_bm.keys()):
        if lhs_bm.get(k, 0) != rhs_bm.get(k, 0):
            changed_maps.add(k[0])
            changed_maps.add(k[1])

    if not (2 <= len(changed_maps) <= 8):
        return None

    # Expand 1 hop on LHS to anchor local valence context
    core_maps = set(changed_maps)
    for a in lhs_m.GetAtoms():
        if a.GetAtomMapNum() in changed_maps:
            for nb in a.GetNeighbors():
                if nb.GetAtomicNum() > 1 and nb.GetAtomMapNum() > 0:
                    core_maps.add(nb.GetAtomMapNum())
    if len(core_maps) > 12:
        core_maps = set(changed_maps)

    def _sub_smarts(mol: Chem.Mol, maps: set[int]) -> str | None:
        atoms_to_keep = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum() in maps]
        if len(atoms_to_keep) < 2:
            return None
        # Re-index map numbers deterministically to 1..K for clean SMIRKS
        sorted_maps = sorted(maps)
        remap = {m: i + 1 for i, m in enumerate(sorted_maps)}
        rw = Chem.RWMol(mol)
        for a in rw.GetAtoms():
            mn = a.GetAtomMapNum()
            if mn in remap:
                a.SetAtomMapNum(remap[mn])
            else:
                a.SetAtomMapNum(0)
        frag_smi = Chem.MolFragmentToSmiles(rw, atomsToUse=atoms_to_keep, canonical=True, allHsExplicit=False)
        return frag_smi if frag_smi else None

    # Ensure core maps exist on both sides (allow leaving/entering atoms when single-side)
    lhs_maps = {a.GetAtomMapNum() for a in lhs_m.GetAtoms() if a.GetAtomMapNum() > 0}
    rhs_maps = {a.GetAtomMapNum() for a in rhs_m.GetAtoms() if a.GetAtomMapNum() > 0}
    shared_core = core_maps & lhs_maps & rhs_maps
    if len(shared_core) < 2:
        return None

    lhs_frag = _sub_smarts(lhs_m, core_maps & lhs_maps)
    rhs_frag = _sub_smarts(rhs_m, core_maps & rhs_maps)
    if not lhs_frag or not rhs_frag or lhs_frag == rhs_frag:
        return None
    smirks = f"{lhs_frag}>>{rhs_frag}"
    try:
        rxn = AllChem.ReactionFromSmarts(smirks)
        if rxn is None or rxn.GetNumReactantTemplates() != 1 or rxn.GetNumProductTemplates() != 1:
            return None
        return smirks
    except Exception:
        return None


def main() -> None:
    t0 = time.perf_counter()
    forbidden_sub_keys, forbidden_fuk_ids, _ = _build_forbidden_sets()
    template_counts: dict[tuple[str, str], dict[str, Any]] = {}
    overlap_skipped = 0
    n_fuk_used = 0
    n_tier1_indexed = 0

    with suppress_rdkit_warnings():
        # 1. Extract local RC SMIRKS from unsealed Fukuyama mapped_rxn.json overall start->end
        fuk_dir = ROOT / "data" / "external" / "ReactionMechanismReasoning" / "fukuyama_bench" / "mechanisms"
        if fuk_dir.exists():
            for mdir in sorted(fuk_dir.iterdir()):
                if not mdir.is_dir():
                    continue
                if mdir.name in forbidden_fuk_ids:
                    overlap_skipped += 1
                    continue
                mp = mdir / "mapped_rxn.json"
                mep = mdir / "mechanism.json"
                if not mp.exists() or not mep.exists():
                    continue
                steps = json.loads(mp.read_text(encoding="utf-8")).get("mechanism_rxn") or []
                if not steps:
                    continue
                start_mapped = str(steps[0].get("mapped_rxn") or "").split(">>", 1)[0]
                end_mapped = str(steps[-1].get("mapped_rxn") or "").split(">>")[-1]
                start_raw = str(steps[0].get("rxn_smiles") or "").split(">>", 1)[0]
                if _canon_key([start_raw]) in forbidden_sub_keys:
                    overlap_skipped += 1
                    continue
                mech_data = json.loads(mep.read_text(encoding="utf-8"))
                cond_txt = _extract_conditions_from_mech(mech_data)
                parsed = deterministic_condition_parse(cond_txt).to_dict() if cond_txt else {}
                fam = classify_reaction_families([start_raw], cond_txt, parsed, top_k=1)[0][0]
                tags = list(parsed.get("detected_reagent_tags") or [])
                n_fuk_used += 1

                # Extract both overall macro RC template and per-step local templates
                pairs = [(start_mapped, end_mapped)]
                for st in steps:
                    mrxn = str(st.get("mapped_rxn") or "")
                    if ">>" in mrxn:
                        l_s, r_s = mrxn.split(">>", 1)
                        pairs.append((l_s, r_s))
                for l_s, r_s in pairs:
                    lm, rm = Chem.MolFromSmiles(l_s), Chem.MolFromSmiles(r_s)
                    if lm is None or rm is None:
                        continue
                    sm = _extract_rc_smirks_radius1(lm, rm)
                    if sm:
                        k = (fam, sm)
                        rec = template_counts.setdefault(
                            k, {"family": fam, "smirks": sm, "count": 0, "tags": Counter()}
                        )
                        rec["count"] += 1
                        for tg in tags:
                            rec["tags"][tg] += 1

        # 2. Index Tier-1 substrate-family archetypes from OOF/RSI pools (for family/tag retrieval prior)
        splits_dir = ROOT / "data" / "splits"
        family_exemplars: dict[str, list[dict[str, Any]]] = defaultdict(list)
        tier1_files = [
            (splits_dir / "l4c_dual_oof_pool.jsonl", 1200),
            (splits_dir / "rsi_train_pool.jsonl", 400),
            (splits_dir / "jev_10x_oof_pool.jsonl", 1500),
        ]
        for fp, cap in tier1_files:
            if not fp.exists():
                continue
            lines = [l for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()][:cap]
            for line in lines:
                row = json.loads(line)
                subs = [str(s) for s in (row.get("substrate_smiles") or []) if s]
                reags = [str(s) for s in (row.get("reagent_smiles") or []) if s]
                if not subs or _canon_key(subs) in forbidden_sub_keys:
                    overlap_skipped += 1
                    continue
                cond_s = str(row.get("conditions") or "").strip() or ".".join(reags)
                parsed = deterministic_condition_parse(cond_s).to_dict() if cond_s else {}
                fam = classify_reaction_families(subs, cond_s, parsed, top_k=1)[0][0]
                n_tier1_indexed += 1
                if len(family_exemplars[fam]) < 25:
                    m = Chem.MolFromSmiles(subs[0])
                    if m is not None:
                        onbits = list(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=512).GetOnBits())
                        family_exemplars[fam].append(
                            {
                                "fp_bits": onbits,
                                "tags": list(parsed.get("detected_reagent_tags") or []),
                            }
                        )

    templates_out = []
    for rec in sorted(template_counts.values(), key=lambda r: r["count"], reverse=True)[:400]:
        templates_out.append(
            {
                "family": rec["family"],
                "smirks": rec["smirks"],
                "count": int(rec["count"]),
                "tags": [t for t, _ in rec["tags"].most_common(6)],
            }
        )

    out_path = ROOT / "models" / "tier1_rc_templates.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "templates": templates_out,
        "family_exemplars": dict(family_exemplars),
        "meta": {
            "n_templates": len(templates_out),
            "n_fuk_unsealed_used": n_fuk_used,
            "n_tier1_indexed": n_tier1_indexed,
            "overlap_skipped": overlap_skipped,
            "zero_tier2_tier3_leakage": True,
        },
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Saved {out_path} in {time.perf_counter()-t0:.1f}s | meta={payload['meta']}", flush=True)


if __name__ == "__main__":
    main()

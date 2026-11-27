"""Importers for FukuyamaBench (319 mechanisms) and Clayden/JACS HumanBenchmark (350 mechanisms)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _extract_conditions_text(mech_json: dict[str, Any]) -> str:
    reactions = mech_json.get("reactions") or []
    if not reactions:
        return ""
    conds = reactions[0].get("conditions") or []
    parts = [
        str(c.get("text", "")).strip()
        for c in conds
        if str(c.get("text", "")).strip()
    ]
    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return ", ".join(uniq[:4])


def load_fukuyama_mechanisms(repo_root: str | Path) -> list[dict[str, Any]]:
    """Load all 319 multi-step mechanisms from FukuyamaBench."""
    mech_dir = Path(repo_root) / "fukuyama_bench" / "mechanisms"
    if not mech_dir.exists():
        raise FileNotFoundError(f"FukuyamaBench mechanisms directory not found: {mech_dir}")

    items: list[dict[str, Any]] = []
    for case_dir in sorted(p for p in mech_dir.iterdir() if p.is_dir()):
        case_id = case_dir.name
        partition = case_id[0] if case_id else "?"
        mapped_path = case_dir / "mapped_rxn.json"
        mech_path = case_dir / "mechanism.json"
        if not mapped_path.exists():
            continue
        mapped_data = json.loads(mapped_path.read_text(encoding="utf-8"))
        cond_text = ""
        if mech_path.exists():
            mech_data = json.loads(mech_path.read_text(encoding="utf-8"))
            cond_text = _extract_conditions_text(mech_data)
        steps = mapped_data.get("mechanism_rxn") or []
        items.append(
            {
                "id": case_id,
                "partition": partition,
                "conditions": cond_text,
                "steps": steps,
            }
        )
    return items


def load_human_benchmark_mechanisms(repo_root: str | Path) -> list[dict[str, Any]]:
    """Load all 350 multi-step mechanisms from 350_HumanBenchmark_mapped.json."""
    hb_path = Path(repo_root) / "data_prep" / "sources" / "350_HumanBenchmark_mapped.json"
    if not hb_path.exists():
        raise FileNotFoundError(f"HumanBenchmark JSON not found: {hb_path}")
    raw = json.loads(hb_path.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    for entry in raw.get("data", []):
        steps_out: list[dict[str, Any]] = []
        for idx, st in enumerate(entry.get("mechanism", []), start=1):
            r_parts = [
                str(x.get("mapped_smiles") or x.get("smiles") or "").strip()
                for x in (st.get("reactants") or [])
            ]
            p_parts = [
                str(x.get("mapped_smiles") or x.get("smiles") or "").strip()
                for x in (st.get("products") or [])
            ]
            r_smi = ".".join(p for p in r_parts if p)
            p_smi = ".".join(p for p in p_parts if p)
            steps_out.append(
                {
                    "step": st.get("mechanism_id") or str(idx),
                    "mapped_rxn": f"{r_smi}>>{p_smi}",
                    "confidence": st.get("mapping_confidence", 0.0),
                }
            )
        items.append(
            {
                "id": str(entry.get("id", "")),
                "citation": str(entry.get("citation", "")),
                "steps": steps_out,
            }
        )
    return items

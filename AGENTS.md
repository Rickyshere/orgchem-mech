# Project Engineering Invariants (`orgchem_mech`)

All agents and automated workers operating on this repository MUST obey these rules:

1. **ΔBE Conservation & Target-Proposer Invariant**
   - Macro/SMIRKS/template generators (`fukuyama_rc_generator.py`, `template_retrieval_supplement.py`, L5) are **Target Proposers**.
   - Emitted candidates MUST remain `is_macro_only=True` unless unfolded into a verified elementary chain via `_unfold_staged_macro_pathway_to_elementary_chain` / `unfold_macro_pathway_to_elementary_chain`, and MUST NEVER bypass `MechGate` (`audit_predicted_pathway`).

2. **Rule & SMIRKS Trigger Hygiene**
   - Never add broad generic condition keywords (e.g., `"oxidant"`, `"h2o2"`) to element-specific SMIRKS rules (such as selenium, boron, or metal transforms) just to pass small probe sets.

3. **3-Tier Split Isolation (Zero Leakage)**
   - `data/splits/sealed_vault_v2/` is strictly locked (Tier-3).
   - NEVER train, tune, mine hard negatives, or run error analysis on Tier-3 files.
   - Any corpus, template, or calibrator build change MUST preserve `Tier-3 zero leakage: PASS (leaks=0)` via `scripts/audit_split_isolation.py`.

4. **Global Defaults & 8 GB GPU Discipline**
   - Keep `ORGCHEM_LLM_COND_PARSER` default at `"deterministic"` in `forward_predictor.py` (never silently default to `"auto"` loading Qwen3-4B alongside L4b/L5/L6 on 8 GB GPUs).
   - Emit an explicit `RuntimeWarning` on any CUDA -> CPU fallback; never fall back silently.
   - Never silently alter CLI benchmark input definitions without recording the flag in the output JSON metadata.

5. **Kill-Switch & Negative-Evidence Reporting**
   - Do not retain learned reranker/calibrator complexity that fails to improve OOF CV or worsens calibration (`top1_ece`); enforce `n >= 25` for per-family calibration buckets.
   - Every task summary MUST explicitly report: zero-count/skipped data sources, swallowed exceptions, metric/ECE/latency regressions, and any default behavior changes.

6. **Windows Local Python & Pytest Hygiene**
   - Do NOT rely on `.venv\Scripts\python.exe` if its base Python symlink is broken; run with:
     `PYTHONPATH="D:\auto_study_guideance_c_backup\orgchem_mech\src;D:\auto_study_guideance_c_backup\orgchem_mech\.venv\Lib\site-packages"` and `C:\Users\Ricky的工作站\.local\bin\python3.12.exe`.
   - Always pass `--basetemp="D:\auto_study_guideance_c_backup\orgchem_mech\out\tmp\pytest_run"` to `pytest` so no `pytest-of-*` directories are created in the repository root.

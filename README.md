# `orgchem-mech`

Quantum-chemical & electron-flow driven forward organic reaction and mechanism predictor (**QEM-Flow**), neuro-symbolic 6-Gate verifier (`MechGate`), and publication-grade SVG curly-arrow renderer.

## Architecture Overview (L1–L6 + Phase 1–3)

`orgchem-mech` uses a dual-track neuro-symbolic architecture with strict electronic-conservation verification:

1. **L1–L3 Quantum & Elementary Mechanism Core (`chem/quantum_eht.py`, `chem/quantum_xtb.py`, `chem/polar_elementary_engine.py`, `chem/elementary_beam_search.py`)**
   - 3D Extended Hückel (RDKit YAeHMOP) & optional xTB quantum electronic descriptors ($E_{\text{HOMO}}, E_{\text{LUMO}}, \eta, \omega$, Fukui indices $f_k^-, f_k^+, f_k^0$, dual descriptor $\Delta f_k$, steric accessibility).
   - Condition-aware Klopman–Salem pathway scoring and multi-step elementary beam search with reaction-center constraints (`chem/reaction_center_constraints.py`, `chem/rc_multistep_predictor.py`) and reaction-family routing (`chem/reaction_family_router.py`).
2. **L4 Elementary Neural Scorers (`chem/l4_bond_flow_gnn.py`, `chem/l4_explicit_h_gnn.py`, `chem/l4_graph_transformer_v6.py`, `chem/l4_pathway_reranker.py`)**
   - Multi-architecture ONNX graph neural network & Graph Transformer scorers for elementary bond-flow steps plus dual-track pathway reranking.
3. **L5 Target Proposers (`chem/l5_macro_transformer.py`, `chem/fukuyama_rc_generator.py`, `chem/template_retrieval_supplement.py`)**
   - 149M-parameter macro-product Transformer (with KV-cache / RTTA), Fukuyama RC generator, and Tier-1 template retrieval supplement.
   - **Target-Proposer Invariant**: Macro/SMIRKS/template candidates remain `is_macro_only=True` unless unfolded into a verified elementary chain via `unfold_macro_pathway_to_elementary_chain`, and never bypass `MechGate`.
4. **L6 Chem-Jev-Lite Arbitrator & Calibrator (`chem/l6_chem_jev_lite.py`, `chem/l6_family_calibrator.py`, `chem/llm_condition_parser.py`)**
   - Natural-language condition parser (`deterministic` default for 8 GB GPU discipline; optional Qwen3-4B LoRA `models/qwen3_4b_cond_lora`).
   - Top-4 neural arbitration, hard-negative-aware global probability calibration, and mechanism chain plausibility validation (`chem/mechanism_chain_validator.py`).
5. **6-Gate Deterministic Verifier (`MechGate` — `validator/gates.py`, `validator/audit.py`, `chem/macro_conservation_audit.py`)**
   - Electron-count integrality, endpoint locality, coupled 1e fishhook completeness, Lewis-labeled Dugundji–Ugi BE-matrix zero-sum replay, atom/charge/isotope balance, and publication visual geometry gates.
6. **Interactive Web Platform & Renderer (`api/`, `renderer/`, `frontend/`)**
   - Publication-grade SVG curly-arrow renderer, FastAPI backend, React + Tailwind + Ketcher 2D editor, and Lu Tao 9th Edition textbook catalog (167 reactions).

For the condition parser, product ranking, and the distinction between product proposals and verified mechanisms, see the [prediction guide and paired evaluations](docs/condition_prediction.md) (Chinese).

The [polar graph edit experiments](docs/polar_edits.md) (Chinese) cover scaffold and reaction-family holdouts, independent elementary unfolding, and how to try the optional model. The default beam keeps its existing proposal sources.

## Repository Layout

```text
orgchem_mech/
├── AGENTS.md                   # Engineering invariants (ΔBE conservation, Tier-3 isolation, GPU/pytest hygiene)
├── src/orgchem_mech/
│   ├── chem/                   # L1–L6 predictors, quantum priors, beam search, RC constraints, calibrators
│   ├── validator/              # 6-Gate MechGate deterministic state machine & audit
│   ├── renderer/               # SVG layout, geometry, and curly-arrow composer
│   ├── api/                    # FastAPI server, LLM closed-loop engine, textbook catalog
│   ├── importers/              # External mechanism importers (Fukuyama, SynEPD)
│   └── presets/                # Undergraduate mechanism presets
├── models/                     # Lightweight JSON weights + manifest_hf.json (large binaries synced via HF)
├── data/
│   ├── splits/                 # Tier-1 OOF pools, Tier-2 blind suites, Tier-3 sealed_vault_v2/ (locked)
│   └── rsi_logs/               # Benchmark evaluations, error analyses, and isolation audits
├── scripts/                    # Training, evaluation, split-isolation audit, and HF sync scripts
├── tests/                      # Full pytest suite (unit, integration, Phase 1–3, adversarial, presets)
├── docs/                       # Architecture diagrams and bilingual reference papers
└── frontend/                   # React + Ketcher web application
```

## Model Weights (Hugging Face Hub)

Lightweight JSON weights (`l4a_polar_reranker.json`, `l4c_pathway_reranker.json`, `l4c_dual_track_reranker.json`, `l5_macro_vocab.json`, `rc_multistep_predictor.json`, `tier1_rc_templates.json`, `l6_family_calibration.json`) and `models/manifest_hf.json` are tracked in Git.

Large binary production weights (`l5_macro_transformer_149m.pt`, `l4b_v4_explicit_h.onnx`, `l4b_v6_graph_transformer.onnx`, `l4b_bond_flow_gnn.onnx`, `l6_chem_jev_lite.pt`, and `qwen3_4b_cond_lora/`) are hosted on Hugging Face Hub ([`Rickychem0701/orgchem-mech`](https://huggingface.co/Rickychem0701/orgchem-mech)) and synced via `scripts/hf_models_sync.py`:

```powershell
# Refresh local SHA256 manifest
python scripts/hf_models_sync.py manifest

# Download & SHA256-verify production weights
python scripts/hf_models_sync.py download --repo-id Rickychem0701/orgchem-mech

# Upload updated production weights (requires write token)
$env:HF_TOKEN = "hf_..."
python scripts/hf_models_sync.py upload --repo-id Rickychem0701/orgchem-mech
```

## Quick Start & Verification

All paths in the repository are relative to the project root (external datasets and optional local LLM caches can be overridden via environment variables such as `ORGCHEM_QWEN3_MODEL_DIR`, `ORGCHEM_BENCHMARK_RAW_DIR`, and `ORGCHEM_STRESS_SET_PATH`).

```powershell
# Run from the repository root
$env:PYTHONPATH = "src;.venv/Lib/site-packages"

# CLI usage
python -m orgchem_mech.cli predict -r "1-甲基环己烯" -c "HBr / ROOR"
python -m orgchem_mech.cli list-presets
python -m orgchem_mech.cli validate --preset sn2_inversion
python -m orgchem_mech.cli render --preset aldol_condensation -o out/aldol.svg
python -m orgchem_mech.cli serve --port 8000

# Full test suite & Tier-3 zero-leakage audit
python -m pytest --basetemp="out/tmp/pytest_run"
python scripts/audit_split_isolation.py
```

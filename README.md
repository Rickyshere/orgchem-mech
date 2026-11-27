# `orgchem-mech`

Quantum-chemical & electron-flow driven forward organic reaction and mechanism predictor (**QEM-Flow**), neuro-symbolic 6-Gate verifier, and publication-grade SVG curly-arrow renderer.

## Features

- **QEM-Flow 4-Layer Forward Reaction & Mechanism Prediction Engine**:
  1. **3D Extended Hückel Quantum & Conceptual DFT Layer (`chem/quantum_eht.py`)**: Uses RDKit's native 3D YAeHMOP Extended Hückel solver (`rdEHTTools`), Gasteiger partial charges, and `LewisGraph` lone-pair/vacancy topology to compute $E_{\text{HOMO}}$, $E_{\text{LUMO}}$, $\Delta E_{\text{gap}}$, chemical hardness $\eta$, global electrophilicity $\omega$, Boltzmann-weighted condensed Fukui indices ($f_k^-, f_k^+, f_k^0$), dual descriptor $\Delta f_k$, and steric accessibility.
  2. **Klopman–Salem & Condition-Aware Pathway Scorer (`chem/forward_predictor.py`)**: Evaluates Coulombic charge-controlled (hard-hard HSAB) and frontier-orbital FMO (soft-soft HSAB) perturbation terms across competing pathways ($S_N2$ vs $E2$ Saytzeff/Hofmann vs $S_N1$, Markovnikov + 1,2-hydride shift vs anti-Markovnikov radical/hydroboration, acidic vs basic epoxide opening, Baeyer–Villiger migratory aptitude, ortho/para/meta $S_E\text{Ar}$, Beckmann, Aldol).
  3. **Substrate-Specific Multi-Step Elementary Arrow Generation**: Executes transformations directly on the user's actual substrate molecule(s) and verifies every step through Dugundji–Ugi Bond-Electron (BE) matrix replay.
  4. **Quantum-Grounded Neuro-Symbolic LLM Closed Loop**: Injects `<quantum_electronic_priors>` into LLM prompts with 6-Gate self-correction and deterministic symbolic repair (`chem/symbolic_repair.py`).
- **`mechanism.spec.json` v2.1 Schema & 6-Gate Deterministic State Machine**:
  1. Electron-count integrality & SynKit `estimate_available_lone_pairs` checks.
  2. Endpoint existence & locality checks (`lone_pair`, `radical`, `bond`, `forming_bond_pivot`).
  3. Move ordering & coupled 1e fishhook group completeness.
  4. Lewis-Labeled Graph simultaneous replay + Dugundji-Ugi BE-matrix zero-sum verification + RDKit product matching.
  5. Heavy-atom, isotope, hydrogen, and charge balance plus `quality_v2` 6D scoring.
  6. Publication visual gate (`<= 3.5 * L_bond` span cap, collision-free Bezier trajectories, visible lone-pair sources).
- **Interactive Web Platform & `Ctrl + 1` Quantum Developer Drawer**:
  - React + Tailwind + Ketcher 2D structure sketcher with structured **Reactant + Conditions** forward prediction, competing pathway switcher, multi-step synthesis planner, and Lu Tao 9th Edition textbook catalog (167 reactions).

## Quick Start

```powershell
$env:PYTHONPATH="src"
.\.venv\Scripts\python.exe -m orgchem_mech.cli predict -r "1-甲基环己烯" -c "HBr / ROOR"
.\.venv\Scripts\python.exe -m orgchem_mech.cli list-presets
.\.venv\Scripts\python.exe -m orgchem_mech.cli validate --preset sn2_inversion
.\.venv\Scripts\python.exe -m orgchem_mech.cli render --preset aldol_condensation -o out\aldol.svg
.\.venv\Scripts\python.exe -m orgchem_mech.cli serve --port 8000
```

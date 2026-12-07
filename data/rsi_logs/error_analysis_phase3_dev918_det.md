# Error Analysis Report (`phase3_dev918_det`)

- **Suites**: suite_a, suite_b, fukuyama120_with_cond, suite_d, suite_e
- **Condition Mode**: `deterministic` | **Beam Search Only**: `True`
- **Samples**: 918 | **Elapsed**: 1566.3s
- **Pool Recall**: 677/918 (**73.75%**)
- **Top-4**: 640/918 (**69.72%**)
- **Top-1**: 490/918 (**53.38%**)
- **MechGate**: 917/918 (**99.89%**)
- **MechPlausibility AUROC**: 0.5945 (hit_mean=0.6288, miss_mean=0.5958)
- **Top-1 Calibration**: ECE=0.1551 | Brier=0.2403

## Outcome Breakdown

| Outcome Bucket | Count | Share (%) |
| --- | ---: | ---: |
| `joint_success` | 490 | 53.38% |
| `mech_gate_false_reject` | 0 | 0.00% |
| `top1_rank_error_in_top4` | 150 | 16.34% |
| `rank_error_outside_top4` | 37 | 4.03% |
| `pool_miss_cond_error` | 118 | 12.85% |
| `pool_miss_generation_gap` | 123 | 13.40% |

## Per-Reaction-Family Breakdown

| Reaction Family | N | Pool Hit (%) | Top-4 (%) | Top-1 (%) | Joint | MG Fail | Rank(2-4) | Rank(>4) | Miss(Cond) | Miss(Gen) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `reductive_amination` | 2 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 2 |
| `thiol_thio_reaction` | 81 | 66.7% | 59.3% | 39.5% | 32 | 0 | 16 | 6 | 15 | 12 |
| `deprotection_hydrolysis` | 4 | 50.0% | 50.0% | 0.0% | 0 | 0 | 2 | 0 | 0 | 2 |
| `cross_coupling_organometallic` | 25 | 20.0% | 20.0% | 16.0% | 4 | 0 | 1 | 0 | 0 | 20 |
| `multistep_tandem` | 67 | 25.4% | 22.4% | 16.4% | 11 | 0 | 4 | 2 | 0 | 50 |
| `acyl_substitution_condensation` | 237 | 84.4% | 81.0% | 65.8% | 156 | 0 | 36 | 8 | 26 | 11 |
| `nucleophilic_substitution` | 87 | 89.7% | 81.6% | 66.7% | 58 | 0 | 13 | 7 | 9 | 0 |
| `nucleophilic_addition` | 133 | 87.2% | 84.2% | 64.7% | 86 | 0 | 26 | 4 | 13 | 4 |
| `elimination_dehydration` | 75 | 81.3% | 78.7% | 57.3% | 43 | 0 | 16 | 2 | 13 | 1 |
| `cyclization_pericyclic` | 65 | 41.5% | 38.5% | 27.7% | 18 | 0 | 7 | 2 | 25 | 13 |
| `rearrangement_isomerization` | 24 | 66.7% | 58.3% | 45.8% | 11 | 0 | 3 | 2 | 6 | 2 |
| `redox_oxidation_reduction` | 2 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 2 |
| `other` | 116 | 87.1% | 83.6% | 61.2% | 71 | 0 | 26 | 4 | 11 | 4 |

## Top Condition Conflicts / Missed Reagent Motifs

### Condition Conflicts
- `empty_condition`: 691
- `unparsed_reagent_text`: 15
- `low_conf:0.40`: 13

### Unparsed Reagent Tokens on Pool Misses
- `Polar solvent (e.g.`: 1
- `water`: 1
- `ethanol)`: 1
- `Reagents in reactants_smiles`: 1
- `t-BuO-`: 1
- `acid`: 1
- `Base`: 1

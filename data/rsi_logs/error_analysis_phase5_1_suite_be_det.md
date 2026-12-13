# Error Analysis Report (`phase5_1_suite_be_det`)

- **Suites**: suite_b, suite_e
- **Condition Mode**: `deterministic` | **Beam Search Only**: `True`
- **Samples**: 300 | **Elapsed**: 533.7s
- **Pool Recall**: 259/300 (**86.33%**)
- **Top-4**: 238/300 (**79.33%**)
- **Top-1**: 175/300 (**58.33%**)
- **MechGate**: 300/300 (**100.00%**)
- **MechPlausibility AUROC**: 0.6339 (hit_mean=0.6215, miss_mean=0.5795)
- **Top-1 Calibration**: ECE=0.0896 | Brier=0.2141

## Outcome Breakdown

| Outcome Bucket | Count | Share (%) |
| --- | ---: | ---: |
| `joint_success` | 175 | 58.33% |
| `mech_gate_false_reject` | 0 | 0.00% |
| `top1_rank_error_in_top4` | 63 | 21.00% |
| `rank_error_outside_top4` | 21 | 7.00% |
| `pool_miss_cond_error` | 39 | 13.00% |
| `pool_miss_generation_gap` | 2 | 0.67% |

## Per-Reaction-Family Breakdown

| Reaction Family | N | Pool Hit (%) | Top-4 (%) | Top-1 (%) | Joint | MG Fail | Rank(2-4) | Rank(>4) | Miss(Cond) | Miss(Gen) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `thiol_thio_reaction` | 30 | 76.7% | 63.3% | 30.0% | 9 | 0 | 10 | 4 | 7 | 0 |
| `acyl_substitution_condensation` | 68 | 88.2% | 86.8% | 63.2% | 43 | 0 | 16 | 1 | 7 | 1 |
| `nucleophilic_substitution` | 40 | 95.0% | 80.0% | 65.0% | 26 | 0 | 6 | 6 | 2 | 0 |
| `nucleophilic_addition` | 66 | 87.9% | 78.8% | 60.6% | 40 | 0 | 12 | 6 | 8 | 0 |
| `elimination_dehydration` | 29 | 82.8% | 79.3% | 69.0% | 20 | 0 | 3 | 1 | 5 | 0 |
| `cyclization_pericyclic` | 14 | 71.4% | 64.3% | 50.0% | 7 | 0 | 2 | 1 | 3 | 1 |
| `rearrangement_isomerization` | 2 | 100.0% | 50.0% | 50.0% | 1 | 0 | 0 | 1 | 0 | 0 |
| `other` | 51 | 86.3% | 84.3% | 56.9% | 29 | 0 | 14 | 1 | 7 | 0 |

## Top Condition Conflicts / Missed Reagent Motifs

### Condition Conflicts
- `empty_condition`: 269

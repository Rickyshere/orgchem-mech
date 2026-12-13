# Error Analysis Report (`phase5_suite_be_det`)

- **Suites**: suite_b, suite_e
- **Condition Mode**: `deterministic` | **Beam Search Only**: `True`
- **Samples**: 300 | **Elapsed**: 546.6s
- **Pool Recall**: 260/300 (**86.67%**)
- **Top-4**: 238/300 (**79.33%**)
- **Top-1**: 173/300 (**57.67%**)
- **MechGate**: 300/300 (**100.00%**)
- **MechPlausibility AUROC**: 0.6256 (hit_mean=0.6193, miss_mean=0.5808)
- **Top-1 Calibration**: ECE=0.1051 | Brier=0.2141

## Outcome Breakdown

| Outcome Bucket | Count | Share (%) |
| --- | ---: | ---: |
| `joint_success` | 173 | 57.67% |
| `mech_gate_false_reject` | 0 | 0.00% |
| `top1_rank_error_in_top4` | 65 | 21.67% |
| `rank_error_outside_top4` | 22 | 7.33% |
| `pool_miss_cond_error` | 38 | 12.67% |
| `pool_miss_generation_gap` | 2 | 0.67% |

## Per-Reaction-Family Breakdown

| Reaction Family | N | Pool Hit (%) | Top-4 (%) | Top-1 (%) | Joint | MG Fail | Rank(2-4) | Rank(>4) | Miss(Cond) | Miss(Gen) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `thiol_thio_reaction` | 30 | 76.7% | 63.3% | 26.7% | 8 | 0 | 11 | 4 | 7 | 0 |
| `acyl_substitution_condensation` | 68 | 88.2% | 86.8% | 61.8% | 42 | 0 | 17 | 1 | 7 | 1 |
| `nucleophilic_substitution` | 40 | 95.0% | 80.0% | 65.0% | 26 | 0 | 6 | 6 | 2 | 0 |
| `nucleophilic_addition` | 66 | 87.9% | 78.8% | 60.6% | 40 | 0 | 12 | 6 | 8 | 0 |
| `elimination_dehydration` | 29 | 82.8% | 79.3% | 65.5% | 19 | 0 | 4 | 1 | 5 | 0 |
| `cyclization_pericyclic` | 14 | 71.4% | 64.3% | 50.0% | 7 | 0 | 2 | 1 | 3 | 1 |
| `rearrangement_isomerization` | 2 | 100.0% | 50.0% | 50.0% | 1 | 0 | 0 | 1 | 0 | 0 |
| `other` | 51 | 88.2% | 84.3% | 58.8% | 30 | 0 | 13 | 2 | 6 | 0 |

## Top Condition Conflicts / Missed Reagent Motifs

### Condition Conflicts
- `empty_condition`: 269

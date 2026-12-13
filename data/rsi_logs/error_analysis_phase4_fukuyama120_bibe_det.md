# Error Analysis Report (`phase4_fukuyama120_bibe_det`)

- **Suites**: fukuyama120_with_cond
- **Condition Mode**: `deterministic` | **Beam Search Only**: `True`
- **Samples**: 120 | **Elapsed**: 254.4s
- **Pool Recall**: 27/120 (**22.50%**)
- **Top-4**: 23/120 (**19.17%**)
- **Top-1**: 13/120 (**10.83%**)
- **MechGate**: 120/120 (**100.00%**)
- **MechPlausibility AUROC**: 0.6362 (hit_mean=0.6780, miss_mean=0.6293)
- **Top-1 Calibration**: ECE=0.5405 | Brier=0.4097

## Outcome Breakdown

| Outcome Bucket | Count | Share (%) |
| --- | ---: | ---: |
| `joint_success` | 13 | 10.83% |
| `mech_gate_false_reject` | 0 | 0.00% |
| `top1_rank_error_in_top4` | 10 | 8.33% |
| `rank_error_outside_top4` | 4 | 3.33% |
| `pool_miss_cond_error` | 0 | 0.00% |
| `pool_miss_generation_gap` | 93 | 77.50% |

## Per-Reaction-Family Breakdown

| Reaction Family | N | Pool Hit (%) | Top-4 (%) | Top-1 (%) | Joint | MG Fail | Rank(2-4) | Rank(>4) | Miss(Cond) | Miss(Gen) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `reductive_amination` | 2 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 2 |
| `thiol_thio_reaction` | 10 | 10.0% | 10.0% | 0.0% | 0 | 0 | 1 | 0 | 0 | 9 |
| `deprotection_hydrolysis` | 3 | 33.3% | 33.3% | 0.0% | 0 | 0 | 1 | 0 | 0 | 2 |
| `cross_coupling_organometallic` | 20 | 10.0% | 5.0% | 5.0% | 1 | 0 | 0 | 1 | 0 | 18 |
| `multistep_tandem` | 66 | 31.8% | 27.3% | 16.7% | 11 | 0 | 7 | 3 | 0 | 45 |
| `acyl_substitution_condensation` | 6 | 33.3% | 33.3% | 16.7% | 1 | 0 | 1 | 0 | 0 | 4 |
| `elimination_dehydration` | 1 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 1 |
| `cyclization_pericyclic` | 11 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 11 |
| `other` | 1 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 1 |

## Top Condition Conflicts / Missed Reagent Motifs

### Condition Conflicts
- `unparsed_reagent_text`: 1

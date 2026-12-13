# Error Analysis Report (`rcmmr_off_probe`)

- **Suites**: fukuyama120_with_cond
- **Condition Mode**: `deterministic` | **Beam Search Only**: `True`
- **Samples**: 12 | **Elapsed**: 33.4s
- **Pool Recall**: 5/12 (**41.67%**)
- **Top-4**: 5/12 (**41.67%**)
- **Top-1**: 1/12 (**8.33%**)
- **MechGate**: 12/12 (**100.00%**)
- **MechPlausibility AUROC**: 1.0000 (hit_mean=0.7911, miss_mean=0.6304)
- **Top-1 Calibration**: ECE=0.5207 | Brier=0.3593

## Outcome Breakdown

| Outcome Bucket | Count | Share (%) |
| --- | ---: | ---: |
| `joint_success` | 1 | 8.33% |
| `mech_gate_false_reject` | 0 | 0.00% |
| `top1_rank_error_in_top4` | 4 | 33.33% |
| `rank_error_outside_top4` | 0 | 0.00% |
| `pool_miss_cond_error` | 0 | 0.00% |
| `pool_miss_generation_gap` | 7 | 58.33% |

## Per-Reaction-Family Breakdown

| Reaction Family | N | Pool Hit (%) | Top-4 (%) | Top-1 (%) | Joint | MG Fail | Rank(2-4) | Rank(>4) | Miss(Cond) | Miss(Gen) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `thiol_thio_reaction` | 1 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 1 |
| `cross_coupling_organometallic` | 1 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 1 |
| `multistep_tandem` | 9 | 44.4% | 44.4% | 11.1% | 1 | 0 | 3 | 0 | 0 | 5 |
| `cyclization_pericyclic` | 1 | 100.0% | 100.0% | 0.0% | 0 | 0 | 1 | 0 | 0 | 0 |

## Top Condition Conflicts / Missed Reagent Motifs

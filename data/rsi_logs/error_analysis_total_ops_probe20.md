# Error Analysis Report (`total_ops_probe20`)

- **Suites**: fukuyama120_with_cond
- **Condition Mode**: `deterministic` | **Beam Search Only**: `True`
- **Samples**: 20 | **Elapsed**: 53.0s
- **Pool Recall**: 6/20 (**30.00%**)
- **Top-4**: 5/20 (**25.00%**)
- **Top-1**: 2/20 (**10.00%**)
- **MechGate**: 20/20 (**100.00%**)
- **MechPlausibility AUROC**: 0.8611 (hit_mean=0.7379, miss_mean=0.6318)
- **Top-1 Calibration**: ECE=0.4573 | Brier=0.2897

## Outcome Breakdown

| Outcome Bucket | Count | Share (%) |
| --- | ---: | ---: |
| `joint_success` | 2 | 10.00% |
| `mech_gate_false_reject` | 0 | 0.00% |
| `top1_rank_error_in_top4` | 3 | 15.00% |
| `rank_error_outside_top4` | 1 | 5.00% |
| `pool_miss_cond_error` | 0 | 0.00% |
| `pool_miss_generation_gap` | 14 | 70.00% |

## Per-Reaction-Family Breakdown

| Reaction Family | N | Pool Hit (%) | Top-4 (%) | Top-1 (%) | Joint | MG Fail | Rank(2-4) | Rank(>4) | Miss(Cond) | Miss(Gen) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `thiol_thio_reaction` | 2 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 2 |
| `cross_coupling_organometallic` | 4 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 4 |
| `multistep_tandem` | 13 | 46.1% | 38.5% | 15.4% | 2 | 0 | 3 | 1 | 0 | 7 |
| `cyclization_pericyclic` | 1 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 1 |

## Top Condition Conflicts / Missed Reagent Motifs

# Error Analysis Report (`total_ops_probe10`)

- **Suites**: fukuyama120_with_cond
- **Condition Mode**: `deterministic` | **Beam Search Only**: `True`
- **Samples**: 10 | **Elapsed**: 31.5s
- **Pool Recall**: 0/10 (**0.00%**)
- **Top-4**: 0/10 (**0.00%**)
- **Top-1**: 0/10 (**0.00%**)
- **MechGate**: 10/10 (**100.00%**)
- **MechPlausibility AUROC**: 0.5000 (hit_mean=0.0000, miss_mean=0.6347)
- **Top-1 Calibration**: ECE=0.5420 | Brier=0.3363

## Outcome Breakdown

| Outcome Bucket | Count | Share (%) |
| --- | ---: | ---: |
| `joint_success` | 0 | 0.00% |
| `mech_gate_false_reject` | 0 | 0.00% |
| `top1_rank_error_in_top4` | 0 | 0.00% |
| `rank_error_outside_top4` | 0 | 0.00% |
| `pool_miss_cond_error` | 0 | 0.00% |
| `pool_miss_generation_gap` | 10 | 100.00% |

## Per-Reaction-Family Breakdown

| Reaction Family | N | Pool Hit (%) | Top-4 (%) | Top-1 (%) | Joint | MG Fail | Rank(2-4) | Rank(>4) | Miss(Cond) | Miss(Gen) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `thiol_thio_reaction` | 1 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 1 |
| `cross_coupling_organometallic` | 1 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 1 |
| `multistep_tandem` | 7 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 7 |
| `cyclization_pericyclic` | 1 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 1 |

## Top Condition Conflicts / Missed Reagent Motifs

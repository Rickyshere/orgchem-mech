# Error Analysis Report (`phase5_1_fukuyama120_det`)

- **Suites**: fukuyama120_with_cond
- **Condition Mode**: `deterministic` | **Beam Search Only**: `True`
- **Samples**: 120 | **Elapsed**: 266.1s
- **Pool Recall**: 32/120 (**26.67%**)
- **Top-4**: 28/120 (**23.33%**)
- **Top-1**: 13/120 (**10.83%**)
- **MechGate**: 120/120 (**100.00%**)
- **MechPlausibility AUROC**: 0.6229 (hit_mean=0.6667, miss_mean=0.6286)
- **Top-1 Calibration**: ECE=0.5308 | Brier=0.3945

## Outcome Breakdown

| Outcome Bucket | Count | Share (%) |
| --- | ---: | ---: |
| `joint_success` | 13 | 10.83% |
| `mech_gate_false_reject` | 0 | 0.00% |
| `top1_rank_error_in_top4` | 15 | 12.50% |
| `rank_error_outside_top4` | 4 | 3.33% |
| `pool_miss_cond_error` | 1 | 0.83% |
| `pool_miss_generation_gap` | 87 | 72.50% |

## Per-Reaction-Family Breakdown

| Reaction Family | N | Pool Hit (%) | Top-4 (%) | Top-1 (%) | Joint | MG Fail | Rank(2-4) | Rank(>4) | Miss(Cond) | Miss(Gen) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `reductive_amination` | 2 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 2 |
| `thiol_thio_reaction` | 10 | 10.0% | 0.0% | 0.0% | 0 | 0 | 0 | 1 | 0 | 9 |
| `deprotection_hydrolysis` | 3 | 33.3% | 33.3% | 0.0% | 0 | 0 | 1 | 0 | 0 | 2 |
| `cross_coupling_organometallic` | 20 | 25.0% | 20.0% | 5.0% | 1 | 0 | 3 | 1 | 0 | 15 |
| `multistep_tandem` | 66 | 30.3% | 28.8% | 15.2% | 10 | 0 | 9 | 1 | 1 | 45 |
| `acyl_substitution_condensation` | 6 | 33.3% | 33.3% | 16.7% | 1 | 0 | 1 | 0 | 0 | 4 |
| `elimination_dehydration` | 1 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 1 |
| `cyclization_pericyclic` | 11 | 27.3% | 18.2% | 9.1% | 1 | 0 | 1 | 1 | 0 | 8 |
| `other` | 1 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 1 |

## Top Condition Conflicts / Missed Reagent Motifs

### Condition Conflicts
- `unparsed_reagent_text`: 1

### Unparsed Reagent Tokens on Pool Misses
- `Hg(OTf)2`: 1
- `MeCN-CH2Cl2`: 1

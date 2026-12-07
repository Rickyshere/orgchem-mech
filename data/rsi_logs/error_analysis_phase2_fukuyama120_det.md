# Error Analysis Report (`phase2_fukuyama120_det`)

- **Suites**: fukuyama120_with_cond
- **Condition Mode**: `deterministic` | **Beam Search Only**: `True`
- **Samples**: 120 | **Elapsed**: 254.5s
- **Pool Recall**: 22/120 (**18.33%**)
- **Top-4**: 20/120 (**16.67%**)
- **Top-1**: 12/120 (**10.00%**)
- **MechGate**: 120/120 (**100.00%**)

## Outcome Breakdown

| Outcome Bucket | Count | Share (%) |
| --- | ---: | ---: |
| `joint_success` | 12 | 10.00% |
| `mech_gate_false_reject` | 0 | 0.00% |
| `top1_rank_error_in_top4` | 8 | 6.67% |
| `rank_error_outside_top4` | 2 | 1.67% |
| `pool_miss_cond_error` | 1 | 0.83% |
| `pool_miss_generation_gap` | 97 | 80.83% |

## Per-Reaction-Family Breakdown

| Reaction Family | N | Pool Hit (%) | Top-4 (%) | Top-1 (%) | Joint | MG Fail | Rank(2-4) | Rank(>4) | Miss(Cond) | Miss(Gen) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `reductive_amination` | 2 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 2 |
| `thiol_thio_reaction` | 10 | 10.0% | 0.0% | 0.0% | 0 | 0 | 0 | 1 | 0 | 9 |
| `deprotection_hydrolysis` | 3 | 33.3% | 33.3% | 0.0% | 0 | 0 | 1 | 0 | 0 | 2 |
| `cross_coupling_organometallic` | 20 | 10.0% | 10.0% | 5.0% | 1 | 0 | 1 | 0 | 0 | 18 |
| `multistep_tandem` | 66 | 24.2% | 22.7% | 15.2% | 10 | 0 | 5 | 1 | 1 | 49 |
| `acyl_substitution_condensation` | 6 | 33.3% | 33.3% | 16.7% | 1 | 0 | 1 | 0 | 0 | 4 |
| `elimination_dehydration` | 1 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 1 |
| `cyclization_pericyclic` | 11 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 11 |
| `other` | 1 | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | 0 | 1 |

## Top Condition Conflicts / Missed Reagent Motifs

### Condition Conflicts
- `unparsed_reagent_text`: 1

### Unparsed Reagent Tokens on Pool Misses
- `Hg(OTf)2`: 1
- `MeCN-CH2Cl2`: 1

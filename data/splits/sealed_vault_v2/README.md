# Locked Final Test Vault v2 (`sealed_vault_v2`)

This directory contains **strictly locked, globally unseen final evaluation benchmarks** created under the 3-Tier evaluation separation protocol:

- **Tier 1 (Training / OOF / Aux)**: L4, L5, L4c, Qwen3-4B QLoRA, `jev_10x_oof_pool.jsonl`, `rsi_train_pool[:400]`
- **Tier 2 (Dev / Diagnostic)**: Old 918 suites (`blind_test_300` + `blind_suite_b..e`), `RSI-Holdout[400:500]`, `NL-Cond-Bench (180)`
- **Tier 3 (`sealed_vault_v2/`, Locked)**: Used **only once** at the end of a development cycle after all architecture, hyperparameter, and model-selection decisions are frozen on Tier 2.

## Protocol Rules
1. **NEVER** train, tune, mine hard negatives, or inspect individual failure cases from `sealed_vault_v2/`.
2. Every future training corpus builder MUST call `build_sealed_forbidden()`, which permanently registers all files in `sealed_vault_v2/`.
3. Run evaluation only via `scripts/eval_sealed_vault_v2.py`, which appends a tamper-evident entry to `data/rsi_logs/vault_v2_eval_ledger.jsonl`.

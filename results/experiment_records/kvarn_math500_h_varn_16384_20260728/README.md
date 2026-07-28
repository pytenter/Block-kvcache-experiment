# KVarN MATH-500 H/VarN Ablation, max_new_tokens=16384

This record contains the completed five-method KVarN/Hadamard/VarN ablation on
MATH-500 with Qwen3-4B and thinking mode enabled.

Date: 2026-07-28

Included methods:

- FP16 baseline: 461/500 = 92.20%
- K2V2 plain: 454/500 = 90.80%
- K2V2 Hadamard only: 453/500 = 90.60%
- K2V2 VarN only: 452/500 = 90.40%
- K2V2 KVarN: 453/500 = 90.60%

Included artifacts:

- `summary.json`: aggregate metrics, pairwise comparisons, fairness checks
- `token_statistics.json`: generation-token and throughput statistics
- `pairwise_contingency.json`: paired correctness contingency tables
- `{method}.json`: method-level summaries with per-sample records

Not included:

- shard-level duplicate summaries and `*_samples.jsonl` files
- model weights, caches, virtual environments, or raw logs
- older 8192-token KVarN artifacts already present on the remote
  `agent/kvarn-math500-full-results` branch

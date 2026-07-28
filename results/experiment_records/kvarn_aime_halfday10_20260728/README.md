# KVarN AIME24/AIME25 Halfday10 Validation

This record contains the fixed 10-question validation subset for AIME24 and
AIME25 with Qwen3-4B, five methods, seed 42, and max_new_tokens=32768.

Date: 2026-07-28

Results:

| Dataset | FP16 | K2V2 plain | Hadamard only | VarN only | KVarN |
|---|---:|---:|---:|---:|---:|
| AIME24 | 7/10 | 7/10 | 6/10 | 8/10 | 8/10 |
| AIME25 | 6/10 | 5/10 | 6/10 | 6/10 | 6/10 |

Included artifacts:

- `subset_manifest.json`: fixed subset indices and sample IDs
- `aime24_summary.json`, `aime25_summary.json`,
  `aime24_aime25_combined_summary.json`: aggregate metrics
- `{benchmark}_{method}_seed42.json`: method-level summaries with per-sample
  records

Not included:

- `*.jsonl` duplicate sample streams
- the currently running larger AIME full seed-42 run
- model weights, caches, virtual environments, or raw logs

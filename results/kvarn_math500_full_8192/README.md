# KVarN MATH-500 8192-token Results

This directory replaces the earlier `results/kvarn_math500_full/` 512-token run, whose outputs were dominated by length truncation and should not be used for task-quality comparison.

Protocol summary:

- Dataset: MATH-500, dataset_index 0..499
- Model: Qwen/Qwen3-4B local checkpoint
- Thinking mode: enabled through chat template
- Generation: max_tokens=8192, temperature=0.6, top_p=0.95, top_k=20, seed=42
- Methods: FP16 baseline, KVarN K4V2, K2V2 FP16meta, K2V2 FP8meta candidate
- Full run parallelism: 8 GPUs, two 250-sample shards per method

Main outputs:

- `summary.json`
- `token_statistics.json`
- `pairwise_contingency.json`
- `protocol_manifest.json`
- merged per-method `*_samples.jsonl`
- per-shard `*_shard*.json` and `*_shard*_samples.jsonl`

FP8 metadata remains `PAPER_FP8_FORMAT_UNCONFIRMED:e4m3fn_uint8_candidate`.

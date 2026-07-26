# KVarN MATH-500 Full 500-Sample Acceptance

This directory contains the uploaded artifacts from the KVarN reproduction run performed under `/data/zypan/kvarn-repro`.

Scope: complete local MATH-500 test set, 500 rows, `dataset_index=0..499`, no shuffling.

Dataset SHA256: `28bc6670b1b24c125a4ce4fee4686745baf3506d79ae76f5054c3d74c49498b7`

## Results

| Method | Correct/Success | Accuracy | Wilson 95% CI | Runtime |
|---|---:|---:|---:|---:|
| FP16 KV Cache baseline | 86/500 | 0.172 | [0.141, 0.208] | 665.0s |
| KVarN K4V2 | 92/500 | 0.184 | [0.152, 0.220] | 1234.2s |
| K2V2 FP16meta | 95/500 | 0.190 | [0.158, 0.227] | 1193.3s |
| K2V2 FP8meta | 92/500 | 0.184 | [0.152, 0.220] | 1281.7s |

## Files

- `summary.json`: aggregate machine-checkable summary, validation, pairwise correctness, backend evidence, and artifact metadata.
- `*_samples.jsonl`: per-sample outputs for each method.
- `first50_regression_check.json`: exact regression check against the previous fixed 50-row run.
- `dataset_check.json`: dataset count, SHA256, and first-50 sample ID checks.
- `../../logs/kvarn_math500_full/`: raw execution logs, command records, process PIDs/exit codes, and final `nvidia-smi`.
- `../../reports/kvarn/kvarn_math500_full_reproduction_report.md`: human-readable report.
- `../../scripts/kvarn/`: launcher and runner used for this run.

Important caveat: K2V2 FP8meta remains `PAPER_FP8_FORMAT_UNCONFIRMED:e4m3fn_uint8_candidate`; this is a candidate metadata layout, not a confirmed exact paper FP8 metadata format.

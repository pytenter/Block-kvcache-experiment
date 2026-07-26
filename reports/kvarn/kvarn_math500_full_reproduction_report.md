# KVarN MATH-500 Full Reproduction Acceptance

This is a full 500-row code-path acceptance run on MATH-500 for the current KVarN reproduction implementation. It does not claim paper-level statistical reproduction.

## Scope

- Project root: `/data/zypan/kvarn-repro`
- Outer commit before run: `5d11c67060d2824eb3b81c3fcc6c4e37ab32782c`
- Inner KVarN branch/commit: `repro/kvarn-k2v2-fp8meta` / `e6dbd0fc930d3cead936150ea5b1873dd9799d1b`
- Dataset: `/data/zypan/kvarn-repro/datasets/math500/test.jsonl`
- Dataset SHA256: `28bc6670b1b24c125a4ce4fee4686745baf3506d79ae76f5054c3d74c49498b7`
- Row count and coverage: 500 rows, coverage 0..499 = True
- First-50 sample IDs match previous fixed run: True

## GPU Mapping and Commands

- FP16 KV Cache baseline: physical GPU 4; `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 /data/zypan/kvarn-repro/envs/kvarn/bin/python /data/zypan/kvarn-repro/bench/bench_math500_kvarn_50.py --method fp16 --model /data/zypan/kvarn-repro/models/Qwen3-4B --dataset /data/zypan/kvarn-repro/datasets/math500/test.jsonl --output /data/zypan/kvarn-repro/results/math500_full/baseline.json --samples-output /data/zypan/kvarn-repro/results/math500_full/baseline_samples.jsonl --max-samples 500 --seed 42 --max-tokens 512 --temperature 0.0 --top-p 1.0 --top-k -1 --gpu-memory-utilization 0.80 --batch-size 10`
- KVarN K4V2: physical GPU 5; `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=5 /data/zypan/kvarn-repro/envs/kvarn/bin/python /data/zypan/kvarn-repro/bench/bench_math500_kvarn_50.py --method k4v2 --model /data/zypan/kvarn-repro/models/Qwen3-4B --dataset /data/zypan/kvarn-repro/datasets/math500/test.jsonl --output /data/zypan/kvarn-repro/results/math500_full/k4v2.json --samples-output /data/zypan/kvarn-repro/results/math500_full/k4v2_samples.jsonl --max-samples 500 --seed 42 --max-tokens 512 --temperature 0.0 --top-p 1.0 --top-k -1 --gpu-memory-utilization 0.80 --batch-size 10`
- K2V2 FP16meta: physical GPU 6; `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6 /data/zypan/kvarn-repro/envs/kvarn/bin/python /data/zypan/kvarn-repro/bench/bench_math500_kvarn_50.py --method k2v2_fp16meta --model /data/zypan/kvarn-repro/models/Qwen3-4B --dataset /data/zypan/kvarn-repro/datasets/math500/test.jsonl --output /data/zypan/kvarn-repro/results/math500_full/k2v2_fp16meta.json --samples-output /data/zypan/kvarn-repro/results/math500_full/k2v2_fp16meta_samples.jsonl --max-samples 500 --seed 42 --max-tokens 512 --temperature 0.0 --top-p 1.0 --top-k -1 --gpu-memory-utilization 0.80 --batch-size 10`
- K2V2 FP8meta: physical GPU 7; `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 /data/zypan/kvarn-repro/envs/kvarn/bin/python /data/zypan/kvarn-repro/bench/bench_math500_kvarn_50.py --method k2v2_fp8meta --model /data/zypan/kvarn-repro/models/Qwen3-4B --dataset /data/zypan/kvarn-repro/datasets/math500/test.jsonl --output /data/zypan/kvarn-repro/results/math500_full/k2v2_fp8meta.json --samples-output /data/zypan/kvarn-repro/results/math500_full/k2v2_fp8meta_samples.jsonl --max-samples 500 --seed 42 --max-tokens 512 --temperature 0.0 --top-p 1.0 --top-k -1 --gpu-memory-utilization 0.80 --batch-size 10`

## Results

| Method | Cache dtype | Correct/Success | Accuracy | Wilson 95% CI | Failures | Runtime | Avg prompt toks | Avg gen toks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16 KV Cache baseline | `auto` | 86/500 | 0.172 | [0.141, 0.208] | 0 | 665.0s | 78.9 | 512.0 |
| KVarN K4V2 | `kvarn_k4v2_g128` | 92/500 | 0.184 | [0.152, 0.220] | 0 | 1234.2s | 78.9 | 512.0 |
| K2V2 FP16meta | `kvarn_k2v2_g128_fp16meta` | 95/500 | 0.190 | [0.158, 0.227] | 0 | 1193.3s | 78.9 | 512.0 |
| K2V2 FP8meta | `kvarn_k2v2_g128_fp8meta` | 92/500 | 0.184 | [0.152, 0.220] | 0 | 1281.7s | 78.9 | 512.0 |

Baseline dtype evidence: `logs/math500_full/baseline.log` records `dtype=torch.float16` and `kv_cache_dtype=auto`; in this configuration auto KV cache follows the model dtype, so the baseline is reported as FP16 KV Cache baseline.

## Correct Sample IDs

- FP16 KV Cache baseline correct sample IDs (86): `[6, 9, 16, 35, 37, 40, 42, 45, 47, 62, 65, 67, 69, 76, 77, 79, 91, 105, 111, 115, 116, 117, 132, 133, 135, 139, 140, 144, 148, 161, 167, 175, 187, 191, 196, 207, 211, 215, 216, 218, 226, 234, 243, 244, 246, 259, 262, 268, 269, 276, 288, 302, 310, 325, 329, 332, 337, 341, 342, 345, 353, 354, 363, 369, 370, 374, 375, 395, 396, 397, 403, 406, 417, 427, 434, 438, 441, 443, 453, 455, 457, 477, 479, 480, 489, 492]`
- KVarN K4V2 correct sample IDs (92): `[3, 6, 9, 16, 17, 29, 35, 37, 42, 45, 47, 49, 56, 59, 62, 65, 67, 69, 76, 77, 79, 81, 91, 105, 115, 116, 132, 133, 135, 136, 139, 140, 144, 145, 148, 150, 161, 182, 187, 191, 196, 207, 208, 211, 215, 218, 226, 234, 238, 243, 246, 254, 259, 262, 268, 269, 275, 283, 310, 317, 319, 321, 325, 329, 337, 341, 342, 345, 350, 353, 354, 363, 367, 369, 374, 375, 378, 404, 406, 415, 427, 434, 438, 441, 443, 447, 453, 455, 465, 479, 489, 492]`
- K2V2 FP16meta correct sample IDs (95): `[3, 5, 9, 13, 16, 17, 28, 32, 35, 37, 38, 42, 45, 47, 49, 56, 58, 59, 65, 67, 69, 76, 79, 81, 83, 91, 98, 105, 107, 117, 121, 130, 132, 135, 140, 142, 145, 148, 161, 173, 182, 187, 208, 211, 213, 215, 216, 218, 229, 234, 244, 246, 254, 262, 268, 269, 289, 291, 302, 311, 314, 321, 325, 337, 341, 345, 353, 354, 357, 363, 374, 379, 391, 405, 406, 411, 415, 417, 427, 429, 434, 438, 441, 443, 447, 453, 455, 463, 465, 468, 479, 480, 487, 489, 492]`
- K2V2 FP8meta correct sample IDs (92): `[3, 6, 9, 13, 16, 30, 35, 37, 38, 42, 47, 54, 55, 56, 58, 65, 67, 69, 77, 79, 81, 88, 91, 116, 117, 121, 123, 132, 133, 136, 140, 148, 150, 161, 173, 180, 182, 187, 207, 208, 211, 213, 215, 216, 218, 226, 234, 238, 243, 246, 259, 262, 265, 268, 311, 314, 319, 321, 325, 329, 337, 342, 344, 345, 350, 353, 357, 363, 367, 369, 374, 378, 379, 391, 406, 415, 417, 427, 429, 434, 438, 453, 455, 463, 465, 468, 474, 479, 480, 487, 489, 492]`
- All four methods correct (38): `[9, 16, 35, 37, 42, 47, 65, 67, 69, 79, 91, 132, 140, 148, 161, 187, 211, 215, 218, 234, 246, 262, 268, 325, 337, 345, 353, 363, 374, 406, 427, 434, 438, 453, 455, 479, 489, 492]`
- All four methods wrong (351): count 351

## Pairwise Correctness Contingency

| Pair | Both correct | A correct/B wrong | A wrong/B correct | Both wrong |
|---|---:|---:|---:|---:|
| `baseline_vs_k4v2` | 66 | 20 | 26 | 388 |
| `baseline_vs_k2v2_fp16meta` | 53 | 33 | 42 | 372 |
| `baseline_vs_k2v2_fp8meta` | 53 | 33 | 39 | 375 |
| `k4v2_vs_k2v2_fp16meta` | 61 | 31 | 34 | 374 |
| `k4v2_vs_k2v2_fp8meta` | 64 | 28 | 28 | 380 |
| `k2v2_fp16meta_vs_k2v2_fp8meta` | 65 | 30 | 27 | 378 |

## K2V2 FP16meta vs FP8meta Consistency

- raw_output_exact_match_count: 4
- extracted_answer_exact_match_count: 42
- correctness_match_count: 443
- both_correct_count: 65
- fp16meta_correct_fp8meta_wrong_count: 30
- fp16meta_wrong_fp8meta_correct_count: 27

## First-50 Regression

- All methods exact on compared fields: True
- baseline: exact=True, mismatches=0
- k4v2: exact=True, mismatches=0
- k2v2_fp16meta: exact=True, mismatches=0
- k2v2_fp8meta: exact=True, mismatches=0

## Backend and Runtime Evidence

- `logs/math500_full/baseline.log:21` confirms `Using FLASH_ATTN attention backend ...`.
- `logs/math500_full/k4v2.log:23`, `logs/math500_full/k2v2_fp16meta.log:23`, and `logs/math500_full/k2v2_fp8meta.log:23` confirm `Using KVARN attention backend out of potential backends: ['KVARN']`.
- Existing 50-run precheck debug JSONs record nonzero quantized/store/decode counts for K2V2 FP16meta and FP8meta.
- Runtime binary SHA256 unchanged vs 50-run: True
- Inner KVarN diff empty: True
- Final lingering compute process: False
- Project commands used only physical GPUs 4, 5, 6, 7. A mid-run check observed an unrelated user `yhwu` process on GPU 3; final `nvidia-smi` has no compute processes.

## Artifacts

- `/data/zypan/kvarn-repro/results/math500_full/baseline.json`
- `/data/zypan/kvarn-repro/results/math500_full/k4v2.json`
- `/data/zypan/kvarn-repro/results/math500_full/k2v2_fp16meta.json`
- `/data/zypan/kvarn-repro/results/math500_full/k2v2_fp8meta.json`
- `/data/zypan/kvarn-repro/results/math500_full/summary.json`
- `/data/zypan/kvarn-repro/results/math500_full/first50_regression_check.json`
- `/data/zypan/kvarn-repro/logs/math500_full/commands_executed.txt`
- `/data/zypan/kvarn-repro/logs/math500_full/process_exit_codes.json`
- `/data/zypan/kvarn-repro/logs/math500_full/launcher.log`
- `/data/zypan/kvarn-repro/reports/binary_sha256_after_math500_full.txt`

## Unresolved Issues

- FP8 metadata format remains `PAPER_FP8_FORMAT_UNCONFIRMED:e4m3fn_uint8_candidate`; public paper/repo materials did not prove the exact FP8 flavor.
- The measured accuracies are from this local prompt/extraction harness and are acceptance metrics, not a paper-reported benchmark claim.

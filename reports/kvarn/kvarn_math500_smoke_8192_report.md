# KVarN MATH-500 8192-token Smoke Report

Generated UTC: 2026-07-26T16:43:02.365911+00:00

## Protocol

- max_tokens: `8192`
- max_model_len: `9216`
- temperature/top_p/top_k: `0.6` / `0.95` / `20`
- seed: `42`
- thinking mode: enabled via `apply_chat_template(..., enable_thinking=True)`
- FP8 metadata: `PAPER_FP8_FORMAT_UNCONFIRMED:e4m3fn_uint8_candidate`

## Method Results

| Method | Correct | Accuracy | Wilson 95% CI | Runtime s | Failures | Total gen tokens | Mean gen | P95 gen | stop | length | think close | boxed | tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16 baseline | 17/20 | 0.8500 | [0.6396, 0.9476] | 883.7 | 0 | 92063 | 4603.1 | 8192.0 | 16 | 4 | 16 | 16 | 104.175 |
| KVarN K4V2 | 18/20 | 0.9000 | [0.6990, 0.9721] | 1865.0 | 0 | 101939 | 5096.9 | 8192.0 | 14 | 6 | 16 | 16 | 54.660 |
| KVarN K2V2 FP16meta | 17/20 | 0.8500 | [0.6396, 0.9476] | 1680.7 | 0 | 91221 | 4561.1 | 8192.0 | 17 | 3 | 18 | 18 | 54.275 |
| KVarN K2V2 FP8meta candidate | 18/20 | 0.9000 | [0.6990, 0.9721] | 1554.6 | 0 | 87458 | 4372.9 | 8192.0 | 17 | 3 | 18 | 18 | 56.257 |

## Relative To FP16

| Method | Accuracy diff | Compression | Runtime ratio | tokens/s ratio | Mean gen length diff |
|---|---:|---:|---:|---:|---:|
| KVarN K4V2 | 0.0500 | 4.741x | 2.110 | 0.525 | 493.8 |
| KVarN K2V2 FP16meta | 0.0000 | 6.737x | 1.902 | 0.521 | -42.1 |
| KVarN K2V2 FP8meta candidate | 0.0500 | 7.111x | 1.759 | 0.540 | -230.2 |

## Bitwidth

| Method | Theoretical bits/element | Physical bits/element | Notes |
|---|---:|---:|---|
| FP16 baseline | 16.000 | 16.000 |  |
| KVarN K4V2 | 3.375 | 3.375 |  |
| KVarN K2V2 FP16meta | 2.375 | 2.375 | tile_bytes=9728 |
| KVarN K2V2 FP8meta candidate | 2.250 | 2.250 | PAPER_FP8_FORMAT_UNCONFIRMED |

## Pairwise

| Pair | both correct | both wrong | A only | B only | Agreement | Raw exact | Extracted exact | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_vs_k4v2 | 17 | 2 | 0 | 1 | 0.9500 | 0 | 16 | 1 |
| baseline_vs_k2v2_fp16meta | 17 | 3 | 0 | 0 | 1.0000 | 0 | 16 | null |
| baseline_vs_k2v2_fp8meta | 16 | 1 | 1 | 2 | 0.8500 | 0 | 15 | 1 |
| k4v2_vs_k2v2_fp16meta | 17 | 2 | 1 | 0 | 0.9500 | 0 | 15 | 1 |
| k4v2_vs_k2v2_fp8meta | 16 | 0 | 2 | 2 | 0.8000 | 0 | 14 | 1 |
| k2v2_fp16meta_vs_k2v2_fp8meta | 16 | 1 | 1 | 2 | 0.8500 | 0 | 14 | 1 |

## Boundaries

The old 512-token run is an engineering path acceptance run, not a valid task-quality run. This 8192-token run is a single-seed full run; it is not Avg@3. Paper-level Avg@3 requires three confirmed independent seeds. FP8 metadata remains a candidate implementation.


# KVarN MATH-500 8192-token Full Report

Generated UTC: 2026-07-27T02:04:22.809969+00:00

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
| FP16 baseline | 429/500 | 0.8580 | [0.8247, 0.8859] | 11719.1 | 0 | 2176791 | 4353.6 | 8192.0 | 421 | 79 | 431 | 433 | 185.748 |
| KVarN K4V2 | 429/500 | 0.8580 | [0.8247, 0.8859] | 22681.5 | 0 | 2197313 | 4394.6 | 8192.0 | 411 | 89 | 423 | 425 | 96.877 |
| KVarN K2V2 FP16meta | 420/500 | 0.8400 | [0.8053, 0.8695] | 22349.2 | 0 | 2214692 | 4429.4 | 8192.0 | 416 | 84 | 429 | 432 | 99.095 |
| KVarN K2V2 FP8meta candidate | 420/500 | 0.8400 | [0.8053, 0.8695] | 22440.2 | 0 | 2206044 | 4412.1 | 8192.0 | 416 | 84 | 432 | 432 | 98.308 |

## Relative To FP16

| Method | Accuracy diff | Compression | Runtime ratio | tokens/s ratio | Mean gen length diff |
|---|---:|---:|---:|---:|---:|
| KVarN K4V2 | 0.0000 | 4.741x | 1.935 | 0.522 | 41.0 |
| KVarN K2V2 FP16meta | -0.0180 | 6.737x | 1.907 | 0.533 | 75.8 |
| KVarN K2V2 FP8meta candidate | -0.0180 | 7.111x | 1.915 | 0.529 | 58.5 |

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
| baseline_vs_k4v2 | 416 | 58 | 13 | 13 | 0.9480 | 0 | 402 | 1 |
| baseline_vs_k2v2_fp16meta | 404 | 55 | 25 | 16 | 0.9180 | 0 | 399 | 0.211024 |
| baseline_vs_k2v2_fp8meta | 407 | 58 | 22 | 13 | 0.9300 | 0 | 401 | 0.175465 |
| k4v2_vs_k2v2_fp16meta | 401 | 52 | 28 | 19 | 0.9060 | 0 | 388 | 0.24296 |
| k4v2_vs_k2v2_fp8meta | 405 | 56 | 24 | 15 | 0.9220 | 0 | 391 | 0.199591 |
| k2v2_fp16meta_vs_k2v2_fp8meta | 393 | 53 | 27 | 27 | 0.8920 | 0 | 384 | 1 |

## Boundaries

The old 512-token run is an engineering path acceptance run, not a valid task-quality run. This 8192-token run is a single-seed full run; it is not Avg@3. Paper-level Avg@3 requires three confirmed independent seeds. FP8 metadata remains a candidate implementation.


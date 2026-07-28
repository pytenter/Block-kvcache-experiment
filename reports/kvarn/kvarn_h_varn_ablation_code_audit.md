# KVarN Hadamard / VarN Ablation Code Audit

## Scope

- Outer project: `/data/zypan/kvarn-repro`
- Inner KVarN branch: `repro/kvarn-h-varn-ablation`
- This audit covers the implemented switch points before MATH-500 ablation runs.
- GPU policy for this stage: scripts bind only physical GPU 4, 5, 6, 7.

## Existing Quantization Path

- Method presets are centralized in `repos/KVarN/vllm/model_executor/layers/quantization/kvarn/config.py:21`.
- K2V2 FP16 metadata layout uses key_bits=2, value_bits=2, group=128, FP16 scales/zero-points at `config.py:22`.
- `KVarNConfig` declares the actual fields used by backend/kernel layout at `config.py:114`: `head_dim`, `key_bits`, `value_bits`, `group`, `sinkhorn_iters`, `metadata_*`, and `cache_dtype`.
- Tile byte and bit accounting are computed from actual packed bytes plus metadata offsets in `KVarNConfig`; the runner reads these fields rather than hard-coding method-name-derived values in `bench/bench_math500_kvarn_50.py:252`.

## Implemented Ablation Presets

- `kvarn_k2v2_g128_plain_fp16meta`: K=2, V=2, group=128, FP16 metadata, Hadamard off, VarN off at `config.py:31`.
- `kvarn_k2v2_g128_hadamard_only_fp16meta`: Hadamard on, VarN off at `config.py:40`.
- `kvarn_k2v2_g128_varn_only_fp16meta`: Hadamard off, VarN on at `config.py:49`.
- `kvarn_k2v2_g128_kvarn_fp16meta`: Hadamard on, VarN on at `config.py:58`.
- The legacy `kvarn_k2v2_g128_fp16meta` remains a full KVarN alias with Hadamard and VarN on at `config.py:22`.

## Switch Semantics

- `hadamard_enabled`, `varn_enabled`, and `method_family` are first-class config fields at `config.py:125`.
- `effective_sinkhorn_iters` is derived at `config.py:132`; when a preset disables VarN, `from_cache_dtype` forces iterations to zero at `config.py:495`.
- VarN off is implemented at the actual pack entry point `_sinkhorn_pack_kv` in `repos/KVarN/vllm/v1/attention/backends/kvarn_attn.py:104`; it uses identity scale tensors and then calls the same K/V RTN and pack functions at `kvarn_attn.py:113`.
- VarN on continues to call the Triton Sinkhorn path at `kvarn_attn.py:124`.
- Hadamard matrix allocation is conditional at `kvarn_attn.py:1133`.
- Store-side K/V rotation is conditional in `do_kv_cache_update` at `kvarn_attn.py:1813`; when disabled, K/V are copied into the same staging buffers without rotation at `kvarn_attn.py:1816`.
- Slow dequant/gather paths unrotate only when Hadamard is enabled at `kvarn_attn.py:1492`, `kvarn_attn.py:1515`, `kvarn_attn.py:1540`, and `kvarn_attn.py:1995`.
- Fast decode query rotation and output unrotation are conditional in `repos/KVarN/vllm/v1/attention/ops/triton_kvarn_decode.py:890` and `triton_kvarn_decode.py:1036`.
- Verify decode rotation/unrotation are conditional at `triton_kvarn_decode.py:1076`, `triton_kvarn_decode.py:1145`, and `triton_kvarn_decode.py:1200`.
- Cached multi-query materialized path uses conditional query rotation/output unrotation at `kvarn_attn.py:2266` and `kvarn_attn.py:2281`.

## Runner and Instrumentation

- The MATH runner exposes the five ablation methods in `bench/bench_math500_kvarn_50.py:27`.
- The runner records method metadata including Hadamard/VarN state, effective iterations, quant granularity, tile bytes, and bits/element at `bench/bench_math500_kvarn_50.py:252` and writes those into summaries at `bench/bench_math500_kvarn_50.py:388`.
- Low-volume KVarN debug events now include switch states, effective iterations, logical/physical bits, and metadata dtype. The events are consumed by the runner through `load_debug_stats`.
- `scripts/check_kvarn_h_varn_ablation.py` performs numerical checks before MATH runs: Hadamard floating equivalence, switch identity, VarN identity scales, and tile/bit accounting.
- `scripts/run_math500_h_varn_ablation_8192.sh` enforces GPU binding: smoke on physical GPU4; fixed50/full across physical GPU4-7 only.
- `scripts/summarize_h_varn_ablation.py` computes accuracy, generated-token statistics, throughput, pairwise contingency, bootstrap paired CIs, McNemar p-values, and effect terms.

## Constraints Confirmed By Code

- Low-bit ablation methods all use K=2, V=2, group=128, metadata_scale_dtype=float16, metadata_zero_point_dtype=float16.
- K quantization orientation remains per-channel asymmetric RTN over tile tokens via the existing store path.
- V quantization orientation remains per-token asymmetric RTN over head_dim channels via the existing store path.
- All low-bit methods enter the same KVarN backend/cache layout; fp16 remains `kv_cache_dtype=auto`.
- No FP8 metadata is used in this ablation stage.

## Numerical Check Result

- Output: `results/math500_ablation_h_varn_8192/unit_checks.json`
- Status: passed.
- Device: physical GPU4 through `CUDA_VISIBLE_DEVICES=4`.

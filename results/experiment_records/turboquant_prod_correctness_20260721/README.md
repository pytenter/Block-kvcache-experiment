# TurboQuant-Prod Correctness Simulation

This record implements and validates the minimal correctness simulation for `TurboQuant-Prod K3 / TurboQuant-MSE V3`. It does not implement packed KV cache, fused QJL attention, speedup, or measured effective cache bytes/token.

## Scope

- Key: `TurboQuantFull(bit_width=3)` = MSE2 + QJL1.
- Value: `TurboQuantMSE(bit_width=3)`.
- Quantization point: pre-RoPE `k_proj` and `v_proj` output, matching the existing unaccelerated Block-GTQ/TQ-MSE LongBench runner protocol.
- Simulation mode: FP reconstruction through `patch_model_kv`; no packed cache.

## Files Modified

- `third_party/blockgtq/blockgtq/tq.py`
- `third_party/blockgtq/bench/bench_longbench.py`
- `tests/test_turboquant_prod.py`
- Unified baseline display-name files under `results/experiment_records/unified_longbench_baselines_20260721/` were updated to call old TQ-MSE results `Uniform TurboQuant-MSE ...`; original result JSON files were not changed.

## Formula Audit

See `formula_audit.md`. Main findings: the original `TurboQuantFull` logic used the expected rotated normalized residual and QJL sign reconstruction, but lacked inspectable compressed state, explicit `qjl_seed`, strict `bit_width >= 2`, arbitrary leading-dimension shape preservation, and a separate inner-product estimate API.

## Synthetic Metrics

See `synthetic_metrics.csv`. On random tensors, Prod3 in this sign-vector FP reconstruction simulation increased reconstruction MSE and inner-product variance versus MSE3; this is a quality risk, not a correctness failure by itself.

## PPL Smoke

See `ppl_smoke.csv` and `model_forward_ppl_smoke.log`. All logits were finite. Prod3/MSE-V3 had higher short-text PPL than FP16 and Uniform TQ-MSE K3V3.

## LongBench Smoke

See `longbench_smoke_summary.csv`. Completed:

- qasper n=1
- qasper n=5
- qasper/hotpotqa/multifieldqa_en/passage_retrieval_en n=1

Log keyword scan is in `log_scan.json`; no traceback, CUDA OOM, NaN, Inf, killed, error, or exception hits were found. Transformer generation warnings about `do_sample=False` with temperature/top_p are inherited from model config and are not execution failures.

## Boundary

These results should be named `TurboQuant-Prod K3 / TurboQuant-MSE V3 (unaccelerated FP reconstruction simulation)`. They must not be described as production TurboQuant, speedup, 3-bit effective cache, packed KV cache, or fused QJL attention.

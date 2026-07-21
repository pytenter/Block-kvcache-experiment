# Stage B: Artifact-recovered Outlier-Aware TurboQuant-MSE K3.5 / V2

Method labels: based on recovered/reported artifact specification; not an unambiguous official reproduction; pre-RoPE FP reconstruction simulation; no packed KV cache; no fused kernel; no real speedup or memory-reduction claim.

## Implementation
- Added independent per-layer OA K quantizer with per-KV-head static top-32 indices, independent MSE4/MSE3 sub-quantizers, two norms by construction, and scatter back to original channel order.
- Value uses uniform TurboQuant-MSE V2 through the existing unaccelerated pre-RoPE projection wrapper.
- Runner method: `--method tq_oa_mse` with `--outlier-indices-path`, `--outlier-bits`, `--normal-bits`, `--k-base-seed`, and `--v-bits`.

## Gates
- Unit tests: passed (`unit_test_results.txt`).
- Indices: 32 x 8 groups complete; each has 32 unique top channels and 96 remaining channels.
- Calibration reconstruction gate: passed. OA mean MSE 0.06807076; Uniform MSE3 0.15511192; Random-32 mean 0.12459854.
- OA vs Uniform MSE3 reduction: 0.561151. OA vs Random-32 reduction: 0.453679.
- PPL smoke: OA PPL 130.65428370 over 46 tokens; Uniform K3V3 PPL 137.67019786; no NaN/Inf.

## LongBench Smoke
- qasper n=1 OA: 29.41 qa_f1.
- qasper n=5 OA: 45.94 qa_f1; same-protocol existing Uniform K3V3 qasper n=5 is 45.69.
- four-task n=1 OA avg_normalized: 34.44.
- Random-32 model control qasper n=1: 32.26 qa_f1.
- Evidence limit: current runner saves task-level scores, not per-sample outputs.

## Decision
Stage B smoke is normal and reproducible under this simulation. It is reasonable to recommend a reviewed 8x50 next, but this stage did not start LongBench 8x50.

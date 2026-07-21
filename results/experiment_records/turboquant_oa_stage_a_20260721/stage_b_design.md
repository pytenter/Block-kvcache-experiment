# Stage B Design

Method name: Artifact-recovered Outlier-Aware TurboQuant-MSE K3.5 / V2

Required labels:
- recovered/reported artifact specification
- not an unambiguous official reproduction
- FP reconstruction simulation
- no packed KV cache
- no speedup or real-memory claim

Candidate semantics:
1. Start from the original 128-dimensional per-layer/per-KV-head Key vector.
2. Use static calibration indices from Stage A to split original channels into top-32 and remaining-96.
3. Compute one norm for the 32-dimensional outlier subvector and one norm for the 96-dimensional normal subvector.
4. Quantize the 32-dimensional subvector with an independent TurboQuantMSE(d=32, bit_width=4).
5. Quantize the 96-dimensional subvector with an independent TurboQuantMSE(d=96, bit_width=3).
6. Reconstruct each subvector through its own inverse rotation.
7. Scatter reconstructed subvectors back to original channel order.
8. Quantize Value with uniform TurboQuantMSE(d=128, bit_width=2).

Do not implement this by quantizing a full 128-dimensional vector and then replacing selected channels. That is not equivalent to two independent TurboQuant instances.

Smoke tests before any 8x50:
- Determinism for static indices and quantizer seeds.
- Shape preservation for batch dimensions and zero vectors.
- Bit accounting for K3.5 and V2 under both nominal and simulated storage conventions.
- PPL smoke only after Stage A is accepted.
- qasper n=1 and n=5 only after PPL smoke is finite.

Do not run LongBench 8x50 until Stage B correctness artifacts pass review.

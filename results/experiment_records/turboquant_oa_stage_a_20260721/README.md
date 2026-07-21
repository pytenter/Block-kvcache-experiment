# TurboQuant OA Stage A 20260721

Method: Artifact-recovered Outlier-Aware TurboQuant-MSE K3.5 / V2

This is a recovered/reported artifact specification, not an unambiguous official TurboQuant reproduction.
This stage performs calibration outlier analysis only. It is an FP reconstruction planning artifact, with no packed KV cache, no speedup claim, and no real-memory claim.

## Calibration Cache

- path: `calib_caches/llama31_8b_instruct_wt2_test_2k.pt`
- calib_k shape: [32, 8, 2048, 128] = [layer, kv_head, token, head_dim]
- calib_q shape: [32, 8, 8192, 128] = [layer, kv_head, grouped_query_sample, head_dim]
- model: /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct
- source: wikitext2_calib_2k.txt first 2048 tokens
- position: pre-RoPE K/Q projection activations

The cache contains pre-RoPE K. Stage A therefore cannot infer post-RoPE cached-key outlier rankings.

## Stability

- top-32 Jaccard median/min/max: 0.777778 / 0.422222 / 1
- Spearman median/min/max: 0.94744 / 0.694527 / 0.998341
- top-32 energy share median/min/max: 0.73504 / 0.591167 / 0.915183
- top-vs-remaining energy ratio median/min/max: 8.32245 / 4.33797 / 32.3701
- inter-layer same-head Jaccard median/min/max: 0.163636 / 0.015873 / 0.641026
- same-layer cross-head Jaccard median/min/max: 0.163636 / 0.0322581 / 0.560976
- L2/RMS top-k rankings identical: True

## Bit Accounting

- Key formula: (32*4 + 96*3 + 2*16) / 128 = 3.5 bits/channel
- Value nominal excluding norm: 2.0 bits/channel
- Value simulated including one FP16 norm: 2.125 bits/channel
- Combined if value norm excluded: 2.75 bits/channel
- Combined if value norm included: 2.8125 bits/channel

## Pre/Post RoPE

- post_rope_analysis: not_available

## Recommendation

- Use static per-layer/per-KV-head indices for Stage B. Do not force per-layer or global sharing to reduce metadata.
- TurboQuantMSE d=32/d=96/d=128 shape support: True
- Stage B is worth attempting after reviewing the reported stability numbers.

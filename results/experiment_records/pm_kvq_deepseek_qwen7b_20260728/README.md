# PM-KVQ DeepSeek-Qwen7B Reproduction Snapshot

Generated UTC: 2026-07-28T14:29:36.938621+00:00

This record summarizes the PM-KVQ reproduction and diagnostics run under
`/data01/user2/projects/kv-cache-quant`. It stores small, reviewable result
artifacts only; large tensors and full raw generations are intentionally
excluded.

## Scope

- Model: DeepSeek-R1-Distill-Qwen-7B
- Main calibration: RedPajama arxiv subset, seq_len=2048, effective_len=8192
- Hardware context: 2 x RTX 4090 24GB for official-length sensitivity
- Runtime KV accounting: physical KV storage width = 512
- Main objective: reproduce PM-KVQ and diagnose allocation / progressive / PI behavior for paper-oriented KV cache quantization research

## Key Results

### Sensitivity Feasibility

Single-GPU official-length sensitivity OOMed during the first calibration sample
backward pass. 2-GPU model parallel made official-length sensitivity feasible.
Aligned n512 sensitivity completed in about 310 seconds; upstream-exact n512
completed in about 329 seconds.

### Sensitivity Stability

Aligned n64 vs n512 layer rankings are nearly identical:

| metric | Spearman | Pearson | Top-5 overlap | Top-10 overlap |
|---|---:|---:|---:|---:|
| K2 | 0.9984 | 1.0000 | 1.00 | 1.00 |
| K4 | 0.9984 | 1.0000 | 1.00 | 1.00 |
| V2 | 0.9995 | 0.9997 | 1.00 | 1.00 |
| V4 | 0.9984 | 0.9996 | 1.00 | 1.00 |
| K+V@2 | 0.9995 | 1.0000 | 1.00 | 1.00 |
| K+V@4 | 0.9967 | 1.0000 | 1.00 | 1.00 |

### Hook Alignment Audit

The official/upstream append-order collector pairs forward activations collected
in layer order with backward gradients collected in reverse layer order. The
paper-aligned collector uses explicit layer indices.

| metric | Spearman upstream vs aligned | Pearson | Top-5 overlap | Top-10 overlap |
|---|---:|---:|---:|---:|
| K2 | 0.3881 | 0.3781 | 0.40 | 0.60 |
| K4 | 0.3889 | 0.1326 | 0.60 | 0.50 |
| V2 | -0.7411 | -0.2429 | 0.00 | 0.10 |
| V4 | -0.7267 | -0.2423 | 0.00 | 0.10 |

Conclusion: track both `upstream-exact` for released-code reproduction and
`paper-aligned` for equation-faithful implementation.

### AIME-2024 Quick Diagnostic

Scale: 8 problems x 4 samples = 32 samples per method.

| method | correct/total | accuracy |
|---|---:|---:|
| BF16 | 24/32 | 75.00% |
| PM-KVQ upstream | 26/32 | 81.25% |
| PM-KVQ paper-aligned | 22/32 | 68.75% |
| Uniform matched-memory baseline | 25/32 | 78.13% |

This is a diagnostic result, not a full benchmark claim. It suggests that the
released upstream allocation, although affected by the alignment issue, may
benefit from assigning more 4-bit layers to late transformer blocks.

### Effective Theoretical Average Bitwidth

The current physical matched-memory allocation uses DeepSeek-Qwen7B's GQA KV
width:

```text
K width = 512, V width = 512, K+V width = 1024 scalars/layer/token
```

At `max_len=32768`, one 2-bit layer costs 8 MiB and one 4-bit layer costs
16 MiB. The current PM-KVQ allocation has 14 two-bit layers and 14 four-bit
layers:

```text
(14 * 2 + 14 * 4) / 28 = 3.0 bit/scalar
```

This `3.0 bit/scalar` is the integer payload-only average. PM-KVQ uses
per-group affine quantization with `group_size=128`, storing one BF16 scale and
one BF16 zero per group:

```text
metadata overhead = (16 + 16) / 128 = 0.25 bit/scalar
```

Therefore the effective theoretical average bitwidth including scale/zero
metadata is:

```text
3.0 + 0.25 = 3.25 bit/scalar
```

The effective compression ratio relative to FP16 KV is `16 / 3.25 = 4.923x`.

With PM-KVQ progressive accounting, the 1 sink token and current window
residual are kept at 16-bit. At `KV length=32768`, this gives
`3.3008 bit/scalar` including metadata; near this length the exact value
oscillates with total prompt+generated length modulo 128, roughly from
`3.2504` to `3.3008`.

### Why Misaligned Works Better Diagnostic

Scale: 6 AIME problems x 6 samples = 36 samples per group.

| group | correct/total | accuracy |
|---|---:|---:|
| A0 aligned | 20/36 | 55.56% |
| A1 swap4 | 22/36 | 61.11% |
| A2 upstream | 25/36 | 69.44% |
| A3 late_half | 22/36 | 61.11% |
| A4 random | 19/36 | 52.78% |

Interpretation: late-layer precision appears important for long-CoT generation;
this motivates layer-placement diagnostics beyond formula-level sensitivity.

### Progressive x PI Snapshot

This part is an in-progress v2 snapshot using the fixed static wrapper. Old
non-v2 C2 static+PI output is invalid and should not be used.

| condition | correct/total | status |
|---|---:|---|
| C0 static + normal | 0/18 | in progress |
| C1 progressive + normal | 18/36 | complete |
| C2 static + PI | 0/0 | not started in this snapshot |
| C3 progressive + PI | 20/36 | complete |

Current evidence strongly supports the importance of Progressive. PI may help
slightly, but the evidence is much weaker and the C2 control is still pending.

## Files

- `summary.json`: top-level machine-readable summary
- `aime_quick_diagnostic_summary.json`: compact AIME diagnostic aggregate
- `aime_quick_diagnostic_analysis_summary.json`: copied source analysis summary
- `aime_quick_diagnostic_problem_level_results.csv`: problem-level table
- `aime_quick_diagnostic_paired_regressions.csv`: paired regression cases
- `allocation_physical512_summary.json`: matched-memory allocation summary
- `hook_alignment_comparison_metrics.json`: upstream vs paper-aligned hook audit metrics
- `sensitivity_aligned_n64_vs_n512_summary.json`: sensitivity stability
- `sensitivity_upstream_vs_aligned_n512_summary.json`: upstream vs aligned sensitivity comparison
- `pm_kvq_theoretical_bitwidth.md/json`: nominal and progressive theoretical bitwidth accounting
- `why_misaligned_6q6s_summary.json`: controlled diagnostic aggregate
- `why_misaligned_analysis_summary.json`: allocation and layer-group analysis
- `progressive_pi_ablation_v2_snapshot.json`: in-progress Progressive x PI snapshot

## Excluded Artifacts

Large tensor artifacts (`*.pt`), full raw generations, and verbose run logs are
not stored here. They remain in the source project under `runs/pm_kvq/`.

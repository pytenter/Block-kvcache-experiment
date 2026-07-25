# TurboQuant-Prod Completion Formula Audit

Scope: current `third_party/blockgtq/blockgtq/tq.py`, `third_party/blockgtq/bench/bench_longbench.py`, and `tests/test_turboquant_prod.py`.

## Findings

| Item | Status | Evidence | Audit Result |
|---|---|---|---|
| QJL matrix scale | pass | `tq.py:265-269` | `_qjl_projection_torch` uses `rng.standard_normal((d, d))`, so `S_ij ~ N(0,1)`. No `1/sqrt(d)` scaling is applied. |
| QJL inverse constant | pass | `tq.py:262`, `tq.py:330`, `tq.py:401` | `QJL_CONST_TORCH = sqrt(pi/2)` and `qjl_const = sqrt(pi/2)/d`; reconstruction computes `signs @ S * qjl_const`. |
| Residual norm | pass | `tq.py:371-376`, `tq.py:401-402` | Residual is computed in rotated normalized space; `gamma=||r||_2` is stored as `residual_norms` and multiplied once during reconstruction. |
| Normalization | pass | `tq.py:358-362` | Input norm is extracted, zero-safe denominator is used, and QJL residual is based on `x / ||x||` after rotation. |
| Inverse rotation and norm restore | pass | `tq.py:403-405` | `y_hat = y_hat_mse + r_hat`; result is `(y_hat @ rotation) * norms`, matching row-vector inverse rotation convention. |
| Bit mapping | pass | `tq.py:306-311`, `bench_longbench.py:276-288`, `tests/test_turboquant_prod.py:22-30` | `bit_width>=2`, `mse_bits=bit_width-1`, `qjl_bits=1`; runner records K total bits, MSE bits, and QJL bits. Thus Prod2=MSE1+QJL1, Prod3=MSE2+QJL1, Prod4=MSE3+QJL1. |
| Seed plumbing | pass for implementation | `bench_longbench.py:167-185`, `bench_longbench.py:209-212` | Runner accepts `--tq-seed` and `--qjl-seed`; per-layer/head seeds are offset deterministically. |
| Explicit estimator consistency | pass | `tests/test_turboquant_prod.py:72-80`, `inner_product_consistency.txt` | Stored check reports max absolute error `1.33514404296875e-05`, mean absolute error `3.4705735743045807e-06`. |

## Boundary

The implementation audit does not replace theory validation. The explicit reconstruction consistency check proves:

```text
q @ prod_reconstruct(k) == prod_inner_product_estimate(q, compressed_k)
```

within numerical tolerance for the implemented formula. It does not prove that the implemented formula has the paper's fixed-vector QJL unbiasedness or variance behavior.

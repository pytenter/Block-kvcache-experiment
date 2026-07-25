# TurboQuant-Prod Formula Audit

Scope: `third_party/blockgtq/blockgtq/tq.py`, `TurboQuantFull`. This audit was done before connecting the class to the LongBench runner.

## Code-to-formula mapping

| Item | Code evidence | Formula / finding |
|---|---|---|
| Input shape | `prod_quantize` at `tq.py:355`, `_flatten` at `tq.py:332` | Accepts `(..., d)` and flattens all leading batch/head/token dimensions to `(-1, d)`. |
| Vector norm | `tq.py:358` | `norms = ||x||_2`; `safe_norms` replaces zero norm with one at `tq.py:359`. |
| Normalization | `tq.py:360` | `x_normalized = x / ||x||`; zero vectors remain zero. |
| Haar rotation | `_random_rotation_dense_torch` at `tq.py:90`; `rotation_T` at `tq.py:320` | Row-vector convention: `z = x_normalized @ R.T`, equivalent to `z = R x` in column-vector notation. |
| MSE stage | `tq.py:362` to `tq.py:369` | Scalar MSE quantization is performed in rotated normalized space. `mse_bits = bit_width - 1` at `tq.py:310`. |
| Residual | `tq.py:371` | `r = z - z_mse`. |
| QJL projection shape | `_qjl_projection_torch` at `tq.py:264`; `qjl_S` at `tq.py:328` | Current implementation uses a square Gaussian projection `S in R^{d x d}`. |
| Sign bits | `tq.py:372` to `tq.py:375` | `qjl_bits = sign(r @ S.T)` with zero mapped to `+1`; stored as int8 values `{-1,+1}`. |
| Residual norm | `tq.py:376` | `residual_norms = ||r||_2`. |
| QJL scaling | `QJL_CONST_TORCH = sqrt(pi/2)` at `tq.py:261`; `qjl_const = sqrt(pi/2)/d` at `tq.py:330` | Reconstructs `r_hat = (sqrt(pi/2)/d) * sign(S r) @ S * ||r||`. |
| Final reconstruction | `prod_reconstruct` at `tq.py:398` to `tq.py:405` | `z_hat = z_mse + r_hat`; row-vector inverse rotation is `x_hat = z_hat @ R * ||x||`, matching `||x|| R^T z_hat` in column-vector notation. |
| Shape preservation | `tq.py:405` | Reconstructs back to `original_shape`. |
| NaN/Inf risk | `tq.py:359`, `tq.py:366` to `tq.py:368` | Zero input and degenerate MSE norms are guarded with safe denominators. Random Gaussian projection can increase variance but should not create NaN/Inf for finite inputs. |

## Issues found and fixed

1. The prototype previously allowed `bit_width=1`, which would make Prod bit semantics ambiguous for the requested baseline. It now asserts `bit_width >= 2`.
2. The prototype only exposed `quantize_dequantize`, so indices/signs/norm metadata could not be inspected. It now exposes `prod_quantize`, `prod_reconstruct`, and `prod_inner_product_estimate`.
3. The prototype used `seed + 1000` internally for QJL. It now supports explicit `qjl_seed`, while preserving deterministic default behavior.
4. The prototype operated as a 2-D round trip. It now accepts arbitrary leading dimensions and preserves shape.

## Boundary

This remains an unaccelerated FP reconstruction simulation. It does not implement packed KV storage, bit packing, fused QJL attention, speedup, or measured effective cache bytes/token.

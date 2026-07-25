# TurboQuant-Prod Theory Validation 20260721

This directory contains the gated QJL-only Monte Carlo, Prod3 Monte Carlo, and qasper n=5 seed sweep artifacts.

The theory experiments use fixed `(x, y)` vectors per case and vary only the requested quantizer seeds. The model sweep reuses the prior `(rotation_seed=42, qjl_seed=1042)` smoke result and adds distinct out-tags for the remaining seeds.

This is an unaccelerated FP reconstruction simulation. It must not be described as packed KV cache, fused QJL attention, or a production latency/memory implementation.

## Gate Status

- QJL-only Monte Carlo: passed
- TurboQuant-Prod3 Monte Carlo: passed
- qasper n=5 seed sweep: completed
- LongBench 8x50: not_run

## QJL-Only

- same: bias_z_score=0.919153, variance_to_bound_ratio=0.359658, max_reference_difference=1.02567e-08
- cosine_0_9: bias_z_score=0.295421, variance_to_bound_ratio=0.450021, max_reference_difference=1.04125e-08
- cosine_0_5: bias_z_score=-0.359952, variance_to_bound_ratio=0.772205, max_reference_difference=9.92504e-09
- orthogonal: bias_z_score=-0.705486, variance_to_bound_ratio=0.938628, max_reference_difference=1.02761e-08
- random_fixed: bias_z_score=-0.166558, variance_to_bound_ratio=0.991379, max_reference_difference=1.2355e-08

## Prod3

- cosine_0_5: normalized_inner_product_mse=0.00136024, prod3_mse_to_theory_ratio=0.967284, bias_z_score=0.138081
- cosine_0_9: normalized_inner_product_mse=0.00144382, prod3_mse_to_theory_ratio=1.02672, bias_z_score=1.50323
- orthogonal: normalized_inner_product_mse=0.00139223, prod3_mse_to_theory_ratio=0.990029, bias_z_score=-1.14366
- random_fixed: normalized_inner_product_mse=0.00145393, prod3_mse_to_theory_ratio=1.0339, bias_z_score=-1.48939
- same: normalized_inner_product_mse=0.00153031, prod3_mse_to_theory_ratio=1.08822, bias_z_score=2.15349

## qasper Seed Sweep

- QJL seed sweep: mean=10.712, sample_std=3.01624, min=7.5, max=14
- Rotation seed sweep: mean=12.66, sample_std=4.40245, min=7.06, max=19.42

## Reconstruction/Estimator Consistency

- max_abs_error=9.53674e-06, mean_abs_error=2.99215e-06, max_relative_error=2.49126e-05
- Limitation: this only proves explicit reconstruction and estimator paths agree under the implemented FP reconstruction formula.

## Interpretation

- Theory gates passed and seed sweep scores vary materially, so the observed degradation is not explained by this fixed-vector QJL/Prod3 theory check.
- Current result is closest to model-level mismatch plus seed sensitivity: softmax nonlinearity, layerwise error accumulation, and uniform Prod3 configuration remain likely causes.

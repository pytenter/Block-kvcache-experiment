# KVarN Hadamard / VarN MATH-500 Ablation

Generated UTC: 2026-07-28T02:59:34.797542+00:00

## One-page Conclusion

- Full 500-row ablation completed for all five methods.
- FP16 baseline: 461/500 = 0.9220, mean generated tokens 5037.6, tokens/s 81.78.
- K2V2 plain RTN: 454/500 = 0.9080, mean generated tokens 4946.8, tokens/s 50.74.
- K2V2 Hadamard only: 453/500 = 0.9060, mean generated tokens 5080.5, tokens/s 46.81.
- K2V2 VarN only: 452/500 = 0.9040, mean generated tokens 5061.4, tokens/s 51.18.
- K2V2 KVarN: 453/500 = 0.9060, mean generated tokens 5074.9, tokens/s 47.14.
- Effects: delta_H=-0.0020000000000000018, delta_V=-0.0040000000000000036, delta_V|H=0.0, delta_H|V=0.0020000000000000018, interaction=0.0040000000000000036.

## Method Table

| method | H | VarN | iters | accuracy | length stops | bits physical | tile bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp16 | False | False | 0 | 0.9220 | 24 | 16.0 | None |
| k2v2_plain | False | False | 0 | 0.9080 | 21 | 2.375 | 9728 |
| k2v2_hadamard_only | True | False | 0 | 0.9060 | 20 | 2.375 | 9728 |
| k2v2_varn_only | False | True | 8 | 0.9040 | 23 | 2.375 | 9728 |
| k2v2_kvarn | True | True | 8 | 0.9060 | 21 | 2.375 | 9728 |

## Pairwise Priority Comparisons

- k2v2_plain_vs_k2v2_hadamard_only: diff_b_minus_a=-0.002, CI={'mean': -0.002, 'low': -0.02, 'high': 0.016}, McNemar p=1.0
- k2v2_plain_vs_k2v2_varn_only: diff_b_minus_a=-0.004, CI={'mean': -0.004, 'low': -0.024, 'high': 0.016}, McNemar p=0.8388197422027588
- k2v2_hadamard_only_vs_k2v2_kvarn: diff_b_minus_a=0.0, CI={'mean': 0.0, 'low': -0.018, 'high': 0.018}, McNemar p=1.0
- k2v2_varn_only_vs_k2v2_kvarn: diff_b_minus_a=0.002, CI={'mean': 0.002, 'low': -0.014, 'high': 0.018}, McNemar p=1.0
- k2v2_plain_vs_k2v2_kvarn: diff_b_minus_a=-0.002, CI={'mean': -0.002, 'low': -0.02, 'high': 0.016}, McNemar p=1.0
- fp16_vs_k2v2_kvarn: diff_b_minus_a=-0.016, CI={'mean': -0.016, 'low': -0.036, 'high': 0.004}, McNemar p=0.15158963203430176

## Fairness Checks

- fp16: same_order=True, same_prompt=True, same_generation_params=True, duplicates=0
- k2v2_plain: same_order=True, same_prompt=True, same_generation_params=True, duplicates=0
- k2v2_hadamard_only: same_order=True, same_prompt=True, same_generation_params=True, duplicates=0
- k2v2_varn_only: same_order=True, same_prompt=True, same_generation_params=True, duplicates=0
- k2v2_kvarn: same_order=True, same_prompt=True, same_generation_params=True, duplicates=0

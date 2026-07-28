# KVarN Hadamard / VarN AIME24+AIME25 Ablation

Generated UTC: 2026-07-28T13:02:43.443558+00:00

## One-page Conclusion

- This report is data-driven; small AIME differences of 1-2 problems are not treated as significant improvements.
- This is a fixed 10+10 question validation subset with seed 42. It is not the complete AIME24/AIME25 evaluation.

## AIME24 Three-seed Summary

| method | mean acc | std | min | max | correct counts |
|---|---:|---:|---:|---:|---|
| FP16 | 0.7000 | 0.0000 | 0.7000 | 0.7000 | [7] |
| K2V2 plain | 0.7000 | 0.0000 | 0.7000 | 0.7000 | [7] |
| Hadamard only | 0.6000 | 0.0000 | 0.6000 | 0.6000 | [6] |
| VarN only | 0.8000 | 0.0000 | 0.8000 | 0.8000 | [8] |
| KVarN | 0.8000 | 0.0000 | 0.8000 | 0.8000 | [8] |

## AIME25 Three-seed Summary

| method | mean acc | std | min | max | correct counts |
|---|---:|---:|---:|---:|---|
| FP16 | 0.6000 | 0.0000 | 0.6000 | 0.6000 | [6] |
| K2V2 plain | 0.5000 | 0.0000 | 0.5000 | 0.5000 | [5] |
| Hadamard only | 0.6000 | 0.0000 | 0.6000 | 0.6000 | [6] |
| VarN only | 0.6000 | 0.0000 | 0.6000 | 0.6000 | [6] |
| KVarN | 0.6000 | 0.0000 | 0.6000 | 0.6000 | [6] |

## COMBINED Three-seed Summary

| method | mean acc | std | min | max | correct counts |
|---|---:|---:|---:|---:|---|
| FP16 | 0.6500 | 0.0000 | 0.6500 | 0.6500 | [13] |
| K2V2 plain | 0.6000 | 0.0000 | 0.6000 | 0.6000 | [12] |
| Hadamard only | 0.6000 | 0.0000 | 0.6000 | 0.6000 | [12] |
| VarN only | 0.7000 | 0.0000 | 0.7000 | 0.7000 | [14] |
| KVarN | 0.7000 | 0.0000 | 0.7000 | 0.7000 | [14] |

## Per-run Metrics

| benchmark | seed | method | correct/total | acc | stop | length | error | parse_failure | mean tok | p95 tok | tok/s |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aime24 | 42 | FP16 | 7/10 | 0.7000 | 10 | 0 | 0 | 0 | 13697.2 | 27943.7 | 38.26 |
| aime24 | 42 | K2V2 plain | 7/10 | 0.7000 | 10 | 0 | 0 | 0 | 13597.8 | 27032.6 | 24.54 |
| aime24 | 42 | Hadamard only | 6/10 | 0.6000 | 9 | 1 | 0 | 0 | 14272.5 | 28105.6 | 21.73 |
| aime24 | 42 | VarN only | 8/10 | 0.8000 | 10 | 0 | 0 | 0 | 10949.9 | 17755.4 | 24.49 |
| aime24 | 42 | KVarN | 8/10 | 0.8000 | 10 | 0 | 0 | 0 | 16162.3 | 26486.9 | 21.40 |
| aime25 | 42 | FP16 | 6/10 | 0.6000 | 9 | 1 | 0 | 0 | 16751.0 | 30514.4 | 38.24 |
| aime25 | 42 | K2V2 plain | 5/10 | 0.5000 | 10 | 0 | 0 | 0 | 14701.0 | 24622.1 | 24.47 |
| aime25 | 42 | Hadamard only | 6/10 | 0.6000 | 10 | 0 | 0 | 0 | 16764.9 | 29173.9 | 21.73 |
| aime25 | 42 | VarN only | 6/10 | 0.6000 | 10 | 0 | 0 | 0 | 16502.8 | 25174.4 | 23.93 |
| aime25 | 42 | KVarN | 6/10 | 0.6000 | 10 | 0 | 0 | 0 | 16389.8 | 30087.3 | 21.74 |

## Pairwise KVarN Comparisons

- aime24_seed42_kvarn_vs_k2v2_plain: both_correct=7, both_wrong=2, KVarN_only=1, other_only=0, diff=10.0, CI={'mean': 10.0, 'low': 0.0, 'high': 30.0}, McNemar p=1.0
- aime24_seed42_kvarn_vs_k2v2_hadamard_only: both_correct=6, both_wrong=2, KVarN_only=2, other_only=0, diff=20.0, CI={'mean': 20.0, 'low': 0.0, 'high': 50.0}, McNemar p=0.5
- aime24_seed42_kvarn_vs_k2v2_varn_only: both_correct=8, both_wrong=2, KVarN_only=0, other_only=0, diff=0.0, CI={'mean': 0.0, 'low': 0.0, 'high': 0.0}, McNemar p=None
- aime24_seed42_kvarn_vs_fp16: both_correct=7, both_wrong=2, KVarN_only=1, other_only=0, diff=10.0, CI={'mean': 10.0, 'low': 0.0, 'high': 30.0}, McNemar p=1.0
- aime25_seed42_kvarn_vs_k2v2_plain: both_correct=5, both_wrong=4, KVarN_only=1, other_only=0, diff=10.0, CI={'mean': 10.0, 'low': 0.0, 'high': 30.0}, McNemar p=1.0
- aime25_seed42_kvarn_vs_k2v2_hadamard_only: both_correct=6, both_wrong=4, KVarN_only=0, other_only=0, diff=0.0, CI={'mean': 0.0, 'low': 0.0, 'high': 0.0}, McNemar p=None
- aime25_seed42_kvarn_vs_k2v2_varn_only: both_correct=6, both_wrong=4, KVarN_only=0, other_only=0, diff=0.0, CI={'mean': 0.0, 'low': 0.0, 'high': 0.0}, McNemar p=None
- aime25_seed42_kvarn_vs_fp16: both_correct=6, both_wrong=4, KVarN_only=0, other_only=0, diff=0.0, CI={'mean': 0.0, 'low': 0.0, 'high': 0.0}, McNemar p=None

## Length Buckets

Buckets use the corresponding seed's FP16 generated-token count.

- aime24_seed42_0_4095: n=0, fp16=None, plain=None, kvarn=None, kvarn-plain=None
- aime24_seed42_4096_8191: n=4, fp16=1.0, plain=1.0, kvarn=1.0, kvarn-plain=0.0
- aime24_seed42_8192_16383: n=3, fp16=0.6666666666666666, plain=0.6666666666666666, kvarn=1.0, kvarn-plain=0.33333333333333337
- aime24_seed42_16384_24575: n=1, fp16=0.0, plain=0.0, kvarn=0.0, kvarn-plain=0.0
- aime24_seed42_24576_32768: n=2, fp16=0.5, plain=0.5, kvarn=0.5, kvarn-plain=0.0
- aime25_seed42_0_4095: n=1, fp16=1.0, plain=1.0, kvarn=1.0, kvarn-plain=0.0
- aime25_seed42_4096_8191: n=2, fp16=1.0, plain=1.0, kvarn=1.0, kvarn-plain=0.0
- aime25_seed42_8192_16383: n=2, fp16=1.0, plain=1.0, kvarn=1.0, kvarn-plain=0.0
- aime25_seed42_16384_24575: n=2, fp16=0.5, plain=0.0, kvarn=0.5, kvarn-plain=0.5
- aime25_seed42_24576_32768: n=3, fp16=0.0, plain=0.0, kvarn=0.0, kvarn-plain=0.0

## Method Configuration

- fp16: `{"cache_dtype": "auto", "torch_dtype": "float16", "attention_backend": "vllm default for fp16; KVarN backend for kvarn_* cache_dtype", "key_bits": 16, "value_bits": 16, "block_size": null, "group_size": null, "metadata_scale_dtype": null, "metadata_zero_point_dtype": null, "metadata_format": null, "hadamard_enabled": false, "varn_enabled": false, "effective_sinkhorn_iters": 0, "physical_bits_per_element": 16.0, "logical_bits_per_element": 16.0, "k_quant_granularity": "fp16", "v_quant_granularity": "fp16"}`
- k2v2_plain: `{"cache_dtype": "kvarn_k2v2_g128_plain_fp16meta", "torch_dtype": "float16", "attention_backend": "vllm default for fp16; KVarN backend for kvarn_* cache_dtype", "key_bits": 2, "value_bits": 2, "block_size": 128, "group_size": 128, "metadata_scale_dtype": "float16", "metadata_zero_point_dtype": "float16", "metadata_format": "fp16", "hadamard_enabled": false, "varn_enabled": false, "effective_sinkhorn_iters": 0, "physical_bits_per_element": 2.375, "logical_bits_per_element": 2.375, "k_quant_granularity": "per-channel asymmetric RTN over tile tokens", "v_quant_granularity": "per-token asymmetric RTN over head_dim channels"}`
- k2v2_hadamard_only: `{"cache_dtype": "kvarn_k2v2_g128_hadamard_only_fp16meta", "torch_dtype": "float16", "attention_backend": "vllm default for fp16; KVarN backend for kvarn_* cache_dtype", "key_bits": 2, "value_bits": 2, "block_size": 128, "group_size": 128, "metadata_scale_dtype": "float16", "metadata_zero_point_dtype": "float16", "metadata_format": "fp16", "hadamard_enabled": true, "varn_enabled": false, "effective_sinkhorn_iters": 0, "physical_bits_per_element": 2.375, "logical_bits_per_element": 2.375, "k_quant_granularity": "per-channel asymmetric RTN over tile tokens", "v_quant_granularity": "per-token asymmetric RTN over head_dim channels"}`
- k2v2_varn_only: `{"cache_dtype": "kvarn_k2v2_g128_varn_only_fp16meta", "torch_dtype": "float16", "attention_backend": "vllm default for fp16; KVarN backend for kvarn_* cache_dtype", "key_bits": 2, "value_bits": 2, "block_size": 128, "group_size": 128, "metadata_scale_dtype": "float16", "metadata_zero_point_dtype": "float16", "metadata_format": "fp16", "hadamard_enabled": false, "varn_enabled": true, "effective_sinkhorn_iters": 8, "physical_bits_per_element": 2.375, "logical_bits_per_element": 2.375, "k_quant_granularity": "per-channel asymmetric RTN over tile tokens", "v_quant_granularity": "per-token asymmetric RTN over head_dim channels"}`
- k2v2_kvarn: `{"cache_dtype": "kvarn_k2v2_g128_kvarn_fp16meta", "torch_dtype": "float16", "attention_backend": "vllm default for fp16; KVarN backend for kvarn_* cache_dtype", "key_bits": 2, "value_bits": 2, "block_size": 128, "group_size": 128, "metadata_scale_dtype": "float16", "metadata_zero_point_dtype": "float16", "metadata_format": "fp16", "hadamard_enabled": true, "varn_enabled": true, "effective_sinkhorn_iters": 8, "physical_bits_per_element": 2.375, "logical_bits_per_element": 2.375, "k_quant_granularity": "per-channel asymmetric RTN over tile tokens", "v_quant_granularity": "per-token asymmetric RTN over head_dim channels"}`

## Limitations

- AIME has only 30 questions per year; report correct counts alongside percentages.
- Any conclusion about long-generation robustness should be checked against length buckets and paired comparisons, not only aggregate accuracy.

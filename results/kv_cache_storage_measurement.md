# KV Cache真实长期存储测量

本脚本统计 cache 对象中长期保留的 tensor storage，不使用 `torch.cuda.max_memory_allocated`，不计临时 quantize/dequantize tensor。unsupported/OOM 不填 0。

- 模型：`/root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct`
- FP16 reference bytes/token：131072

## 动态KV Cache表

| 方法 | T | 状态 | Index bytes | Metadata bytes | FP16 residual bytes | Dynamic KV bytes | Bytes/token | bit/scalar | 相对FP16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kivi | 512 | ok | 33554432 | 2097152 | 0 | 35651584 | 69632 | 8.5 | 1.882353 |
| kvtuner | 512 | ok | 33554432 | 2097152 | 0 | 35651584 | 69632 | 8.5 | 1.882353 |

## 静态开销表

| 方法 | Predictor bytes | Quantizer static bytes | Checkpoint bytes | GPU常驻bytes | 说明 |
| --- | --- | --- | --- | --- | --- |
| 未测得 | 未确认 | 未确认 | 未确认 | 未确认 | 未选择需要静态开销加载的方法，或方法unsupported。 |

## 摊销总开销表

| 方法 | T | Dynamic KV bytes | Static bytes | 总bytes | 摊销bit/scalar |
| --- | --- | --- | --- | --- | --- |
| kivi | 512 | 35651584 | 0 | 35651584 | 8.5 |
| kvtuner | 512 | 35651584 | 0 | 35651584 | 8.5 |

## 理论与实测对比

| 方法 | 理论有效位宽 | 实测动态位宽 | 差异原因 |
| --- | --- | --- | --- |
| kivi | 2.5 | 8.5 | 实测使用torch.int8 code和FP16 scale/zero；理论假设exact bit-packing。 |
| kvtuner | 3.5625 | 8.5 | 实测使用torch.int8 code和FP16 scale/zero；理论名义mixed bits假设exact bit-packing。 |

## KIVI/KVTuner 512-token实际运行配置

配置追踪口径：命令行参数 -> measurement runner直接构造 `FlexibleQuantizedCacheConfig` -> `FlexibleVanillaQuantizedCache` -> `VanillaQuantizer`。KVTuner YAML 只提供逐层 `nbits_key/nbits_value`，不提供 axis；axis 由 runner 传入且未交换 Key/Value。

| 方法 | T | axis_key | axis_value | group_size | residual_length | force_quant | 配置文件路径 | cache class | quantizer class | runner传入的最终参数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kivi | 512 | 0 | 1 | 64 | 128 | False | 未确认 | FlexibleVanillaQuantizedCache | VanillaQuantizer | {"asym": true, "axis_key": 0, "axis_value": 1, "backend": "vanilla", "compute_dtype": "torch.float16", "device": "cuda", "force_quant": false, "nbits_key": 2, "nbits_value": 2, "per_layer_quant": false, "q_group_size": 64, "residual_length": 128} |
| kvtuner | 512 | 0 | 1 | 64 | 128 | False | /root/autodl-tmp/hierarchical-gtq/third_party/kvtuner/calibration_presets/Meta-Llama-3.1-8B-Instruct_kivi_KVTuner4_0.yaml | FlexibleVanillaQuantizedCache | VanillaQuantizer | {"asym": true, "axis_key": 0, "axis_value": 1, "backend": "vanilla", "compute_dtype": "torch.float16", "device": "cuda", "force_quant": false, "nbits_key": -1, "nbits_value": -1, "per_layer_quant": true, "q_group_size": 64, "residual_length": 128} |

## KIVI/KVTuner量化粒度追踪

量化粒度按 scale/zero-point 的共享范围定义，而不是只按 axis 编号命名。当前实际运行配置不是 vendored KVTuner README/helper 中的标准 KIVI `axis_key=1, axis_value=0` 示例。

| 方法 | K/V | axis | 原始tensor shape | transpose后shape | reshape后shape | reduction dim | scale shape | zero-point shape | 一个scale管理的标量范围 | 最终语义粒度 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kivi | Key | 0 | [1, 8, 512, 128] | [1, 8, 512, 128] | [8192, 64] | dim=1 | [8192] | [8192] | 同一 token、同一 KV head 内连续 64 个 head_dim 标量 | 当前实际运行配置：per-token / per-KV-head / per-head-dim-group |
| kivi | Value | 1 | [1, 8, 512, 128] | [1, 8, 128, 512] | [8192, 64] | dim=1 | [8192] | [8192] | 同一 KV head、同一 value channel 内连续 64 个 token 位置 | 当前实际运行配置：per-channel / per-KV-head / per-token-group |
| kvtuner | Key | 0 | [1, 8, 512, 128] | [1, 8, 512, 128] | [8192, 64] | dim=1 | [8192] | [8192] | 同一 token、同一 KV head 内连续 64 个 head_dim 标量 | 当前实际运行配置：per-token / per-KV-head / per-head-dim-group |
| kvtuner | Value | 1 | [1, 8, 512, 128] | [1, 8, 128, 512] | [8192, 64] | dim=1 | [8192] | [8192] | 同一 KV head、同一 value channel 内连续 64 个 token 位置 | 当前实际运行配置：per-channel / per-KV-head / per-token-group |

## KIVI/KVTuner residual诊断

512-token full-prefill 测量中 `force_quant=False` 进入 first-prefill 分支：全部输入 token 直接进入量化 cache，`key_cache/value_cache` 只保留 0-byte 空 tensor。因此 `residual_length=128` 已传入 cache，但本次 prefill 场景没有留下 128 个 FP16 residual token。

| 方法 | requested_seq_len | actual_cached_tokens | quantized_tokens | residual_tokens | residual_length | force_quant | quantized_data_bytes | scale_bytes | zero_point_bytes | residual_key_bytes | residual_value_bytes | total_residual_bytes | dynamic_cache_bytes | token_accounting_ok |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kivi | 512 | 512 | 512 | 0 | 128 | False | 33554432 | 1048576 | 1048576 | 0 | 0 | 0 | 35651584 | True |
| kvtuner | 512 | 512 | 512 | 0 | 128 | False | 33554432 | 1048576 | 1048576 | 0 | 0 | 0 | 35651584 | True |

## KIVI/KVTuner 512-token位宽拆分

若量化历史区域为 8.5 bit/scalar 且同时保留 128 个 FP16 residual token，则 `(384*8.5 + 128*16)/512 = 10.375 bit/scalar`。当前实测仍为 8.5，因为实际 residual_tokens=0、total_residual_bytes=0，不存在接近 16 MiB 的 FP16 residual K/V tensor。

| 方法 | quantized_region_bits_per_scalar | residual_buffer_bits_per_scalar | whole_cache_bits_per_scalar | 若384/128则whole bits | 原8.5结果含义 |
| --- | --- | --- | --- | --- | --- |
| kivi | 8.5 | 0 | 8.5 | 10.375 | force_quant=False 的一次 full-prefill 实际全 cache；quantized_tokens=512、residual_tokens=0，不包含128-token FP16 residual |
| kvtuner | 8.5 | 0 | 8.5 | 10.375 | force_quant=False 的一次 full-prefill 实际全 cache；quantized_tokens=512、residual_tokens=0，不包含128-token FP16 residual |

## KIVI/KVTuner长期tensor遍历

| 方法 | name | shape | dtype | device | bytes | category | counted | shared_with |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kivi | _quantized_key_cache[0].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[0].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[0].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[1].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[1].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[1].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[2].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[2].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[2].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[3].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[3].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[3].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[4].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[4].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[4].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[5].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[5].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[5].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[6].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[6].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[6].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[7].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[7].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[7].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[8].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[8].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[8].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[9].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[9].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[9].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[10].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[10].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[10].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[11].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[11].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[11].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[12].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[12].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[12].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[13].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[13].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[13].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[14].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[14].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[14].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[15].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[15].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[15].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[16].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[16].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[16].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[17].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[17].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[17].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[18].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[18].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[18].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[19].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[19].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[19].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[20].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[20].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[20].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[21].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[21].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[21].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[22].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[22].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[22].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[23].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[23].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[23].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[24].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[24].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[24].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[25].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[25].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[25].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[26].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[26].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[26].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[27].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[27].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[27].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[28].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[28].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[28].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[29].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[29].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[29].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[30].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[30].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[30].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_key_cache[31].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_key_cache[31].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_key_cache[31].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[0].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[0].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[0].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[1].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[1].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[1].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[2].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[2].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[2].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[3].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[3].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[3].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[4].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[4].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[4].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[5].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[5].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[5].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[6].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[6].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[6].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[7].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[7].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[7].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[8].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[8].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[8].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[9].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[9].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[9].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[10].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[10].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[10].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[11].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[11].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[11].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[12].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[12].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[12].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[13].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[13].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[13].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[14].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[14].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[14].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[15].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[15].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[15].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[16].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[16].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[16].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[17].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[17].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[17].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[18].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[18].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[18].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[19].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[19].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[19].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[20].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[20].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[20].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[21].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[21].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[21].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[22].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[22].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[22].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[23].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[23].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[23].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[24].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[24].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[24].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[25].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[25].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[25].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[26].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[26].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[26].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[27].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[27].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[27].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[28].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[28].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[28].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[29].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[29].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[29].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[30].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[30].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[30].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | _quantized_value_cache[31].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kivi | _quantized_value_cache[31].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kivi | _quantized_value_cache[31].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kivi | key_cache[0] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | True | 未确认 |
| kivi | key_cache[1] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[2] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[3] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[4] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[5] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[6] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[7] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[8] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[9] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[10] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[11] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[12] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[13] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[14] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[15] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[16] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[17] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[18] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[19] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[20] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[21] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[22] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[23] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[24] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[25] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[26] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[27] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[28] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[29] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[30] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | key_cache[31] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[0] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[1] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[2] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[3] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[4] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[5] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[6] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[7] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[8] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[9] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[10] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[11] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[12] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[13] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[14] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[15] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[16] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[17] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[18] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[19] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[20] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[21] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[22] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[23] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[24] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[25] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[26] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[27] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[28] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[29] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[30] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kivi | value_cache[31] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | _quantized_key_cache[0].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[0].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[0].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[1].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[1].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[1].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[2].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[2].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[2].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[3].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[3].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[3].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[4].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[4].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[4].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[5].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[5].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[5].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[6].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[6].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[6].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[7].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[7].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[7].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[8].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[8].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[8].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[9].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[9].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[9].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[10].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[10].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[10].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[11].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[11].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[11].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[12].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[12].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[12].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[13].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[13].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[13].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[14].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[14].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[14].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[15].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[15].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[15].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[16].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[16].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[16].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[17].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[17].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[17].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[18].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[18].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[18].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[19].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[19].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[19].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[20].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[20].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[20].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[21].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[21].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[21].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[22].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[22].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[22].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[23].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[23].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[23].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[24].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[24].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[24].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[25].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[25].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[25].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[26].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[26].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[26].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[27].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[27].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[27].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[28].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[28].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[28].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[29].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[29].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[29].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[30].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[30].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[30].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_key_cache[31].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_key_cache[31].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_key_cache[31].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[0].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[0].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[0].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[1].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[1].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[1].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[2].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[2].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[2].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[3].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[3].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[3].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[4].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[4].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[4].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[5].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[5].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[5].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[6].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[6].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[6].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[7].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[7].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[7].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[8].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[8].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[8].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[9].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[9].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[9].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[10].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[10].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[10].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[11].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[11].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[11].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[12].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[12].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[12].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[13].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[13].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[13].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[14].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[14].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[14].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[15].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[15].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[15].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[16].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[16].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[16].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[17].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[17].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[17].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[18].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[18].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[18].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[19].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[19].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[19].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[20].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[20].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[20].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[21].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[21].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[21].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[22].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[22].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[22].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[23].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[23].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[23].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[24].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[24].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[24].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[25].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[25].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[25].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[26].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[26].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[26].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[27].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[27].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[27].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[28].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[28].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[28].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[29].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[29].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[29].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[30].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[30].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[30].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | _quantized_value_cache[31].tensor | [8192, 64] | torch.int8 | cuda:0 | 524288 | index | True | 未确认 |
| kvtuner | _quantized_value_cache[31].scaling | [8192] | torch.float16 | cuda:0 | 16384 | scale | True | 未确认 |
| kvtuner | _quantized_value_cache[31].zeros | [8192] | torch.float16 | cuda:0 | 16384 | zero_point | True | 未确认 |
| kvtuner | key_cache[0] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | True | 未确认 |
| kvtuner | key_cache[1] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[2] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[3] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[4] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[5] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[6] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[7] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[8] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[9] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[10] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[11] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[12] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[13] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[14] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[15] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[16] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[17] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[18] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[19] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[20] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[21] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[22] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[23] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[24] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[25] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[26] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[27] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[28] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[29] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[30] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | key_cache[31] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[0] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[1] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[2] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[3] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[4] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[5] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[6] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[7] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[8] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[9] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[10] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[11] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[12] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[13] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[14] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[15] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[16] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[17] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[18] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[19] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[20] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[21] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[22] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[23] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[24] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[25] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[26] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[27] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[28] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[29] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[30] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |
| kvtuner | value_cache[31] | [0] | torch.float16 | cuda:0 | 0 | fp16_residual | False | key_cache[0] |

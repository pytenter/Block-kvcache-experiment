# Block-GTQ K2V2量化粒度与理论平均位宽审计

## 1. 审计对象与实验配置

本报告审计两个不同对象，并在所有结论中分开口径：

1. Block-GTQ K2V2 原方法的理论 KV cache 位宽：只计算随 token 数线性增长、为了反量化必须长期保存的 index 和 norm。
2. 当前项目自定义 LongBench buffered DynamicCache 质量验证路径：`bench/bench_longbench_blockgtq.py` 使用 `patch_model_kv_buffered`，执行 FP16 cache 上的 quantize -> dequantize -> 写回 FP16。

当前项目实验配置从代码和已有结果读取：

| 配置项 | 当前自定义LongBench实验 |
|---|---:|
| 模型 | Llama-3.1-8B-Instruct |
| `num_hidden_layers` | 32 |
| `num_attention_heads` | 32 |
| `num_key_value_heads` | 8 |
| `head_dim` | 128 |
| GQA ratio | 4 |
| K/V bits | K2V2 |
| 当前 runner `DEFAULT_MAX_INPUT` | 8192 |
| 当前 runner subtasks | qasper, hotpotqa, multifieldqa_en, passage_retrieval_en |
| 当前 runner `max_samples` | 每任务 50 条的正式结果 |
| 当前 buffered 参数 | `cache_block_size=128`, `recent_window=128`, `n_sink_token=4` |
| 当前 cache storage | FP16 HuggingFace `DynamicCache` |

代码证据：

- `bench/bench_longbench_blockgtq.py:42` 定义当前自定义 runner 的 `DEFAULT_MAX_INPUT = 8192`。
- `bench/bench_longbench_blockgtq.py:33-40` 定义当前默认 4 个 LongBench 子任务。
- `bench/bench_longbench_blockgtq.py:352-359` 默认 K2V2、`cache_block_size=128`、`recent_window=128`、`n_sink_token=4`。
- `bench/bench_longbench_blockgtq.py:379-386` 当前 runner 以 `torch_dtype=torch.float16` 加载模型。
- `bench/bench_longbench_blockgtq.py:387-397` 从模型 config 读取 layer/head/head_dim/GQA。
- `bench/bench_longbench_blockgtq.py:230-240` 当前 runner 将 buffer 参数传给 `patch_model_kv_buffered`。

## 2. 必须区分的四种位宽口径

### 2.1 Block-GTQ K2V2 标称索引位宽

Key：RoPE 二维块可被分配 1、2、3、4、5 bit；所有 RoPE 块按包含标量数加权后，平均为 2 bit/scalar。

Value：旋转后的每个 Value 标量使用一个 2-bit centroid index。

```text
b_K_index = 2.0
b_V_index = 2.0
b_KV_nominal = 2.0 bit/scalar
```

### 2.2 Block-GTQ 原方法理论有效平均位宽

主结果只计算随 token 数线性增长、为了反量化必须长期保存的数据：

- 每标量量化 index；
- per-token Key norm；
- per-token Value norm。

主结果不包含：当前自定义 recent buffer、sink buffer、remainder buffer、离线校准时间、静态 bit allocation、静态 rotation、静态 centroid、静态 boundary、Python 对象开销、CUDA allocator 开销。

使用当前正式 K2V2 的统计：

```text
K平均unique-bitwidth group数 = 4.109375
Key norm = FP16
Value norm = FP16
head_dim = 128
```

主理论结果：

```text
Block-GTQ K2V2原方法理论有效平均位宽：
2.3193359375 bit/scalar

相对FP16理论压缩率：
6.8985x
```

### 2.3 当前自定义 buffered LongBench 的理论示例

以下参数只属于当前 LongBench buffered DynamicCache 适配：

```text
cache_block_size=128
recent_window=128
n_sink_token=4
max_input=8192
```

`8192` 是当前 runner 的 `max_input` 设置，不是量化粒度，不是所有样本的实际缓存长度，也不能代表整个 LongBench 实验的平均位宽。

当 KV cache 长度恰好为 8192 时，当前自定义 4-sink + 128-recent + remainder 策略下，假设已 flush 区域真正按理想 bit packing 保存，等效位宽为：

```text
2.746856689453125 bit/scalar
```

这个数只用于当前自定义 buffered 适配的特定长度示例，不是 Block-GTQ K2V2 原方法理论有效平均位宽。

### 2.4 当前 LongBench 质量路径真实存储位宽

当前 `patch_model_kv_buffered` 路径执行：

```text
FP16 KV -> quantize -> dequantize -> 写回 FP16 DynamicCache
```

因此：

```text
当前长期Key cache = FP16
当前长期Value cache = FP16
当前真实KV cache位宽 = 16 bit/scalar
当前真实KV cache压缩率 = 1.0x
```

当前 buffer 的物理含义也要重新表述：当前整段 cache 都是 FP16；已 flush 区域只是经历了量化-反量化误差；buffer 区域没有经历量化-反量化。因此当前 buffer 更准确地表示“不注入量化误差的区域”，而不是物理上的 FP16/2-bit 混合存储区。

## 3. 代码调用链

当前自定义 LongBench 质量路径：

```text
bench/bench_longbench_blockgtq.py
  build_blockgtq_cache_patch()
    load_calibration_cache()
    build_unaccelerated_quantizers()
      K: BlockGTQPipeline, per layer/per KV head
      V: TurboQuantMSE, per layer/per KV head
    patch_model_kv_buffered()
      model.register_forward_hook(_BufferedKVPatch._hook_fn)
        read past_key_values.key_cache/value_cache
        flush selected token ranges in place
```

代码证据：

- `blockgtq/unaccelerated.py:56-103` 为每层、每个 KV head 构造 K/V quantizer。
- `blockgtq/unaccelerated.py:223-234` `_BufferedKVPatch` 保存 buffer 参数并注册 forward hook。
- `blockgtq/unaccelerated.py:248-265` hook 读取 `key_cache/value_cache`，按 `block_size + recent_window` 条件决定 flush。
- `blockgtq/unaccelerated.py:268-277` `_flush()` 对 K/V 切片调用 `compress_decompress()`，再写回原 cache dtype。

官方 Block-GTQ LongBench runner 是另一条路径：

- `third_party/blockgtq/bench/bench_longbench.py:3-6` 文件说明该 runner 使用 `patch_model_kv`，应用在 pre-RoPE projections。
- `third_party/blockgtq/bench/bench_longbench.py:405-419` Block-GTQ LongBench 分支构造 quantizer 后调用 `patch_model_kv(model, kq, vq, hd, nkv)`，没有 `patch_model_kv_buffered`。

## 4. Block-GTQ量化粒度的准确解释

### Key

对于某一层、某一个 KV head：

```text
Key shape = [T, 128]
```

RoPE split-half 配对为：

```text
(0,64), (1,65), ..., (63,127)
```

因此有 64 个 RoPE 二维块。第 i 个完整 RoPE Block 是：

```text
K[:, {i, i+64}]
```

shape 为：

```text
[T, 2]
```

包含：

```text
2T 个标量
```

必须区分：

```text
单token的RoPE二维单元：2个标量
完整序列上的RoPE Block：T x 2，共2T个标量
bit allocation粒度：一个RoPE通道对
索引编码粒度：每个标量一个索引
```

一个 RoPE Block 被分配 `b_i` bit，表示该通道对在该 layer/head 的所有 token 上都使用 `b_i`-bit 标量索引，但每个标量仍然有独立 index。

代码证据：

- `rope_utils.py:23-32` `decompose_freq_blocks()` 将 head_dim 拆成 `[..., n_freqs, 2]`，其中 block i 是 `(x[i], x[i + head_dim//2])`。
- `block_gtq_pipeline.py:117` `n_freqs = head_dim // 2`，当前 head_dim=128，所以 n_freqs=64。
- `block_gtq_pipeline.py:143-146` `total_budget = n_freqs * avg_bits`，并为 64 个 RoPE block 做 greedy allocation。
- `block_gtq_pipeline.py:337-341` 在线量化时生成每个 scalar coordinate 的 `indices_t` 并查 `_pos_centroids`。

### Value

对于一个 token、一个 KV head：

```text
Value vector shape = [128]
```

Value 的粒度：

```text
每个旋转后标量一个2-bit index
每个token的128维Value向量共享一个FP16 norm
```

代码证据：

- `tq.py:123-138` `TurboQuantMSE` 设置 `bit_width`、`n_centroids`、rotation、centroids、boundaries。
- `tq.py:216-225` `quantize_dequantize()` 对每个 `[batch, 128]` value vector 计算 norm，并对每个 coordinate 生成 index。
- `tq.py:226-239` index 立即查 centroid 并重构为 FP tensor。

## 5. Key量化全过程

当前自定义 buffered hook 截获的是 HuggingFace `DynamicCache` 中的 post-RoPE key cache。一次 `cache_block_size=128` flush 中，单层单 KV head 的 shape：

```text
原始 Key cache:
[batch, num_kv_heads, seq_len, head_dim] = [1, 8, T, 128]

被 flush 的单 head token block:
k_ref[:, h, start:end, :] = [1, 128, 128]

量化输入:
reshape(-1, head_dim).float() = [128, 128]

RoPE block 解释:
每个 token 有 64 个二维单元；完整序列的每个 RoPE Block 是 [T,2]

临时索引:
indices_t = [128, 128]

写回:
k_ref[:, h, start:end, :] = [1, 128, 128], dtype torch.float16
```

当前路径不长期保存 `indices_t` 或 K norm；它长期保存的是重构后的 FP16 cache。

## 6. Value量化全过程

一次 `cache_block_size=128` flush 中，单层单 KV head 的 shape：

```text
原始 Value cache:
[batch, num_kv_heads, seq_len, head_dim] = [1, 8, T, 128]

被 flush 的单 head token block:
v_ref[:, h, start:end, :] = [1, 128, 128]

量化输入:
reshape(-1, head_dim).float() = [128, 128]

临时 norm:
norms = [128, 1]

临时索引:
indices = [128, 128]

写回:
v_ref[:, h, start:end, :] = [1, 128, 128], dtype torch.float16
```

当前路径不长期保存 Value index 或 Value norm。

## 7. Bit allocation的离线校准与静态开销

结论：bit allocation 在离线校准阶段完成，在线推理期间固定。

流程：

1. 使用校准数据统计每层、每个 KV head、每个 RoPE 二维块的重要性或能量；
2. 在平均位宽预算下进行 greedy bit allocation；
3. 得到每层、每个 KV head 的长度 64 位宽表；
4. 在线推理时固定使用，不为新 token 重新分配。

代码证据：

- `unaccelerated.py:89-99` 读取 `layer_data[li]["q"]` 和 `layer_data[li]["k"]`，逐 layer/head 调用 `kq.calibrate(...)`。
- `block_gtq_pipeline.py:134-149` `calibrate()` 分解 RoPE block，计算 scores，然后调用 `greedy_bit_allocation()`。
- `block_gtq_pipeline.py:248-252` `effective_bits_per_dim` 是 `bit_allocation` 的平均值。
- `README.md:75-96` 官方 README 说明 bit allocation 来自 label-free Q/K energy score，并由 calibration cache 复用到 NIAH/LongBench。

为什么 bit allocation 通常不计入 KV cache 主理论平均位宽：

- 它是离线得到的静态参数；
- 不随 token 数 T 线性增长；
- index 和 norm 随 T 增长，所以计入；
- bit allocation、rotation、centroid、boundary 等一次性静态量化器开销应单独列出。

有限长度摊销补充：若 1-5 bit 位宽标签理论上使用 3 bit 编码：

```text
B_alloc = 32 * 8 * 64 * 3 = 49152 bit
```

摊到全部 K/V 标量：

```text
b_alloc(T) = 49152 / (32 * 8 * T * 128 * 2) = 0.75 / T
```

当 T=8192：

```text
b_alloc(8192) = 0.000091552734375 bit/scalar
```

这只是静态参数有限长度摊销，不加入主理论平均位宽。

## 8. 随token增长的必要元数据

Block-GTQ 原方法理论位宽只计入随 token 增长、反量化必须保存的长期数据：

| 字段 | Key | Value |
|---|---|---|
| index | 每 scalar 一个 index，按 bit allocation 加权平均 2 bit/scalar | 每 scalar 一个 2-bit index |
| norm | 每 token、每 unique-bitwidth channel group 一个 FP16 norm | 每 token、每 128D Value vector 一个 FP16 norm |
| codebook/centroid | 静态 per layer/head/group，不随 T 增长 | 静态 per layer/head，不随 T 增长 |
| rotation | 静态 per layer/head/group，不随 T 增长 | 静态 per layer/head，不随 T 增长 |
| scale/zero-point | 无 affine scale/zero-point | 无 affine scale/zero-point |

当前正式 K2V2 日志中 256 个 K quantizer 的 unique-bitwidth group 统计：

```text
histogram = {3: 12, 4: 204, 5: 40}
avg = 4.109375
```

该统计来自 `logs/longbench/blockgtq_k2v2_4tasks_50.nohup.log`，脚本用正则解析 `BlockGTQ: eff=2.00b/d, grps=...`。

## 9. Block-GTQ原方法标称位宽

K2V2 的标称索引位宽：

```text
Key 标称索引位宽 = 2.0 bit/scalar
Value 标称索引位宽 = 2.0 bit/scalar
KV 标称索引平均位宽 = 2.0 bit/scalar
```

Key 的 2 bit 是 RoPE block bit allocation 的标量平均值，不是“一个 128D vector 一个 2-bit index”。Value 的 2 bit 是每个旋转后标量 coordinate 一个 2-bit centroid index。

## 10. Block-GTQ原方法理论有效平均位宽

主计算：

```text
b_K_norm = 4.109375 * 16 / 128
         = 0.513671875 bit/scalar

b_K_eff = 2 + 0.513671875
        = 2.513671875 bit/scalar

b_V_norm = 16 / 128
         = 0.125 bit/scalar

b_V_eff = 2 + 0.125
        = 2.125 bit/scalar

b_KV_eff = (2.513671875 + 2.125) / 2
         = 2.3193359375 bit/scalar

R = 16 / 2.3193359375
  = 6.898526315789474x
```

报告主结论：

```text
Block-GTQ K2V2原方法理论有效平均位宽：
2.3193359375 bit/scalar

相对FP16理论压缩率：
6.8985x
```

## 11. 当前LongBench质量路径的真实存储

当前 `bench/bench_longbench_blockgtq.py` 不是 packed KV cache 路径。它使用 `patch_model_kv_buffered`，在 HF `DynamicCache` 上原地写回重构后的 FP16 K/V。

代码证据：

- `unaccelerated.py:5-16` 文件注释说明 unaccelerated path 是 real-but-unpacked quantization，storage 留在 full-width fp tensors。
- `unaccelerated.py:248-254` hook 读取 `pkv.key_cache` 和 `pkv.value_cache`。
- `unaccelerated.py:272-277` `_flush()` 调用 `compress_decompress()` 后写回 `k_ref/v_ref` 的原 dtype。
- `block_gtq_pipeline.py:337-341` K index 是临时 `indices_t`。
- `tq.py:224-239` V index 是临时 `indices`。

当前真实长期存储：

```text
Key = 16 bit/scalar
Value = 16 bit/scalar
KV = 16 bit/scalar
相对FP16真实压缩率 = 1.0x
```

production packed 路径存在但不是当前入口：

- `production_cache.py:69-86` production cache 分配 `k_packed/k_norms/v_packed/v_norms`。
- `quantizer.py:2104-2172` `compress_k_packed_batched()` 返回 packed K codes 和 norms。
- `quantizer.py:1843-1976` production mixed K path 对 `bw<=4` 使用 nibble-4，对 `bw>4` 使用 raw uint8。
- `quantizer.py:431-447` V 2-bit kernel 路径是 4 codes -> 1 byte。

## 12. 当前自定义buffered LongBench适配的附加分析

Buffer 定义：buffer 是暂时或永久不进入量化处理、保持原始高精度状态的一段 KV token。

当前自定义代码中三种 buffer：

1. sink buffer：前 `n_sink_token=4` 个 token；
2. recent buffer：最近 `recent_window=128` 个 token；
3. remainder buffer：尚不足一个 `cache_block_size=128` 的中间剩余 token。

这些 buffer 属于当前自定义 LongBench buffered 适配分析，不是 Block-GTQ 原方法主理论位宽的组成。

还要区分：

```text
RoPE Block：Key通道维度上的bit allocation单位
cache_block_size：当前实现一次批量处理的token数量
buffer：暂不量化或不注入量化误差的token区域
```

当前 hook 规则：

```text
avail = max(0, seq - n_sink)
needed = cache_block_size + recent_window
while avail - n_flushed >= needed:
    flush 128 tokens
```

代码证据：`unaccelerated.py:257-265`。

长度 T 的示例公式：

```text
N_flushed(T) = floor(max(0, T - n_sink - recent_window) / cache_block_size) * cache_block_size
N_buffer(T) = T - N_flushed(T)

b_eff_buffered(T) =
(N_flushed * b_original_method + N_buffer * 16) / T
```

### 当前自定义buffered适配的特定长度示例

下表是假设已 flush 区域真的按理想 packed Block-GTQ 保存时的理论示例；当前实际 LongBench 质量路径仍然全 cache FP16。

| T | flushed tokens | sink+recent+remainder tokens | KV等效位宽 | 相对FP16 | 相对全量化缓存的FP16 buffer额外位宽增量 |
|---:|---:|---:|---:|---:|---:|
| 128 | 0 | 128 | 16.000000 | 1.0000x | 13.680664 |
| 129 | 0 | 129 | 16.000000 | 1.0000x | 13.680664 |
| 1024 | 768 | 256 | 5.739502 | 2.7877x | 3.420166 |
| 8192 | 7936 | 256 | 2.746856689453125 | 5.8248x | 0.427521 |
| T -> infinity | T | 0/T | 2.319336 | 6.8985x | 0.000000 |

`2.746856689453125 bit/scalar` 只表示：当 KV cache 长度恰好为 8192 时，当前自定义 4-sink + 128-recent + remainder 策略下，假设已量化区域真正按理想 bit packing 保存时的等效位宽。它不是 Block-GTQ K2V2 原方法理论平均位宽，也不是整个 LongBench 实验的平均位宽。

8192 token 场景下，buffer token 数是 256。若按物理 FP16 buffer 估算全模型这 256 token 的 K/V 大小：

```text
256 * 32 layers * 8 KV heads * 128 dims * 2(K,V) * 2 bytes
= 33,554,432 bytes = 32 MiB
```

当前真实路径中，整段 cache 都是 FP16；上述 32 MiB 是“未注入量化误差区域”的大小，不是压缩 cache 中额外分配的唯一 FP16 区域。

## 13. 原论文与当前实验的配置差异

本地没有找到论文 PDF；`README.md` 只提供 arXiv 链接。网络受限，本次未浏览 arXiv。因此“原论文正文中的 LongBench 设置”当前代码中无法确认。下表只填写本地官方 README/代码可确认的内容。

| 项目 | Block-GTQ原方法/官方LongBench | 当前自定义LongBench实验 |
| ------------- | ------------------------ | --------------------- |
| 模型 | README LongBench 示例为 `meta-llama/Llama-3.1-8B-Instruct`，其他论文模型列表当前代码中无法完整确认 | Llama-3.1-8B-Instruct |
| LongBench任务数 | README LongBench 命令列出 4 个任务：qasper, hotpotqa, multifieldqa_en, passage_retrieval_en；vendored config 另有 8-task panel | 当前默认 4 个任务：qasper, hotpotqa, multifieldqa_en, passage_retrieval_en |
| 样本数 | 官方 runner `--max-samples` 默认 `None`，README 示例未设置；论文实际样本数当前代码中无法确认 | 每任务 50 条的正式结果 |
| 最大输入长度 | 官方 runner 默认 `DEFAULT_INPUT_CAP=31500`；复现实验脚本也可覆盖到 8192；论文实际值当前代码中无法确认 | 当前 runner 默认 `DEFAULT_MAX_INPUT=8192` |
| recent buffer | 官方 LongBench runner 没有 `recent_window` 参数，使用 `patch_model_kv`；README 只在 AIME with-buffer 设置提到 recent window 128 | 128 |
| sink buffer | 官方 LongBench runner 没有 `n_sink` 参数，使用 `patch_model_kv`；README 只在 AIME with-buffer 设置提到 sink=4 | 4 |
| 量化位置 | 官方 LongBench runner 文档写 pre-RoPE projections；`patch_model_kv` 包装 `k_proj/v_proj` | 当前 DynamicCache 位置，hook 读取 post-forward `past_key_values` |
| cache存储 | 官方 LongBench quality runner 是 unaccelerated quantize-dequantize，不是 packed cache；production packed cache 是单独 deployment 路径 | FP16 DynamicCache |
| 评测目的 | 官方方法质量结果或官方示例 | 当前阶段任务质量验证 |

证据：

- `README.md:113-122` 官方 LongBench 示例命令为 K3V3、4 个子任务。
- `README.md:125-141` README 将 no-buffer/with-buffer 放在 AIME 章节，with-buffer 标注 `sink=4, recent fp16 window=128`。
- `third_party/blockgtq/bench/bench_longbench.py:1-6` 官方 LongBench runner 使用 `patch_model_kv`，应用在 pre-RoPE projections。
- `third_party/blockgtq/bench/bench_longbench.py:261` 官方 LongBench runner 默认 `--max-input DEFAULT_INPUT_CAP`。
- `third_party/blockgtq/bench/longbench_config/__init__.py:77-80` `DEFAULT_INPUT_CAP = 31500`。
- `third_party/blockgtq/bench/bench_longbench.py:405-419` 官方 Block-GTQ LongBench 分支调用 `patch_model_kv`，没有 buffered patch。
- `third_party/blockgtq/bench/bench_aime.py:360-365` AIME runner 定义 `withbuffer`、`recent_window=128`、`n_sink=4`。
- `bench/bench_longbench_blockgtq.py:230-240` 当前自定义 LongBench runner 调用 `patch_model_kv_buffered`。

## 14. 最终汇总表

主汇总表只展示 Block-GTQ 原方法理论有效位宽和当前 LongBench 真实存储位宽；buffer 示例不在主表中。

| 项目 | Key | Value | 整体KV |
| ----------------- | --------: | --------: | --------: |
| 标称索引位宽 | 2.000000 | 2.000000 | 2.000000 |
| norm元数据平均位宽 | 0.513672 | 0.125000 | 0.319336 |
| 原方法理论有效位宽 | 2.513672 | 2.125000 | 2.319336 |
| 相对FP16理论压缩率 | 6.3650x | 7.5294x | 6.8985x |
| 当前LongBench真实存储位宽 | 16.000000 | 16.000000 | 16.000000 |
| 当前LongBench真实压缩率 | 1.0000x | 1.0000x | 1.0000x |

## 15. 可直接用于实验报告的结论

```text
1. Key的完整RoPE Block大小是多少？
   对长度T的序列，shape为[T,2]，包含2T个标量。

2. Key的bit allocation粒度是多少？
   一个RoPE通道对，即单token上的2个配对标量。

3. Key的实际编码粒度是多少？
   每个标量一个量化索引。

4. Value的编码粒度是多少？
   每个旋转后标量一个2-bit索引。

5. Value的norm共享粒度是多少？
   每个token、每个KV head的128维Value向量共享一个FP16 norm。

6. Bit allocation何时完成？
   离线校准阶段完成，在线推理期间固定。

7. Bit allocation是否计入主理论平均位宽？
   通常不计入，因为它是不随token数增长的静态参数。

8. Block-GTQ K2V2标称平均位宽是多少？
   2.0 bit/scalar。

9. Block-GTQ K2V2原方法理论有效平均位宽是多少？
   2.3193359375 bit/scalar。

10. 相对FP16理论压缩率是多少？
    6.8985x。

11. 当前LongBench中的buffer属于什么？
    当前自定义buffered DynamicCache适配，不属于原方法主理论位宽。

12. 8192是什么？
    当前LongBench runner的max_input设置，不是量化粒度。

13. 当前LongBench是否真正保存压缩KV cache？
    没有，长期cache仍为FP16 DynamicCache，真实压缩率为1.0x。
```

## 16. 尚未确认的问题

当前代码中无法确认：

- 原论文正文的 LongBench 最大输入长度、样本数和任务全集；本地没有论文 PDF，README 只有 arXiv 链接。
- 原论文正文是否在 LongBench 中使用任何 protected/recent/sink buffer；本地官方 LongBench runner 没有 buffer 参数，AIME runner 有 with-buffer 设置。
- CUDA allocator、临时 tensor peak、Python object overhead 对实际显存峰值的影响；本次任务不做系统性能测试。

已检查文件：

- `bench/bench_longbench_blockgtq.py`
- `third_party/blockgtq/README.md`
- `third_party/blockgtq/bench/bench_longbench.py`
- `third_party/blockgtq/bench/bench_aime.py`
- `third_party/blockgtq/bench/longbench_config/__init__.py`
- `third_party/blockgtq/blockgtq/unaccelerated.py`
- `third_party/blockgtq/blockgtq/block_gtq_pipeline.py`
- `third_party/blockgtq/blockgtq/tq.py`
- `third_party/blockgtq/blockgtq/production_cache.py`
- `third_party/blockgtq/blockgtq/quantizer.py`

辅助脚本运行命令：

```bash
/root/autodl-tmp/envs/kvquant/bin/python scripts/audit_blockgtq_bitwidth.py --json-output results/blockgtq_bitwidth_audit.json
```

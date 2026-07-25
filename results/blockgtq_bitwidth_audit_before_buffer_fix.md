# Block-GTQ K2V2 量化粒度与理论平均位宽审计

## 1. 当前实验配置

审计对象是 `/root/autodl-tmp/hierarchical-gtq/bench/bench_longbench_blockgtq.py` 当前 LongBench 质量实验入口，不是 packed production decode 入口。

模型配置从 `/root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct/config.json` 和现有 K2V2 结果元数据读取：

| 配置项 | 值 |
|---|---:|
| `num_hidden_layers` | 32 |
| `num_attention_heads` | 32 |
| `num_key_value_heads` | 8 |
| GQA ratio | 4 |
| `head_dim` | 128 |
| RoPE 2D block 数/头 | 64 |
| config `torch_dtype` | `bfloat16` |
| 当前 benchmark 加载 dtype | `torch.float16` |
| K bits | 2.0 |
| V bits | 2 |
| `cache_block_size` | 128 |
| `recent_window` | 128 |
| `n_sink_token` | 4 |

代码证据：

- `bench/bench_longbench_blockgtq.py:218-240` 构造 K/V quantizer 并调用 `patch_model_kv_buffered(... block_size=args.cache_block_size, recent_window=args.recent_window, n_sink_token=args.n_sink_token)`。
- `bench/bench_longbench_blockgtq.py:379-386` 以 `torch_dtype=torch.float16` 加载模型。
- `bench/bench_longbench_blockgtq.py:387-397` 读取 `head_dim`、KV head 数、layer 数和 GQA ratio。
- `bench/bench_longbench_blockgtq.py:352-359` 默认 `--k-bits 2.0 --v-bits 2 --cache-block-size 128 --recent-window 128 --n-sink-token 4`。

## 2. 代码调用链

当前质量实验调用链：

```text
bench/bench_longbench_blockgtq.py
  build_blockgtq_cache_patch()
    load_calibration_cache()
    build_unaccelerated_quantizers()
      K: BlockGTQPipeline per layer/per KV head
      V: TurboQuantMSE per layer/per KV head
    patch_model_kv_buffered()
      model.register_forward_hook(_BufferedKVPatch._hook_fn)
        read output/kwargs past_key_values
        read pkv.key_cache[li], pkv.value_cache[li]
        flush 128-token blocks in place
```

代码证据：

- `blockgtq/unaccelerated.py:56-103` `build_unaccelerated_quantizers()` 为每个 layer、KV head 构造 `BlockGTQPipeline` 和 `TurboQuantMSE`。
- `blockgtq/unaccelerated.py:223-234` `_BufferedKVPatch` 保存 `kq/vq/hd/nkv/n_layers/block_size/recent_window/n_sink` 并注册 `model.register_forward_hook`。
- `blockgtq/unaccelerated.py:242-265` hook 从 `past_key_values` 读取 `key_cache/value_cache`，按 `block_size + recent_window` 条件 flush。
- `blockgtq/unaccelerated.py:268-277` `_flush()` 对 `[B, h, start:end, :]` 切片 reshape 到 `[B*block_size, head_dim]`，调用 `compress_decompress()`，再写回原 FP16 cache。

当前入口没有构造 `BlockGTQKVManager` 或 `BlockGTQProductionCache`，因此没有 packed KV cache 对象。

## 3. Key 量化全过程

当前 buffered hook 截获的是 HuggingFace `DynamicCache` 中已经写入的 post-RoPE key cache。

一次 `cache_block_size=128` flush 中，单层单 KV head 的 Key shape 变化：

```text
原始 Key cache:
[batch, num_kv_heads, seq_len, head_dim]
= [1, 8, T, 128]

被 flush 的单 head token block:
k_ref[:, h, start:end, :]
= [1, 128, 128]

量化输入:
reshape(-1, head_dim).float()
= [128, 128], dtype float32 临时 tensor

RoPE split-half block 分解:
[128, 64, 2]

BlockGTQPipeline 内部排列:
head_dim 维按 bit allocation 排序，仍为 [128, 128]

归一化与旋转后:
y = [128, 128]

量化索引:
indices_t = [128, 128]，由 `torch.searchsorted` 临时生成

重构:
y_hat = [128, 128] -> result = [128, 128]

最终写回:
k_ref[:, h, start:end, :] = [1, 128, 128], dtype 回到原 cache dtype torch.float16
```

Key 量化核心：

- `rope_utils.py:23-32` 把 head_dim=128 拆成 64 个 RoPE 2D block，block i 是 `(x[i], x[i + 64])`。
- `block_gtq_pipeline.py:134-149` calibration 使用 Q/K 的 RoPE block 能量，调用 `greedy_bit_allocation()`。
- `block_gtq_pipeline.py:161-177` 按 bit width 对 RoPE block 排序并构造 `_head_perm/_head_perm_inv`。
- `block_gtq_pipeline.py:179-224` 每个 unique bit width 构成一个 channel group，构造 block rotation、position boundaries 和 centroids。
- `block_gtq_pipeline.py:309-357` `compress_decompress()` 中 `indices_t = torch.searchsorted(...)` 是临时索引，随后立即查 centroids 并反旋转重构。

K2V2 正式运行的 K bit allocation 统计来自 `results/longbench/blockgtq/longbench_blockgtq_k2v2_4tasks_50.json`：

```text
RoPE 2D block 总数 = 32 layers * 8 KV heads * 64 = 16384
bit histogram = {1: 3431, 2: 10187, 3: 2171, 4: 525, 5: 70}
effective K index bits/scalar = 2.0
```

256 个 K quantizer 的 unique-bitwidth group 数来自 `logs/longbench/blockgtq_k2v2_4tasks_50.nohup.log`：

```text
group_count histogram = {3: 12, 4: 204, 5: 40}
avg_groups_per_layer_head = 4.109375
```

## 4. Value 量化全过程

Value 也由同一个 hook 从 `DynamicCache.value_cache` 截获。

一次 `cache_block_size=128` flush 中，单层单 KV head 的 Value shape 变化：

```text
原始 Value cache:
[batch, num_kv_heads, seq_len, head_dim]
= [1, 8, T, 128]

被 flush 的单 head token block:
v_ref[:, h, start:end, :]
= [1, 128, 128]

量化输入:
reshape(-1, head_dim).float()
= [128, 128], dtype float32 临时 tensor

TurboQuantMSE:
norms = [128, 1]
y = x_normalized @ rotation_T = [128, 128]
indices = [128, 128]
y_hat = centroids[indices] = [128, 128]
result = (y_hat @ rotation) * norms = [128, 128]

最终写回:
v_ref[:, h, start:end, :] = [1, 128, 128], dtype torch.float16
```

代码证据：

- `unaccelerated.py:275-277` V flush 切片和 `compress_decompress()` 写回。
- `tq.py:123-138` `TurboQuantMSE` 保存 per-quantizer rotation、centroids、boundaries。
- `tq.py:216-239` `quantize_dequantize()` 对每个 128D vector 计算一个 norm，生成每个 scalar coordinate 的 index，然后立即重构。

## 5. 量化粒度定义

代码中至少有四种 “block/group”，不能混用：

| 名称 | 代码含义 | 位置 |
|---|---|---|
| cache token block | hook 每次 flush 的连续 token 数，当前 128 | `unaccelerated.py:260-264` |
| RoPE 2D block | Key head_dim 中 `(i, i+64)` 组成的 2 标量频率块 | `rope_utils.py:23-32` |
| Key bit-allocation block | 一个 RoPE 2D block，共 2 个 scalar，共享同一个 bit width | `block_gtq_pipeline.py:139-145` |
| Key norm/codebook channel group | 同一个 unique bit width 的若干 RoPE block 合并成一个 group | `block_gtq_pipeline.py:185-233` |
| Value vector group | 一个 token 的一个 128D V 向量，共用一个 norm | `tq.py:216-239` |

量化粒度表：

| 对象 | Layer 粒度 | Head 粒度 | Token 粒度 | Channel 粒度 | 一个组的标量数 | 参数共享范围 |
| ----- | -------- | ------- | -------- | ---------- | ------: | ------ |
| Key | 每层独立 quantizer | 每 KV head 独立 quantizer | flush 时 128 token 一批；索引/重构逐 token vector 独立 | bit width 分配到 RoPE 2D block；norm/codebook group 是同 bitwidth 的若干 RoPE block | bit-allocation unit = 2；单 token norm group = `d_g`；128-token cache group = `128*d_g`；整 head flush = 16384 | bit width、rotation、centroid 静态 per layer/head/group；norm 若 packed 则 per token/per group；当前质量路径不长期保存 norm/index |
| Value | 每层创建 quantizer | 每 KV head 创建 quantizer | flush 时 128 token 一批；逐 token vector 独立 | 整个 128D vector 使用同一个 V bit width 和一个 norm；每 scalar 一个 centroid index | 单 token vector = 128；128-token cache group = 16384 | rotation/centroid 静态 per layer/head；norm 若 packed 则 per token；当前质量路径不长期保存 norm/index |

最终明确：

```text
Key 的一个 cache flush 操作组由：
某一层 x 某一个 KV head x 128 个 token x 某一个 unique-bitwidth channel group
组成，共包含 128*d_g 个 K scalar。d_g 是该 group 包含的 channel 数。
但一个 K norm 元数据不管理 128*d_g 个 scalar，而是只管理同一 token 内的 d_g 个 scalar。

Value 的一个 cache flush 操作组由：
某一层 x 某一个 KV head x 128 个 token x 128 个 channel
组成，共包含 16384 个 V scalar。
但一个 V norm 元数据不管理 16384 个 scalar，而是只管理同一 token 的 128 个 scalar。
```

## 6. 长期保存的数据结构

当前 LongBench 质量路径长期驻留 cache 字段：

| 字段名称 | 代码位置 | 用途 | shape, T=8192, per layer | dtype | 元素数量 | 占用位数 | 由多少原始 KV scalar 共享 | 平均位数 |
|---|---|---|---|---|---:|---:|---:|---:|
| `past_key_values.key_cache[li]` | `unaccelerated.py:248-254` | 保存重构后的 K cache | `[1, 8, 8192, 128]` | `torch.float16` | 8388608 | 134217728 | 不共享；每 scalar 一个 FP16 | 16 |
| `past_key_values.value_cache[li]` | `unaccelerated.py:248-254` | 保存重构后的 V cache | `[1, 8, 8192, 128]` | `torch.float16` | 8388608 | 134217728 | 不共享；每 scalar 一个 FP16 | 16 |

当前 LongBench 质量路径长期驻留 quantizer 静态字段示例：

| 字段名称 | 代码位置 | 用途 | shape | dtype | 生命周期 |
|---|---|---|---|---|---|
| `BlockGTQPipeline.bit_allocation` | `block_gtq_pipeline.py:143-146` | 每个 RoPE 2D block 的 bit width | `[64]` | int64 | per layer/KV-head static |
| `_head_perm/_head_perm_inv` | `block_gtq_pipeline.py:168-177` | 按 bit width 排列 channel | `[128]` | int64 | per layer/KV-head static |
| `_block_rot_T/_block_rot_unperm` | `block_gtq_pipeline.py:179-202` | group rotation 和反旋转 | `[128,128]` | float32 | per layer/KV-head static |
| `_pos_boundaries/_pos_centroids` | `block_gtq_pipeline.py:210-224` | scalar quantizer boundary/codebook | K2V2 最大 `[128,31]`/`[128,32]` | float32 | per layer/KV-head static |
| `_group_of/_group_mask` | `block_gtq_pipeline.py:227-233` | channel 到 group 的映射 | `[128]`/`[128,n_groups]` | int64/float32 | per layer/KV-head static |
| `TurboQuantMSE.rotation/rotation_T` | `tq.py:132-138` | V dense rotation | `[128,128]` | float32 | per layer/KV-head static |
| `TurboQuantMSE.centroids/boundaries` | `tq.py:136-138` | V scalar codebook/boundary | `[4]`/`[3]` | float32 | per layer/KV-head static |

这些 static quantizer tensor 不随序列长度增长，不是 KV cache 的 per-token metadata。当前质量路径没有长期保存：

```text
量化索引: 不保存
per-token K norm: 不保存
per-token V norm: 不保存
scale: 不保存
zero-point: 不保存
offset: 不保存为 per-cache metadata
rotation 参数: 只作为 static quantizer tensor 保存
每组 bit-width 标记: 只作为 static quantizer bit_allocation 保存
group 边界/shape 信息: 只作为 static quantizer 对象字段或 Python/tensor shape 保存
padding: 当前 HF DynamicCache 路径没有量化 padding；production padded allocation 不属于当前入口
FP16 residual: 当前整个 cache 都是重构后的 FP16，不是 residual
未量化 token buffer: 逻辑上存在 sink/recent/remainder；物理上整个 cache 都是 FP16
```

## 7. 元数据开销

当前质量路径：长期 KV cache 中没有 index/norm/codebook/scale/zero-point metadata；cache 只保存 FP16 K/V。所以当前运行时 cache 元数据平均位宽为 0，真实存储位宽为 16 bit/scalar。

算法 packed 口径下，为了之后反量化必须保存：

| 字段 | Key | Value |
|---|---:|---:|
| index | 每 scalar 一个 centroid index，平均 2.0 bit/scalar | 每 scalar 一个 centroid index，2 bit/scalar |
| norm | 每 token、每 K unique-bitwidth group 一个 FP16 norm | 每 token、每 128D vector 一个 FP16 norm |
| codebook/centroid | static per layer/head/group，不随 T 增长 | static per layer/head，不随 T 增长 |
| rotation | static per layer/head/group，不随 T 增长 | static per layer/head，不随 T 增长 |
| scale/zero-point | 无 affine scale/zero-point | 无 affine scale/zero-point |

K 的 group 数使用正式 K2V2 日志：256 个 layer/head quantizer 平均 `4.109375` groups。K norm 元数据平均：

```text
b_K_norm = 16 bit * 4.109375 / 128 = 0.513671875 bit/scalar
```

Value norm 元数据平均：

```text
b_V_norm = 16 bit * 1 / 128 = 0.125 bit/scalar
```

## 8. 标称位宽

K2V2 的 “2 bit” 在当前代码中不是“一个 128D 向量一个 2-bit index”。

Key：

- `k_avg_bits=2.0` 是 RoPE 2D block bit allocation 的平均目标。
- 每个 RoPE 2D block 的两个 scalar channel 使用同一个 bit width。
- 正式运行中单个 RoPE 2D block bit width 取值为 1、2、3、4、5，整体平均 2.0 bit/scalar。
- `block_gtq_pipeline.py:143-146` 计算 `total_budget = n_freqs * avg_bits`，`n_freqs=64`。

Value：

- `v_bits=2` 是 TurboQuantMSE 对 rotated 128D vector 中每个 scalar coordinate 的 centroid index 位宽。
- `tq.py:123-128` 设置 `bit_width` 和 `n_centroids = 1 << bit_width`；K2V2 下 `n_centroids=4`。

标称位宽：

```text
Key 标称位宽 = 2.0 bit/scalar
Value 标称位宽 = 2.0 bit/scalar
KV 标称平均位宽 = 2.0 bit/scalar
```

## 9. 理论有效平均位宽

不含未量化 buffer、忽略一次性 static quantizer 开销、假设 index 真正按算法 bit width bit-pack：

```text
Key:
b_K_eff = b_K_index + b_K_norm
        = 2.0 + 0.513671875
        = 2.513671875 bit/scalar

Value:
b_V_eff = b_V_index + b_V_norm
        = 2.0 + 0.125
        = 2.125 bit/scalar

整体 KV:
b_KV_eff = (2.513671875 + 2.125) / 2
         = 2.3193359375 bit/scalar
```

这个数是“算法 packed、长序列极限、不含 sink/recent buffer”的有效位宽。它不是当前 LongBench 质量路径的真实显存位宽。

## 10. 未量化缓冲区的影响

当前 hook 的 flush 规则：

```text
avail = max(0, seq - n_sink)
needed = cache_block_size + recent_window = 256
while avail - n_flushed >= needed:
    flush [n_sink + n_flushed, n_sink + n_flushed + 128)
```

代码证据：`unaccelerated.py:257-265`。

因此长度 T 时：

```text
N_flushed(T) = floor(max(0, T - n_sink - recent_window) / cache_block_size) * cache_block_size
N_buffer(T) = T - N_flushed(T)

b_eff(T) =
(N_flushed * b_packed + N_buffer * 16) / T
```

这里 `N_buffer` 包含 sink token、recent tail 和不足一个 block 的 remainder。最坏情况下 `N_buffer < n_sink + recent_window + cache_block_size = 260`，实际最大 259 token。

按算法 packed 口径代入：

| T | flushed tokens | FP16 buffer tokens | Key eff | Value eff | KV eff | 相对 FP16 |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0 | 128 | 16.000000 | 16.000000 | 16.000000 | 1.0000x |
| 129 | 0 | 129 | 16.000000 | 16.000000 | 16.000000 | 1.0000x |
| 1024 | 768 | 256 | 5.885254 | 5.593750 | 5.739502 | 2.7877x |
| 8192 | 7936 | 256 | 2.935120 | 2.558594 | 2.746857 | 5.8248x |
| T -> infinity | T | 0/T | 2.513672 | 2.125000 | 2.319336 | 6.8985x |

8192 token 场景下，buffer token 数是 256。全模型 FP16 buffer 显存：

```text
256 tokens * 32 layers * 8 KV heads * 128 dims * 2(K,V) * 2 bytes
= 33,554,432 bytes = 32 MiB
```

当前质量路径物理上整个 cache 都是 FP16，所以以上 buffer 公式只适用于“如果有 packed cache”的算法口径；当前真实 runtime cache 没有压缩区域。

## 11. 当前实现的真实存储位宽

当前 LongBench 质量路径：

```text
理论算法位宽 != 当前 PyTorch 实现真实存储位宽
```

原因：

- `unaccelerated.py:5-16` 文件注释说明该路径是 real-but-unpacked quantization，storage 留在 full-width floating tensor。
- `unaccelerated.py:272-277` `_flush()` 调用 `compress_decompress()` 后把重构结果写回 `k_ref/v_ref`，不是写回 index 或 packed bytes。
- `block_gtq_pipeline.py:337-341` K index 是 `indices_t` 临时 tensor，随后查 `_pos_centroids` 生成 `y_hat`。
- `tq.py:224-239` V index 是临时 `indices`，随后查 centroids 并重构。

当前实现的长期 KV cache：

```text
Key = torch.float16 = 16 bit/scalar
Value = torch.float16 = 16 bit/scalar
整体 KV = 16 bit/scalar
相对 FP16 cache 压缩率 = 1.0x
```

bit packing 结论：

```text
当前 Block-GTQ LongBench 质量实现：未 bit-pack。
```

production/packed 路径另有 packing，但不是当前入口：

- `production_cache.py:69-86` production cache 分配 `k_packed/k_norms/v_packed/v_norms`。
- `quantizer.py:2104-2172` `compress_k_packed_batched()` 返回 bit-packed K codes 和 norms。
- `quantizer.py:1843-1976` production mixed K path 对 `bw<=4` 使用 nibble-4，对 `bw>4` 使用 raw uint8。
- `v_packing.py:17-28` V packed bytes 对 2-bit 是 `(D+3)//4`。
- `quantizer.py:431-447` V Triton kernel 2-bit 路径是 4 codes -> 1 byte。
- `production_cache.py:7-16` production cache 默认使用 K nibble mixed 和 V nibble fast path；这意味着 production 默认不是精确 2-bit V packed，而是 nibble-4 fast path。

## 12. 理论压缩率

三种口径：

| 口径 | KV bit/scalar | 相对 FP16 压缩率 |
|---|---:|---:|
| 标称 index only | 2.000000 | 8.0000x |
| 算法 packed，index + 必要 norm metadata，不含 buffer | 2.319336 | 6.8985x |
| 算法 packed，index + norm + 8192 token buffer | 2.746857 | 5.8248x |
| 当前 LongBench 质量路径真实 cache | 16.000000 | 1.0000x |

一次性 static quantizer tensor 不随 T 增长，长序列极限下不计入每 token KV cache 位宽。若把 static quantizer tensor 也强行摊到短序列，会得到依赖最大序列长度、layer/head 数和实现 dtype 的工程开销，不是 KV cache 算法位宽。

## 13. 最终汇总表

理论 packed 口径使用：K 平均 group 数 4.109375、K norm FP16、V norm FP16、index 精确 bit-pack、忽略一次性 static quantizer。

| 项目 | Key | Value | 整体 KV |
| ----------- | --: | ----: | ----: |
| 标称位宽 | 2.000000 | 2.000000 | 2.000000 |
| 索引平均位宽 | 2.000000 | 2.000000 | 2.000000 |
| 元数据平均位宽 | 0.513672 | 0.125000 | 0.319336 |
| buffer 平均位宽, T=8192 | 0.421448 | 0.433594 | 0.427521 |
| 理论有效位宽, 不含 buffer | 2.513672 | 2.125000 | 2.319336 |
| 理论有效位宽, T=8192 含 buffer | 2.935120 | 2.558594 | 2.746857 |
| 当前实现真实存储位宽 | 16.000000 | 16.000000 | 16.000000 |
| 相对 FP16 压缩率, 不含 buffer | 6.3650x | 7.5294x | 6.8985x |
| 相对 FP16 压缩率, T=8192 含 buffer | 5.4512x | 6.2538x | 5.8248x |
| 当前实现真实压缩率 | 1.0000x | 1.0000x | 1.0000x |

关键问题直接回答：

```text
1. K2V2 的 2 bit 对应什么对象？
   K: RoPE 2D block bit allocation 的 scalar 平均位宽；实际 block bit width 为 1-5。
   V: rotated 128D value vector 中每个 scalar coordinate 的 centroid index 位宽。

2. Key 的最小量化单元是什么？
   bit allocation 最小单元是 RoPE 2D block，即 2 个 scalar；实际 index 是每 scalar 一个。

3. Value 的最小量化单元是什么？
   每个 scalar coordinate 一个 centroid index；norm 按 128D token vector 共享。

4. 一个量化参数管理多少个标量？
   K norm 管理同一 token 内 d_g 个 scalar，平均 d_g = 128 / 4.109375 = 31.148 scalar。
   V norm 管理同一 token 内 128 个 scalar。

5. 码本由多少个标量共享？
   K centroids/rotation 是 per layer/per KV head/per bitwidth group static，供该 layer/head 的所有 token 和该 group 的 d_g channels 使用。
   V centroids/rotation 是 per layer/per KV head static，供该 layer/head 的所有 token 和 128 channels 使用。

6. 是否使用 scale 和 zero-point？
   当前 LongBench 质量路径没有 affine scale/zero-point。使用的是 norm + rotation + centroid index。

7. Key 理论有效位宽是多少？
   算法 packed 不含 buffer: 2.513671875 bit/scalar。
   8192 token 含 buffer: 2.93511962890625 bit/scalar。
   当前实际 cache: 16 bit/scalar。

8. Value 理论有效位宽是多少？
   算法 packed 不含 buffer: 2.125 bit/scalar。
   8192 token 含 buffer: 2.55859375 bit/scalar。
   当前实际 cache: 16 bit/scalar。

9. KV 理论平均位宽是多少？
   算法 packed 不含 buffer: 2.3193359375 bit/scalar。
   8192 token 含 buffer: 2.746856689453125 bit/scalar。
   当前实际 cache: 16 bit/scalar。

10. 相对于 FP16 的理论压缩率是多少？
    不含 buffer: 6.8985x。
    8192 token 含 buffer: 5.8248x。
    当前实际 cache: 1.0x。

11. 当前 PyTorch 实现是否真正达到这个压缩率？
    没有。当前 LongBench 质量路径未 bit-pack，cache 仍是 FP16。

12. cache_block_size=128 对位宽计算有什么影响？
    它决定达到 flush 条件后每次重构 128 个 token；同时造成 sink/recent/remainder 的 FP16 buffer 依赖 T。

13. 8192 token 场景下未量化 buffer 的开销是多少？
    逻辑 buffer 256 token；若按 packed 算法口径，额外把 KV 位宽从 2.3193359375 提高到 2.746856689453125。
    全模型 FP16 buffer 物理大小为 32 MiB。当前质量路径全 cache 都是 FP16。
```

## 14. 尚未确认的问题

当前代码中无法确认 CUDA allocator 对实际显存峰值的精确影响。已检查：

- 当前 LongBench 入口 `bench/bench_longbench_blockgtq.py`
- unaccelerated buffered hook `third_party/blockgtq/blockgtq/unaccelerated.py`
- K pipeline `third_party/blockgtq/blockgtq/block_gtq_pipeline.py`
- V quantizer `third_party/blockgtq/blockgtq/tq.py`
- production packed cache `third_party/blockgtq/blockgtq/production_cache.py`
- packed kernels/helpers `third_party/blockgtq/blockgtq/quantizer.py`
- V packing helper `third_party/blockgtq/blockgtq/v_packing.py`

缺少的是运行时 CUDA memory snapshot 中 allocator block、temporary tensor peak、PyTorch object overhead 的实测数据。本次任务约束是不做系统性能测试，因此没有运行显存峰值 profiling。

辅助脚本：

```bash
/root/autodl-tmp/envs/kvquant/bin/python scripts/audit_blockgtq_bitwidth.py --json-output results/blockgtq_bitwidth_audit.json
```

脚本输出文件：

```text
/root/autodl-tmp/hierarchical-gtq/results/blockgtq_bitwidth_audit.json
```

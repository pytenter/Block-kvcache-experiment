# KV Cache量化Baseline量化粒度与理论平均位宽审计

## 1. 审计范围与统一口径

本报告统一审计 FP16、KIVI、TQ-MSE、KVTuner、AQUA-KV 与现有 Block-GTQ。脚本只读取本地代码、日志、JSON/CSV 结果和已有 Block-GTQ 审计，不加载模型权重，不运行新的大规模 LongBench，不修改核心量化算法。

统一口径：主理论位宽采用无 buffer 的理想精确 bit-packing 口径；buffer 后的特定长度位宽只能作为特定长度示例，不能替代无 buffer 主理论位宽。没有代码证据的数字写为“当前无法确认”或 null。

## 2. 统一位宽定义

- 标称index位宽：只计量化 index payload，不包含 scale/zero/norm/buffer/静态 predictor 或 codebook。
- 动态元数据位宽：随 token 数线性增长且反量化必须保存的动态字段，例如 KIVI scale/zero 或 TQ/AQUA norm。
- 理想有效位宽：标称 index 精确 bit-packing 后加动态元数据；不含静态开销和 buffer。
- 当前真实存储：当前本地评测代码长期保留的数据结构位宽；quantize-dequantize 写回 FP16 时记为 16 bit/scalar。
- Buffer口径：给定长度 T 的 FP16 buffer 区域与量化区加权位宽；不能替代无 buffer 主理论位宽。

## 3. 当前模型与KV形状

- 模型：`/root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct`
- num_layers=32，num_kv_heads=8，head_dim=128，T=512
- 每层单个 K 或 V cache shape：`[1, 8, 512, 128]`。

## 4. FP16基线

FP16 Key/Value 均为 scalar 存储，K/V/KV 平均均为 16 bit/scalar，无动态元数据、无静态量化开销、无量化 buffer。

## 5. KIVI审计

### 5.1 代码调用链

当前无法确认独立 KIVI 仓库；本报告审计当前评测中通过 KVTuner flexible_quant 实现的 KIVI baseline：`bench/bench_longbench_kvtuner.py --method kivi` -> `FlexibleVanillaQuantizedCache` -> `VanillaQuantizer`。

### 5.2 Key量化粒度

输入 shape 为 `[B,H_kv,T,D]`。axis_key=0 在当前 VanillaQuantizer 中表示不转置，工作 tensor 仍为 `[B,H_kv,T,D]`，随后 reshape 为 `[B*H_kv*T*(D/64),64]` 并沿 dim=1 求 min/max；scale/zero shape 为 `[B*H_kv*T*(D/64)]`。因此语义粒度是每 token、每 KV head、每 head_dim 64标量组一个 scale/zero，不应只按 axis=0 命名。

### 5.3 Value量化粒度

输入 shape 为 `[B,H_kv,T,D]`。axis_value=1 会把最后两维转成 `[B,H_kv,D,T]`，随后 reshape 为 `[B*H_kv*D*(T/64),64]` 并沿 dim=1 求 min/max；scale/zero shape 为 `[B*H_kv*D*(T/64)]`。因此语义粒度是每 KV head、每 value channel、每连续64个token位置一个 scale/zero。

### 5.4 动态元数据

KIVI 每 64 标量保存一个 FP16 scale 和一个 FP16 zero-point，动态元数据为 0.5 bit/scalar。当前无法确认 exact 2-bit packing；代码 tensor dtype 为 torch.int8。

### 5.5 Residual Buffer

residual_length=128。T=512 时按 cap 计算，高精度 token 数为 128，buffered 理论 KV 位宽为 5.875；一次 full-prefill 调用后 residual 可为 0，本次 512-token full-prefill 实测 residual_tokens=0。

### 5.6 理论有效位宽

标称 K/V=2/2，计入 scale/zero 动态元数据后，K=2.5、V=2.5、KV=2.5 bit/scalar。

### 5.7 当前真实存储

当前 512-token full-prefill 真实长期存储为 int8 code + FP16 scale/zero，未保留 FP16 residual buffer；实测 whole cache 为 8.5 bit/scalar，不是真实 packed 2-bit cache。

## 6. TQ-MSE审计

### 6.1 代码调用链

`third_party/blockgtq/bench/bench_longbench.py --method tq_mse` 构造 `TurboQuantMSE`，再由 `patch_model_kv` 包装 `k_proj/v_proj`；当前路径 quantize-dequantize 后返回 FP16。

### 6.2 Key量化粒度

Key 以每 token、每 KV head 的完整 128D 向量为归一化单位，先取完整 128D L2 norm，再旋转并对每个坐标生成 scalar centroid index；所有 Key 维度统一位宽。

### 6.3 Value量化粒度

Value 与 Key 同样按每 token、每 KV head 的 128D 向量归一化；当前 Block-GTQ unaccelerated 路径中的 Value quantizer 与 TQ-MSE 相同，均为 `TurboQuantMSE(d=head_dim, bit_width=v_bits, seed=1000+head)`。

### 6.4 动态元数据

当前 quantize-dequantize 临时路径在 `out.float()` 后产生 FP32 norm；按 128D 向量计，K/V norm 共享粒度均为 128 标量。Block-GTQ production cache 中 K/V norms 长期 tensor dtype 为 FP16，但当前没有确认 standalone TQ-MSE K/V production cache；当前 LongBench 路径不长期保存 norm/index。

### 6.5 理论有效位宽

K2V2 口径下标称 KV=2。当前无法确认 standalone production packed TQ-MSE cache 的长期 norm dtype，因此正式有效位宽设为 null；条件值为 FP16 norm: 2.125 bit/scalar，FP32 norm: 2.25 bit/scalar。

### 6.6 当前真实存储

当前真实存储为 FP16 DynamicCache，KV=16 bit/scalar。TQ-MSE 和 Block-GTQ 在相同 index 预算下的差异主要在 Key：TQ-MSE 全 128D 统一位宽，Block-GTQ 按 RoPE 通道对混合位宽分配；Value 当前相同。

## 7. KVTuner审计

### 7.1 搜索粒度

当前结果使用 per-layer K/V 独立位宽 YAML；本次未选 per-head 配置。底层仍依赖 KIVI-style `FlexibleVanillaQuantizedCache` + `VanillaQuantizer`。

### 7.2 当前配置

配置文件：`/root/autodl-tmp/hierarchical-gtq/third_party/kvtuner/calibration_presets/Meta-Llama-3.1-8B-Instruct_kivi_KVTuner4_0.yaml`；residual_length=128，q_group_size=64，axis_key=0，axis_value=1，asymmetric affine。

### 7.3 位宽分布

K histogram={'2': 9, '4': 22, '8': 1}；V histogram={'2': 25, '4': 6, '8': 1}；pair histogram={'K2_V2': 9, 'K4_V2': 16, 'K4_V4': 6, 'K8_V8': 1}。逐层 K/V 位宽：L0:K8/V8; L1:K4/V4; L2:K4/V4; L3:K4/V4; L4:K2/V2; L5:K2/V2; L6:K4/V2; L7:K4/V4; L8:K4/V2; L9:K4/V2; L10:K4/V2; L11:K4/V2; L12:K4/V2; L13:K2/V2; L14:K4/V2; L15:K4/V2; L16:K4/V2; L17:K2/V2; L18:K4/V2; L19:K4/V2; L20:K4/V2; L21:K2/V2; L22:K4/V2; L23:K2/V2; L24:K2/V2; L25:K2/V2; L26:K4/V2; L27:K2/V2; L28:K4/V2; L29:K4/V4; L30:K4/V2; L31:K4/V4。

### 7.4 底层量化器元数据

每 64 标量一个 FP16 scale + FP16 zero-point；code tensor dtype 为 torch.int8；当前无法确认 exact bit-packing。KVTuner 的 3.0625 名义 KV 位宽不包含元数据。

### 7.5 理论有效位宽

名义平均：K=3.5625，V=2.5625，KV=3.0625。计入元数据后：K=4.0625，V=3.0625，KV=3.5625 bit/scalar。

### 7.6 当前真实存储

当前 512-token full-prefill 真实长期存储为 int8 code + FP16 scale/zero，未保留 FP16 residual buffer；实测 whole cache 为 8.5 bit/scalar。

## 8. AQUA-KV审计

### 8.1 代码调用链

`bench/bench_longbench_aquakv.py` -> `get_aqua_cache` -> `TreatPrefixSeparately` -> `PredictorHiggsCache` -> `SingleChunkQuantizedCacheWithPredictors` -> `HiggsQuantizer`。当前 runner 设置 `save_dequantized_values=True`。

### 8.2 Predictor与Residual

Predictor 覆盖层 1..31，层 0 无 predictor；Key/Value predictor 分开。checkpoint 大小 390379770 bytes，总静态参数量 97581056。Predictor 是静态参数，不计入主 KV Cache 位宽。

### 8.3 HIGGS/EDENN编码粒度

代码中 d 表示 EDENN vector quantization group dimension，n 表示 lattice/codebook size。d=2,n=16 表示一个 index 编码 2 个标量，理想 index 位宽为 2 bit/scalar；不能把 d=2 直接写成 2 bit。层 0 使用 d=2,n=256，即 4 bit/scalar index。

### 8.4 动态元数据

每 token、每层、每 K 或 V 合并 8 个 KV heads 为 1024D 向量，保存 1 个 FP32 norm；动态 norm 元数据为 0.03125 bit/scalar。无 scale/zero-point，未保存 residual mean。

### 8.5 静态Predictor开销

Predictor checkpoint、线性层权重和 bias 是静态开销，可单独摊销，但不加入主 KV 位宽。

### 8.6 理论有效位宽

按 32 层加权，层 0 4-bit index，层 1..31 2-bit index，加 FP32 norm 后无 buffer 理想 KV=2.09375 bit/scalar。prefix+recent cap 的 T=8192 buffered 理论 KV=5.678955。

### 8.7 当前真实存储

当前 LongBench runner 完成 chunk 后保存 dequantized FP16 cache，当前真实存储为 16 bit/scalar，不是真正保存 packed cache。

## 9. Block-GTQ现有审计摘要

现有审计来自 `results/blockgtq_bitwidth_audit.md/json`，本报告只引用不覆盖。Block-GTQ K2V2 标称 index KV=2.0，动态元数据=0.319336，理想有效 KV=2.319336 bit/scalar，当前质量路径真实存储=16 bit/scalar。

2.319336只适用于当前Llama-3.1-8B K2V2校准配置，并且属于理想精确bit-packing口径。

## 10. 统一量化粒度对比

| 方法 | Key量化粒度 | Value量化粒度 | Index粒度 | 标称index位宽 | 动态元数据位宽 | 理想有效位宽 | Buffer | 静态开销 | 当前真实存储 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 | scalar | scalar | scalar | 16 | 0 | 16 | 无 | 无 | 16 |
| KIVI | scale/zero shared by 64 contiguous head_dim scalars within one token and one KV head; scale shape [B*H*T*(D/64)] | scale/zero shared by 64 consecutive token positions for one value channel and one KV head after [B,H,T,D]->[B,H,D,T]; scale shape [B*H*D*(T/64)] | scalar affine code; nominal 2-bit requested but current code tensor dtype is torch.int8 | 2 | 0.5 | 2.5 | residual_length=128 | FlexibleQuantizedCacheConfig | 8.5 |
| TQ-MSE | one full 128D vector per token per KV head, uniform TurboQuantMSE bit width | one full 128D vector per token per KV head, same TurboQuantMSE value quantizer as Block-GTQ unaccelerated path | one centroid index per scalar coordinate after full-vector norm and rotation | 2 | 未确认 | 未确认 | 无 | rotation/codebook | 16 |
| KVTuner | layer mixed; 当前未选 per-head | layer mixed; 当前未选 per-head | 依赖底层 KIVI-style VanillaQuantizer | 3.0625 | 0.5 | 3.5625 | residual_length=128 | 配置表 | 8.5 |
| AQUA-KV | per token per layer, all KV heads combined into one 1024D vector; layer 0 uses d=2,n=256, layers 1..31 use predictor residual HIGGS d=2,n=16 | same HIGGS granularity as Key; value predictor input is reconstructed current-layer K plus previous-layer V | one uint8 code/index per EDENN d=2 vector; ideal packed payload is ceil(log2(n))/2 bits per scalar | 2.0625 | 0.03125 | 2.09375 | prefix=4,recent=128 | predictor | 16 |
| Block-GTQ | RoPE通道对分配、scalar index | scalar index | scalar | 2 | 0.319336 | 2.319336 | 主口径无 | calibration/rotation/codebook | 16 |

## 11. 统一理论位宽对比

主理论位宽不计 buffer 和静态 predictor/rotation/codebook。KIVI=2.5，TQ-MSE正式packed-cache位宽当前无法确认（条件值：FP16 norm 为2.125，FP32 norm 为2.25），KVTuner=3.5625，AQUA-KV=2.09375，Block-GTQ=2.319336，FP16=16。不同方法的 norm/scale dtype、packing 与当前真实存储不同，不能只按论文标称 bit 排名。

## 12. Buffer与特殊高精度区域对比

buffer后的特定长度位宽不能替代无buffer主理论位宽。

| 方法 | sink buffer | recent/residual sliding window | remainder | 第一层高精度 | 特殊未量化层 | buffer长度 | T=512高精度token数 | 无buffer理想位宽 | buffered理论位宽 | 当前真实存储 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 | 无 | 无 | 无 | 否 | 无 | 0 | 0 | 16 | 16 | 16 |
| KIVI | 无 | residual | 无 | 否 | 无 | 128 | cap=128; full-prefill exact=0; streaming after T=127 | 2.5 | 5.875 | 8.5 |
| TQ-MSE | 无 | 无 | 无 | 否 | 无 | 0 | 0 | 未确认 | 未确认 | 16 |
| KVTuner | 无 | residual | 无 | 配置层0为K8/V8，不是buffer | 无 | 128 | 128 | 3.5625 | 6.671875 | 8.5 |
| AQUA-KV | 无 | recent | chunk buffer | 否；第一层量化为HIGGS d=2,n=256 | prefix token FP16 | prefix=4,recent=128 | full-prefill=4; cap=132 | 2.09375 | 5.678955 | 16 |
| Block-GTQ | 当前custom adapter n_sink_token=4 | recent_window=128 | cache_block remainder | 否 | 无 | 主口径无；custom示例sink+recent+remainder=256 | 256 | 2.319336 | 2.746857 | 16 |

## 13. 当前代码真实存储对比

KIVI/KVTuner 当前代码长期量化区保存 int8 code 加 FP16 scale/zero；TQ-MSE、AQUA-KV 和当前 Block-GTQ 质量路径会把量化结果反量化后写回 FP16 DynamicCache。四种方法当前评测代码是否真正保存 packed cache：KIVI 否，TQ-MSE 否，KVTuner 否，AQUA-KV 否；Block-GTQ 当前质量路径也否。

## 14. 现有LongBench质量结果

以下结果由脚本从 `results/longbench` JSON 与 `results/experiment_records/unified_longbench_baselines_20260721/*.csv` 重新读取；未运行的新实验写为尚未运行。任务数、样本数、max_input、buffer 或 generation 参数不同的结果不能标记为公平比较。当前 Block-GTQ buffered 结果不能当作无 buffer 原方法结果。

| 方法 | 配置 | 模型 | 任务 | 样本数 | max_input | Buffer | 平均分 | 结果来源 | 是否可直接比较 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP16_BlockGTQ_runner | FP16 | /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct | qasper,multifieldqa_en,hotpotqa,2wikimqa,gov_report,trec,passage_retrieval_en,lcc | 50 | 8192 | 无或结果未记录 | 55.53625 | results/longbench/blockgtq/longbench_llama31_8b_fp16_n50.json | 是 |
| Uniform_TurboQuant-MSE_K3V3_BlockGTQ_runner | K3V3 | /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct | qasper,multifieldqa_en,hotpotqa,2wikimqa,gov_report,trec,passage_retrieval_en,lcc | 50 | 8192 | 无或结果未记录 | 53.645 | results/longbench/blockgtq/longbench_llama31_8b_tqmse_k3v3_n50.json | 是 |
| Block-GTQ_K3V3_original | K3V3 | /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct | qasper,multifieldqa_en,hotpotqa,2wikimqa,gov_report,trec,passage_retrieval_en,lcc | 50 | 8192 | 无或结果未记录 | 54.0075 | results/longbench/blockgtq/longbench_llama31_8b_blockgtq_k3v3_n50.json | 是 |
| Uniform_TurboQuant-MSE_K2V2_BlockGTQ_runner | K2V2 | /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct | qasper,multifieldqa_en,hotpotqa,2wikimqa,gov_report,trec,passage_retrieval_en,lcc | 50 | 8192 | 无或结果未记录 | 37.8625 | results/longbench/blockgtq/longbench_llama31_8b_tqmse_k2v2_n50.json | 是 |
| Block-GTQ_K2V2_original | K2V2 | /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct | qasper,multifieldqa_en,hotpotqa,2wikimqa,gov_report,trec,passage_retrieval_en,lcc | 50 | 8192 | 无或结果未记录 | 50.3425 | results/longbench/blockgtq/longbench_llama31_8b_blockgtq_k2v2_n50.json | 是 |
| FP16_KVTuner_runner | FP16 | /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct | qasper,multifieldqa_en,hotpotqa,2wikimqa,gov_report,trec,passage_retrieval_en,lcc | 50 | 8192 | 无或结果未记录 | 55.46875 | results/longbench/kvtuner/longbench_llama31_8b_kvtuner_env_fp16_n50.json | 否 |
| KIVI_K2V2 | K2V2, residual=128, group=64 | /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct | qasper,multifieldqa_en,hotpotqa,2wikimqa,gov_report,trec,passage_retrieval_en,lcc | 50 | 8192 | residual=128 | 43.3525 | results/longbench/kvtuner/longbench_llama31_8b_kivi_k2v2_n50.json | 否 |
| KVTuner_KIVI4_0_mixed | avgK=3.5625, avgV=2.5625, residual=128, group=64 | /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct | qasper,multifieldqa_en,hotpotqa,2wikimqa,gov_report,trec,passage_retrieval_en,lcc | 50 | 8192 | residual=128 | 54.07875 | results/longbench/kvtuner/longbench_llama31_8b_kvtuner_kivi4_0_n50.json | 否 |
| AQUA-KV_prefix4_recent128_L0-4bit_L1-31-2bit | edenn_d=2, edenn_n=16, prefix=4, recent=128 | /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct | qasper,hotpotqa,multifieldqa_en,2wikimqa,gov_report,trec,passage_retrieval_en,lcc | 50 | 8192 | prefix=4, recent=128 | 55.55375 | results/longbench/aquakv/longbench_aquakv_8tasks_50.json | 否 |
| Block-GTQ_K2V2_buffered_4tasks_50 | 当前无法确认 | /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct | qasper,hotpotqa,multifieldqa_en,passage_retrieval_en | 50 | 8192 | sink=4, recent=128, block=128 | 55.06 | results/longbench/blockgtq/longbench_blockgtq_k2v2_4tasks_50.json | 否 |

## 15. 尚缺失的实验数据

- KIVI/KVTuner/AQUA-KV/TQ-MSE/Block-GTQ 的真实 KV cache bytes/token 或 packed-cache 常驻显存测量。
- AQUA-KV 在 save_dequantized_values=False 或生产压缩缓存路径下的长期 code/norm 存储审计。
- TQ-MSE 生产 packed-cache 路径；当前 LongBench 路径只 quantize-dequantize 并写回 FP16 DynamicCache。
- Buffered Block-GTQ K2V2 完整 8任务x50 结果；当前 buffered 结果不能当作无 buffer 原方法结果。
- KIVI/KVTuner 与 Block-GTQ runner 的全任务 runner parity 证据；已有分数只能带 caveat 跨 runner 对照。
- 统一 buffer ablation：KIVI residual_length、AQUA prefix/recent、Block-GTQ sink/recent/remainder。

## 16. 下一步实验建议

- P0：补齐真实 KV cache bytes/token 和 packed-cache 常驻显存测量，优先 KIVI/KVTuner/AQUA-KV/Block-GTQ。
- P1：若 buffered Block-GTQ 要作为主 baseline，先跑完整 8任务x50，再做 sink/recent/remainder ablation。
- P2：为 TQ-MSE 增加生产 packed-cache 路径或明确只作为质量 oracle，不再把 quantize-dequantize 路径写成压缩缓存。
- P3：补充 KIVI/KVTuner/AQUA-KV 与 Block-GTQ runner 的 parity 证据。

## 17. 未确认问题

- 当前无法确认所有方法的 exact bit-packing 运行时实现；KIVI/KVTuner code tensor 为 int8，AQUA idx 为 uint8。
- 当前无法确认 TQ-MSE packed-cache norm dtype；现有 LongBench 路径不长期保存 norm/index。
- 当前无法确认所有 result JSON 的 generation 参数；需结合 runner 默认参数和日志补齐。
- 当前无法确认 KVTuner per-head 搜索结果用于本次 LongBench；当前结果使用 per-layer YAML。

## 18. 真实KV Cache bytes/token测量计划/结果

已新增 `scripts/measure_kv_cache_storage.py`，输出 `results/kv_cache_storage_measurement.json/md`。脚本递归统计 cache 对象中长期保留的 tensor storage，按 index/scale/zero_point/norm/fp16_residual/key_cache/value_cache 与静态 predictor/quantizer 开销分类；不使用 `torch.cuda.max_memory_allocated`，不把临时 tensor 计入长期 cache。

最新测量结果由本报告生成时从 `results/kv_cache_storage_measurement.json` 读取，不硬编码。当前只完成 KIVI/KVTuner 的 T=512 小规模 storage 测量；未运行 2048、8192 或 LongBench。

| 方法 | T | 状态 | Dynamic KV bytes | Bytes/token | bit/scalar | 相对FP16 |
| --- | --- | --- | --- | --- | --- | --- |
| kivi | 512 | ok | 35651584 | 69632 | 8.5 | 1.882353 |
| kvtuner | 512 | ok | 35651584 | 69632 | 8.5 | 1.882353 |

### KIVI/KVTuner 512-token配置与residual结论

KIVI/KVTuner 512-token 存储测量实际使用 `axis_key=0, axis_value=1, group_size=64, residual_length=128, force_quant=False`。KVTuner YAML 只提供逐层 K/V bit 宽，axis 由 runner/cache config 传入，未交换 Key/Value axis。

| 方法 | axis_key | axis_value | group_size | residual_length | force_quant | 配置文件路径 | cache class | quantizer class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kivi | 0 | 1 | 64 | 128 | False | 未确认 | FlexibleVanillaQuantizedCache | VanillaQuantizer |
| kvtuner | 0 | 1 | 64 | 128 | False | /root/autodl-tmp/hierarchical-gtq/third_party/kvtuner/calibration_presets/Meta-Llama-3.1-8B-Instruct_kivi_KVTuner4_0.yaml | FlexibleVanillaQuantizedCache | VanillaQuantizer |

量化粒度按 scale/zero-point 共享范围定义：KIVI Key 一个 scale/zero-point 管理同一 token、同一 KV head 内连续 64 个 head_dim 标量；KIVI Value 一个 scale/zero-point 管理同一 KV head、同一 value channel 内连续 64 个 token 位置。当前实际运行配置不是标准 KIVI Key per-channel、Value per-token 的 `axis_key=1, axis_value=0` 示例。

| 方法 | requested_seq_len | actual_cached_tokens | quantized_tokens | residual_tokens | residual_length | force_quant | quantized_data_bytes | scale_bytes | zero_point_bytes | residual_key_bytes | residual_value_bytes | total_residual_bytes | dynamic_cache_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kivi | 512 | 512 | 512 | 0 | 128 | False | 33554432 | 1048576 | 1048576 | 0 | 0 | 0 | 35651584 |
| kvtuner | 512 | 512 | 512 | 0 | 128 | False | 33554432 | 1048576 | 1048576 | 0 | 0 | 0 | 35651584 |

若 512-token cache 中存在 384 个 8.5 bit/scalar 量化 token 和 128 个 FP16 residual token，whole-cache 位宽应为 `(384 * 8.5 + 128 * 16) / 512 = 10.375 bit/scalar`。当前 residual K/V 实测为 0 bytes；若真实保留 128 个 FP16 K/V token，理论 residual tensor 应接近 16 MiB。

| 方法 | quantized_region_bits_per_scalar | residual_buffer_bits_per_scalar | whole_cache_bits_per_scalar | 384量化+128残差理论 | 128-token FP16 residual理论bytes | 原8.5结果含义 |
| --- | --- | --- | --- | --- | --- | --- |
| kivi | 8.5 | 0 | 8.5 | 10.375 | 16 MiB | 当前 512-token full-prefill 实际全 cache 位宽；force_quant=False 使 first-prefill 分支量化全部 512 token，residual_tokens=0，因此不是包含 128-token FP16 residual 的加权结果。 |
| kvtuner | 8.5 | 0 | 8.5 | 10.375 | 16 MiB | 当前 512-token full-prefill 实际全 cache 位宽；force_quant=False 使 first-prefill 分支量化全部 512 token，residual_tokens=0，因此不是包含 128-token FP16 residual 的加权结果。 |

完整 tensor breakdown 见 `results/kv_cache_storage_measurement.json` 和 `results/kv_cache_storage_measurement.md`。

### 最终问题回答

1. KIVI一个scale和zero-point管理多少个Key标量？64。
2. KIVI一个scale和zero-point管理多少个Value标量？64。
3. KIVI计入元数据后的理论位宽是多少？K=2.5，V=2.5，KV=2.5 bit/scalar。
4. KIVI的residual buffer对T=512位宽影响是多少？若按128-token cap，8.5 bit/scalar量化区会升到10.375；但本次full-prefill实测 residual_tokens=0，whole cache 为8.5。
5. TQ-MSE的Key norm共享粒度是什么？每 token、每 KV head 的完整128D向量。
6. TQ-MSE的Value norm共享粒度是什么？每 token、每 KV head 的完整128D向量；临时norm dtype为FP32，当前runner不长期保存。
7. TQ-MSE和Block-GTQ在相同index预算下差在哪里？Key：TQ-MSE统一全维位宽，Block-GTQ按RoPE通道对混合位宽；Value当前相同。
8. KVTuner当前配置中每层或每head的K/V位宽是什么？当前为per-layer YAML，逐层见JSON `methods.kvtuner.layerwise_config`；未选per-head。
9. KVTuner名义位宽和计入元数据后的位宽分别是多少？名义KV=3.0625；计入元数据后KV=3.5625。
10. KVTuner使用的底层量化scheme是什么？KIVI-style asymmetric affine `FlexibleVanillaQuantizedCache` + `VanillaQuantizer`，group_size=64。
11. AQUA-KV的d和n在代码中具体表示什么？d是EDENN向量量化组维度，n是lattice/codebook大小。
12. AQUA-KV一个index编码多少个标量？当前d=2时一个index编码2个标量。
13. AQUA-KV的动态norm或scale粒度是什么？每token、每层、每K或V的1024D合并KV-head向量一个FP32 norm。
14. Predictor是否计入主KV Cache位宽？否。
15. Predictor的静态参数量和文件大小是多少？参数量=97581056，checkpoint=390379770 bytes。
16. 四种方法当前评测代码是否真正保存packed cache？KIVI/KVTuner保存int8 code而非exact bit-pack；TQ-MSE/AQUA-KV写回FP16；Block-GTQ当前质量路径写回FP16，production packed cache未在当前LongBench质量路径中行使。
17. 哪些LongBench结果可以公平直接比较？同一Block-GTQ runner内的FP16、Uniform TurboQuant-MSE K2V2/K3V3、Block-GTQ原始K2V2/K3V3可直接协议比较；KIVI/KVTuner/AQUA-KV只能带caveat跨runner对照。
18. 下一步还缺哪些实验？真实KV bytes/token、packed-cache路径审计、buffered Block-GTQ完整8x50、buffer ablation、cross-runner parity。

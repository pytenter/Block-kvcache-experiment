# AQUA-KV baseline 固化与 Block-GTQ LongBench 接入记录

日期：2026-07-20

## 固定输入

- 模型：`/root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct`
- LongBench pin：`2e00731f8d0bff23dc4325161044d0ed8af94c1e`
- AQUA-KV Python：`/root/autodl-tmp/envs/aquakv/bin/python`
- AQUA-KV base commit：`e744183f2f3a4a90381f20a6975456871fd1ae29`
- Block-GTQ commit：`3fe14e7d4b8a6c85402818f7e22052527ed42e93`

## AQUA-KV predictor

- 路径：`/root/autodl-tmp/hierarchical-gtq/results/aquakv/predictors/llama31_8b_wikitext2_n8_s2048_higgs2bit_smoke_fixed.pt`
- 大小：373M
- SHA256：`c09d62a77c6db972f8c9f755e1daec139f91af9ab379eb4d26c2ed632be1036f`
- 校验结论：与预期一致，未重新生成、未覆盖。

## AQUA-KV 参数

- predictor 训练来源：WikiText2 smoke fixed predictor。
- HIGGS 后缀残差量化：`edenn_d=2`, `edenn_n=16`, 名义 2-bit。
- `hadamard_groupsize=1024`。
- 第一层：官方 `get_aqua_cache` 使用 HIGGS `d=2,n=256`，名义 4-bit。
- 第 1 到 31 层：HIGGS `d=2,n=16`，名义 2-bit。
- `prefix_size=4`，`recent_buffer_size=128`。
- prefix tokens 和 recent buffer 未量化，因此不能声称实际平均位宽严格等于 2.0625 bit。

## AQUA-KV 已验证 LongBench 结果

4 任务 × 50 条，`max_input=8192`：

| 方法 | qasper | hotpotqa | multifieldqa_en | passage_retrieval_en | avg_normalized | 总耗时 |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 43.14 | 42.52 | 58.55 | 76.00 | 55.05 | 约 275.5s |
| AQUA-KV HIGGS d=2,n=16 | 45.01 | 42.49 | 60.43 | 76.00 | 55.98 | 约 583.2s |

## AQUA-KV 本地修改审查

- `aquakv/cache_utils.py`：predictor 前向时将输入转换到 predictor 权重 dtype，输出再转回原 cache dtype；属于 LongBench 推理所需兼容修改和环境 dtype 兼容修改；不改变 HIGGS 量化定义；不影响已生成 predictor 的训练复现；建议保留，单独提交为 `AQUA-KV inference predictor dtype compatibility`。
- `aquakv/linear_utils.py`：为线性回归矩阵、伪逆和输出权重增加 finite 检查；属于 predictor 训练阶段稳定性/诊断修改；不改变量化定义；有限输入下不改变训练结果，遇到 NaN/Inf 会提前失败；建议保留，和训练健壮性修改同组提交。
- `aquakv/quantizers.py`：为 HIGGS 输入、scale、Hadamard 和反量化增加 finite 检查，并对 zero scale 使用安全 denominator；属于训练/量化稳定性修改；正常非零块不改变 HIGGS 定义，零范数块从 NaN 风险变成确定行为；可能影响含零块训练的可复现性，但方向是修复；建议保留，和训练健壮性修改同组提交。
- `train_predictors.py`：增加 dtype parser、参数校验、HIGGS grid 校验、finite 检查、MSE 计算 dtype 对齐、safe equiv bits、输出目录创建；属于 predictor 训练所需正式兼容和环境兼容修改；不改变 LongBench 推理；对有限正常数据的 predictor 权重训练路径基本不变，但会改变错误处理和指标计算健壮性；建议保留，和训练健壮性修改同组提交。

未发现需要立即回退的临时调试代码。finite 检查属于防御性诊断，若要提交，可在 commit message 中明确其训练稳定性目的。

## AQUA-KV 补丁备份

- 全量补丁：`results/experiment_records/aquakv_validated_20260720/patches/aquakv_all_local_changes.patch`
- `cache_utils.py`：`results/experiment_records/aquakv_validated_20260720/patches/aquakv_cache_utils.patch`
- `linear_utils.py`：`results/experiment_records/aquakv_validated_20260720/patches/aquakv_linear_utils.patch`
- `quantizers.py`：`results/experiment_records/aquakv_validated_20260720/patches/aquakv_quantizers.patch`
- `train_predictors.py`：`results/experiment_records/aquakv_validated_20260720/patches/train_predictors.patch`
- base commit：`results/experiment_records/aquakv_validated_20260720/aquakv_base_commit.txt`
- worktree status：`results/experiment_records/aquakv_validated_20260720/aquakv_worktree_status.txt`
- diff 检查记录：`results/experiment_records/aquakv_validated_20260720/aquakv_diff_checks.txt`

## 当前代码 SHA256

- `bench/bench_longbench_aquakv.py`：`bdf8fb1e45a60dc8a4ca572a76e317cbde0c7be7649cdbcd56081d6ea7ac2bc9`
- `bench/bench_longbench_blockgtq.py`：`0823952449277c36d108a08ebe4ca2d1863a805bcc3167e7a836c2f43d3e2e3b`
- `third_party/aquakv/aquakv/cache_utils.py`：`37bbc23a4e7ed0c8f1e1817badad0ca67cf0576f09759b5b562de0ddba6bf055`
- `third_party/aquakv/aquakv/linear_utils.py`：`d3314173f54ce68365fe5da8ad99cb4ae4e8173b258218c715b0e852f6632751`
- `third_party/aquakv/aquakv/quantizers.py`：`da6e3299d20df1df9b6ad8650f7223400d7e4b420a3854577291382e8e2f0725`
- `third_party/aquakv/train_predictors.py`：`028efdc266988bf132f94532a938ac3f7f741854b3de33a5643505e2a89fc96a`

## Block-GTQ 原有结构判断

- 已存在 runner：`third_party/blockgtq/bench/bench_longbench.py`。
- Llama-3.1-8B-Instruct：runner 默认和 README 均支持 Llama，校准 cache 会检查 `nkv/head_dim`。
- transformers 当前版本：原 runner 可用 `AutoModelForCausalLM` + `attn_implementation=sdpa`，但未强制 `local_files_only=True`，元数据也较少。
- GQA：通过 `num_key_value_heads`、`head_dim` 和 `calib_q/calib_k` 形状支持，Llama 3.1 8B 为 32 heads、8 KV heads、GQA group 4。
- cache 重建：原 runner 不显式传入 cache；`generate` 每条样本内部会创建新 cache，但 Block-GTQ 原 runner 是 projection wrapper，不是 KV cache hook。
- 协议一致性：原 runner 与 AQUA-KV 使用同一 vendored LongBench config/scorer/prompt/chat template/middle truncation/generation 参数和 avg 计算；需要正确设置数据目录才能完全一致。
- K/V bit 参数：原 runner 使用 `--k-bits` 和 `--v-bits`；Block-GTQ K 为平均 bit budget，V 为 TurboQuantMSE 均匀 bit。
- Qwen 硬编码：runner 本身不是 Qwen-only，但多个 examples 默认 Qwen；校准脚本中存在架构分支。
- 模型权重：原 runner 替换 `k_proj/v_proj` 模块做量化-反量化，不改权重；新增 runner 使用 buffered cache hook，不改模型权重，也不包 projection modules。
- 32 层处理：通过 `config.num_hidden_layers` 和 `len(model.model.layers)` 检查，Llama 32 层通过。

## 新增 Block-GTQ runner

- 文件：`bench/bench_longbench_blockgtq.py`
- 目的：复用 Block-GTQ quantizer、LongBench config 和 scorer，使用与 AQUA-KV 一致的数据、prompt、chat template、middle truncation、generation 参数和 avg_normalized。
- cache 策略：`patch_model_kv_buffered`；`model.generate` 每条样本创建 fresh DynamicCache；每条样本前调用 `cache_patch.reset()`；不跨样本复用 `past_key_values`。
- K2V2 实际配置：K 使用 `BlockGTQPipeline`，`k_avg_bits=2.0`，按 RoPE 2D block 贪心分配，实际 histogram 为 `{1: 3431, 2: 10187, 3: 2171, 4: 525, 5: 70}`；V 使用 `TurboQuantMSE bit_width=2`。
- block/group 参数：`key_rope_block_dim=2`，`rotation_threshold=1`，`min_bits=1`，`max_bits=8`，`cache_block_size=128`，`recent_window=128`，`n_sink_token=4`。
- RoPE：校准 cache 为 pre-RoPE；cache hook 作用于 post-RoPE cache，Block-GTQ 注释说明其 per-RoPE-block allocation 对旋转不变。

## 验证结果

- `py_compile`：通过 `bench/bench_longbench_aquakv.py`、四个 AQUA-KV 修改文件、`bench/bench_longbench_blockgtq.py`。
- `--help`：`bench/bench_longbench_blockgtq.py --help` 正常输出参数。
- validate-only：通过模型配置、32 层、GQA、dtype、校准 cache 形状和每样本 reset contract 检查。
- 单样本 smoke：`qasper` 1 条，score 29.41，JSON：`results/longbench/blockgtq/longbench_blockgtq_k2v2_qasper_1_smoke.json`，log：`logs/longbench/blockgtq_k2v2_qasper_1_smoke.log`。
- 4 任务 × 5 smoke：`qasper=46.02`，`hotpotqa=34.67`，`multifieldqa_en=41.78`，`passage_retrieval_en=20.00`，`avg_normalized=35.62`。
- 4 任务 × 5 JSON：`results/longbench/blockgtq/longbench_blockgtq_k2v2_4tasks_5_smoke.json`
- 4 任务 × 5 log：`logs/longbench/blockgtq_k2v2_4tasks_5_smoke.log`
- 未出现 NaN、Inf、CUDA OOM、dtype mismatch、shape mismatch、RoPE/cache_position 错误。stdout 中只有 transformers 对 `do_sample=False` 时 temperature/top_p 不生效的警告。

## 复现命令

4 任务 × 5 smoke：

```bash
/root/autodl-tmp/envs/aquakv/bin/python bench/bench_longbench_blockgtq.py \
  --method block_gtq \
  --model /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct \
  --calib-cache /root/autodl-tmp/hierarchical-gtq/calib_caches/llama31_8b_instruct_wt2_test_2k.pt \
  --k-bits 2 \
  --v-bits 2 \
  --cache-block-size 128 \
  --subtasks qasper hotpotqa multifieldqa_en passage_retrieval_en \
  --max-samples 5 \
  --max-input 8192 \
  --out-tag blockgtq_k2v2_4tasks_5_smoke \
  --log-file logs/longbench/blockgtq_k2v2_4tasks_5_smoke.log
```

建议的 4 任务 × 50 正式实验命令，尚未执行：

```bash
/root/autodl-tmp/envs/aquakv/bin/python bench/bench_longbench_blockgtq.py \
  --method block_gtq \
  --model /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct \
  --calib-cache /root/autodl-tmp/hierarchical-gtq/calib_caches/llama31_8b_instruct_wt2_test_2k.pt \
  --k-bits 2 \
  --v-bits 2 \
  --cache-block-size 128 \
  --subtasks qasper hotpotqa multifieldqa_en passage_retrieval_en \
  --max-samples 50 \
  --max-input 8192 \
  --out-tag blockgtq_k2v2_4tasks_50 \
  --log-file logs/longbench/blockgtq_k2v2_4tasks_50.log
```

## 剩余风险

- 新 runner 采用 buffered KV cache hook；这比 Block-GTQ 原 LongBench runner 的 projection wrapper 更贴近 KV cache，但与 Block-GTQ 官方 LongBench 口径不是同一个执行路径。
- `cache_block_size=128` 是性能批处理参数，量化器逐行处理，理论上不改变 K/V round-trip 定义；正式 50 条前建议保留该参数并在结果表中标注。
- cache hook 保留 `n_sink_token=4` 和 `recent_window=128` 为 FP16，这一点与 AQUA-KV 的 prefix/recent 未量化思路接近，但两者精确缓存策略不同，公平比较时需要说明。
- Block-GTQ 仓库已有若干本地改动和未跟踪文件，本任务未修改 third_party/blockgtq，但结果元数据记录了其 dirty status。

# Evidence Index

## FP16, Block-GTQ Runner

- Result evidence: `results/longbench/blockgtq/longbench_llama31_8b_fp16_n50.json`
- Log evidence: `logs/longbench/llama31_8b_fp16_n50.log`
- Runtime evidence: per-task `wall_time_s` in result JSON and log
- Config evidence: `scripts/run_llama31_longbench_50.sh`, `results/reproduction/blockgtq_llama31_8b/run_llama31_longbench_50.sh`
- Environment evidence: `results/reproduction/blockgtq_llama31_8b/meta/kvquant_environment.txt`
- Code evidence: `third_party/blockgtq/bench/bench_longbench.py`, `third_party/blockgtq/bench/longbench_config/`, `third_party/blockgtq/bench/_longbench_scorer.py`
- Known gaps: result JSON lacks Transformers/Torch/Datasets fields and tokenizer metadata; no per-sample outputs.

## TQ-MSE K3V3, Block-GTQ Runner

- Result evidence: `results/longbench/blockgtq/longbench_llama31_8b_tqmse_k3v3_n50.json`
- Log evidence: `logs/longbench/llama31_8b_tqmse_k3v3_n50.log`
- Runtime evidence: per-task `wall_time_s` in result JSON
- Config evidence: K/V bits from JSON and run script `results/reproduction/blockgtq_llama31_8b/run_llama31_longbench_50.sh`
- Environment evidence: `results/reproduction/blockgtq_llama31_8b/meta/kvquant_environment.txt`
- Code evidence: `third_party/blockgtq/bench/bench_longbench.py`
- Known gaps: no real KV bytes/token; no per-sample outputs; result JSON lacks environment version fields.

## TQ-MSE K2V2, Block-GTQ Runner

- Result evidence: `results/longbench/blockgtq/longbench_llama31_8b_tqmse_k2v2_n50.json`
- Log evidence: `logs/longbench/llama31_8b_tqmse_k2v2_n50.log`
- Runtime evidence: per-task `wall_time_s` in result JSON
- Config evidence: K/V bits from JSON and run script `results/reproduction/blockgtq_llama31_8b/run_llama31_longbench_50.sh`
- Environment evidence: `results/reproduction/blockgtq_llama31_8b/meta/kvquant_environment.txt`
- Code evidence: `third_party/blockgtq/bench/bench_longbench.py`
- Known gaps: no real KV bytes/token; no per-sample outputs; result JSON lacks environment version fields.

## Block-GTQ K3V3, Original Projection Wrapper

- Result evidence: `results/longbench/blockgtq/longbench_llama31_8b_blockgtq_k3v3_n50.json`
- Log evidence: `logs/longbench/llama31_8b_blockgtq_k3v3_n50.log`
- Runtime evidence: per-task `wall_time_s` in result JSON
- Config evidence: K/V bits and calibration cache from run script `results/reproduction/blockgtq_llama31_8b/run_llama31_longbench_50.sh`
- Environment evidence: `results/reproduction/blockgtq_llama31_8b/meta/kvquant_environment.txt`
- Code evidence: `third_party/blockgtq/bench/bench_longbench.py`, `third_party/blockgtq`
- Known gaps: no real KV bytes/token; K bit allocation printed in log but not summarized in JSON; no per-sample outputs.

## Block-GTQ K2V2, Original Projection Wrapper

- Result evidence: `results/longbench/blockgtq/longbench_llama31_8b_blockgtq_k2v2_n50.json`
- Log evidence: `logs/longbench/llama31_8b_blockgtq_k2v2_n50.log`
- Runtime evidence: per-task `wall_time_s` in result JSON
- Config evidence: K/V bits and calibration cache from run script `results/reproduction/blockgtq_llama31_8b/run_llama31_longbench_50.sh`
- Environment evidence: `results/reproduction/blockgtq_llama31_8b/meta/kvquant_environment.txt`
- Code evidence: `third_party/blockgtq/bench/bench_longbench.py`, `third_party/blockgtq`
- Known gaps: no real KV bytes/token; K bit allocation printed in log but not summarized in JSON; no per-sample outputs.

## FP16, KVTuner Runner

- Result evidence: `results/longbench/kvtuner/longbench_llama31_8b_kvtuner_env_fp16_n50.json`
- Log evidence: `logs/longbench/kvtuner/llama31_8b_kvtuner_env_fp16_n50.log`
- Runtime evidence: per-task `wall_time_s` in result JSON
- Config evidence: `results/reproduction/kvtuner_llama31_8b/run_kvtuner_llama31_longbench_50.sh`
- Environment evidence: `results/reproduction/kvtuner_llama31_8b/meta/kvtuner_environment.txt`
- Code evidence: `bench/bench_longbench_kvtuner.py`
- Known gaps: no per-sample outputs; Transformers version differs from AQUA-KV; runner-local FP16 differs slightly from original Block-GTQ runner FP16.

## KIVI K2V2

- Result evidence: `results/longbench/kvtuner/longbench_llama31_8b_kivi_k2v2_n50.json`
- Log evidence: `logs/longbench/kivi/llama31_8b_kivi_k2v2_n50.log`
- Runtime evidence: per-task `wall_time_s` in result JSON
- Config evidence: result JSON fields `k_bits=2`, `v_bits=2`, `residual_length=128`, `q_group_size=64`, `axis_key=0`, `axis_value=1`
- Environment evidence: `results/reproduction/kvtuner_llama31_8b/meta/kvtuner_environment.txt` is relevant to the KVTuner environment, but exact KIVI run command archive is incomplete
- Code evidence: `bench/bench_longbench_kvtuner.py`, `third_party/kvtuner`
- Known gaps: `logs/longbench/kivi/run_kivi_llama31_k2v2_longbench_50.out` reports a missing wrapper script; exact launch command evidence is incomplete; no real KV bytes/token; no per-sample outputs.

## KVTuner KIVI4-0 Mixed

- Result evidence: `results/longbench/kvtuner/longbench_llama31_8b_kvtuner_kivi4_0_n50.json`
- Log evidence: `logs/longbench/kvtuner/llama31_8b_kvtuner_kivi4_0_n50.log`
- Runtime evidence: per-task `wall_time_s` in result JSON
- Config evidence: `third_party/kvtuner/calibration_presets/Meta-Llama-3.1-8B-Instruct_kivi_KVTuner4_0.yaml`, result JSON averages and distribution
- Environment evidence: `results/reproduction/kvtuner_llama31_8b/meta/kvtuner_environment.txt`
- Code evidence: `bench/bench_longbench_kvtuner.py`, `third_party/kvtuner`
- Known gaps: no real KV bytes/token; no per-sample outputs; Transformers version differs from AQUA-KV.

## AQUA-KV

- Result evidence: `results/longbench/aquakv/longbench_aquakv_8tasks_50.json`
- Log evidence: `logs/longbench/aquakv_8tasks_50.log`
- Runtime evidence: per-task `wall_time_s` in result JSON
- Config evidence: `results/experiment_records/aquakv_8tasks_20260721/README.md`, `results/experiment_records/aquakv_8tasks_20260721/command.sh`, result JSON metadata
- Environment evidence: `results/experiment_records/aquakv_8tasks_20260721/environment.txt`
- Code evidence: `bench/bench_longbench_aquakv.py`, `third_party/aquakv/LongBench/custom_cache.py`, `third_party/aquakv/aquakv/cache_utils.py`
- Predictor evidence: `results/experiment_records/aquakv_8tasks_20260721/predictor_sha256.txt`, `results/aquakv/predictors/llama31_8b_wikitext2_n8_s2048_higgs2bit_smoke_fixed.pt`
- Known gaps: no per-sample outputs; no real KV bytes/token; FP16 prefix/recent and layer0 special config prevent describing this as strict all-layer/all-token uniform 2-bit.

## Buffered Block-GTQ K2V2

- Result evidence: `results/longbench/blockgtq/longbench_blockgtq_k2v2_4tasks_50.json`
- Log evidence: `logs/longbench/blockgtq_k2v2_4tasks_50.log`
- Config evidence: result JSON metadata records `cache_patch=patch_model_kv_buffered`, `cache_block_size=128`, `recent_window=128`, `n_sink_token=4`
- Runtime evidence: per-task `wall_time_s` in result JSON
- Code evidence: `bench/bench_longbench_blockgtq.py`
- Known gaps: only four tasks x 50; not a complete 8x50 baseline; not equivalent to original Block-GTQ projection-wrapper path; no sink/recent ablation; no real KV bytes/token.

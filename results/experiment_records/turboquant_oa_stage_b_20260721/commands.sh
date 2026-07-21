#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp/hierarchical-gtq
PY=/root/autodl-tmp/envs/kvquant/bin/python
MODEL=/root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct
OUT=$ROOT/results/experiment_records/turboquant_oa_stage_b_20260721
IDX=$ROOT/results/experiment_records/turboquant_oa_stage_a_20260721/outlier_indices.json
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_CACHE=/root/autodl-tmp/hf_cache/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LONGBENCH_DATA_DIR=$ROOT/data/LongBench/data
export BLOCKGTQ_RESULTS_DIR=$OUT/longbench_results
cd $ROOT
$PY -m unittest tests.test_turboquant_outlier_aware tests.test_turboquant_prod
$PY scripts/evaluate_turboquant_oa_reconstruction.py --device cuda:0
$PY scripts/evaluate_turboquant_oa_ppl_smoke.py --model $MODEL --device cuda:0 --max-tokens 64
CUDA_VISIBLE_DEVICES=0 $PY third_party/blockgtq/bench/bench_longbench.py --model $MODEL --device cuda:0 --method tq_oa_mse --outlier-indices-path $IDX --outlier-bits 4 --normal-bits 3 --v-bits 2 --subtasks qasper --max-samples 1 --max-input 8192 --out-tag oa_qasper_n1
CUDA_VISIBLE_DEVICES=0 $PY third_party/blockgtq/bench/bench_longbench.py --model $MODEL --device cuda:0 --method tq_oa_mse --outlier-indices-path $IDX --outlier-bits 4 --normal-bits 3 --v-bits 2 --subtasks qasper --max-samples 5 --max-input 8192 --out-tag oa_qasper_n5
CUDA_VISIBLE_DEVICES=0 $PY third_party/blockgtq/bench/bench_longbench.py --model $MODEL --device cuda:0 --method tq_oa_mse --outlier-indices-path $IDX --outlier-bits 4 --normal-bits 3 --v-bits 2 --subtasks qasper hotpotqa multifieldqa_en passage_retrieval_en --max-samples 1 --max-input 8192 --out-tag oa_4tasks_n1
# LongBench 8x50 intentionally not run.

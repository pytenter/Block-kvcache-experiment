#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp/hierarchical-gtq
PY=/root/autodl-tmp/envs/kvquant/bin/python
MODEL=/root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct
IDX=/results/experiment_records/turboquant_oa_stage_a_20260721/outlier_indices.json
OUT=/results/experiment_records/turboquant_oa_longbench_8x50_20260721
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_CACHE=/root/autodl-tmp/hf_cache/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LONGBENCH_DATA_DIR=/data/LongBench/data
export BLOCKGTQ_RESULTS_DIR=/longbench_results
cd 
CUDA_VISIBLE_DEVICES=0  third_party/blockgtq/bench/bench_longbench.py --model  --device cuda:0 --method tq_oa_mse --outlier-indices-path  --outlier-bits 4 --normal-bits 3 --v-bits 2 --subtasks qasper hotpotqa multifieldqa_en 2wikimqa gov_report trec passage_retrieval_en lcc --max-samples 50 --max-input 8192 --out-tag tq_oa_mse_k35_v2_longbench_8tasks_50

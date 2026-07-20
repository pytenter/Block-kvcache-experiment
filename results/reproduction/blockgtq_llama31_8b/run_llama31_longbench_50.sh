#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/hierarchical-gtq
REPO=$ROOT/third_party/blockgtq

MODEL=/root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct
CALIB=$ROOT/calib_caches/llama31_8b_instruct_wt2_test_2k.pt

RESULTS=$ROOT/results/longbench/blockgtq
LOGS=$ROOT/logs/longbench

export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_CACHE=/root/autodl-tmp/hf_cache/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export LONGBENCH_DATA_DIR=$ROOT/data/LongBench/data
export BLOCKGTQ_RESULTS_DIR=$RESULTS

mkdir -p "$RESULTS" "$LOGS"

cd "$REPO"

TASKS=(
  qasper
  multifieldqa_en
  hotpotqa
  2wikimqa
  gov_report
  trec
  passage_retrieval_en
  lcc
)

COMMON=(
  --model "$MODEL"
  --subtasks "${TASKS[@]}"
  --max-samples 50
  --max-input 8192
)

echo "===== Llama-3.1-8B FP16 ====="

CUDA_VISIBLE_DEVICES=0 \
python bench/bench_longbench.py \
  "${COMMON[@]}" \
  --method fp16 \
  --out-tag llama31_8b_fp16_n50 \
  2>&1 | tee "$LOGS/llama31_8b_fp16_n50.log"

echo "===== Llama-3.1-8B Uniform TQ-MSE K3V3 ====="

CUDA_VISIBLE_DEVICES=0 \
python bench/bench_longbench.py \
  "${COMMON[@]}" \
  --method tq_mse \
  --tq-target kv \
  --k-bits 3 \
  --v-bits 3 \
  --out-tag llama31_8b_tqmse_k3v3_n50 \
  2>&1 | tee "$LOGS/llama31_8b_tqmse_k3v3_n50.log"

echo "===== Llama-3.1-8B Block-GTQ K3V3 ====="

CUDA_VISIBLE_DEVICES=0 \
python bench/bench_longbench.py \
  "${COMMON[@]}" \
  --method block_gtq \
  --calib-cache "$CALIB" \
  --k-bits 3 \
  --v-bits 3 \
  --out-tag llama31_8b_blockgtq_k3v3_n50 \
  2>&1 | tee "$LOGS/llama31_8b_blockgtq_k3v3_n50.log"

echo "===== Llama-3.1-8B Uniform TQ-MSE K2V2 ====="

CUDA_VISIBLE_DEVICES=0 \
python bench/bench_longbench.py \
  "${COMMON[@]}" \
  --method tq_mse \
  --tq-target kv \
  --k-bits 2 \
  --v-bits 2 \
  --out-tag llama31_8b_tqmse_k2v2_n50 \
  2>&1 | tee "$LOGS/llama31_8b_tqmse_k2v2_n50.log"

echo "===== Llama-3.1-8B Block-GTQ K2V2 ====="

CUDA_VISIBLE_DEVICES=0 \
python bench/bench_longbench.py \
  "${COMMON[@]}" \
  --method block_gtq \
  --calib-cache "$CALIB" \
  --k-bits 2 \
  --v-bits 2 \
  --out-tag llama31_8b_blockgtq_k2v2_n50 \
  2>&1 | tee "$LOGS/llama31_8b_blockgtq_k2v2_n50.log"

echo "===== All Llama experiments completed ====="

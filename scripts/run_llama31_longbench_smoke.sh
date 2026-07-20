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
  hotpotqa
  multifieldqa_en
  passage_retrieval_en
)

COMMON=(
  --model "$MODEL"
  --subtasks "${TASKS[@]}"
  --max-samples 5
  --max-input 8192
)

echo "===== Llama FP16 smoke ====="
CUDA_VISIBLE_DEVICES=0 python bench/bench_longbench.py \
  "${COMMON[@]}" \
  --method fp16 \
  --out-tag llama31_8b_fp16_smoke \
  2>&1 | tee "$LOGS/llama31_8b_fp16_smoke.log"

echo "===== Llama Uniform TQ-MSE K3V3 smoke ====="
CUDA_VISIBLE_DEVICES=0 python bench/bench_longbench.py \
  "${COMMON[@]}" \
  --method tq_mse \
  --tq-target kv \
  --k-bits 3 \
  --v-bits 3 \
  --out-tag llama31_8b_tqmse_k3v3_smoke \
  2>&1 | tee "$LOGS/llama31_8b_tqmse_k3v3_smoke.log"

echo "===== Llama Block-GTQ K3V3 smoke ====="
CUDA_VISIBLE_DEVICES=0 python bench/bench_longbench.py \
  "${COMMON[@]}" \
  --method block_gtq \
  --calib-cache "$CALIB" \
  --k-bits 3 \
  --v-bits 3 \
  --out-tag llama31_8b_blockgtq_k3v3_smoke \
  2>&1 | tee "$LOGS/llama31_8b_blockgtq_k3v3_smoke.log"

echo "===== Smoke test completed ====="

#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/hierarchical-gtq
AQUAKV_REPO=/root/autodl-tmp/hierarchical-gtq/third_party/aquakv
PYTHON=/root/autodl-tmp/envs/aquakv/bin/python
MODEL=/root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct
LOG_DIR=/root/autodl-tmp/hierarchical-gtq/logs/aquakv
PREDICTOR_DIR=/root/autodl-tmp/hierarchical-gtq/results/aquakv/predictors

export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_CACHE=/root/autodl-tmp/hf_cache/hub
export HF_DATASETS_CACHE=/root/autodl-tmp/hf_cache/datasets
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$LOG_DIR" "$PREDICTOR_DIR"

LOG=/root/autodl-tmp/hierarchical-gtq/logs/aquakv/llama31_8b_wikitext2_n8_s2048_higgs2bit_smoke_fixed.log
PID_FILE=/root/autodl-tmp/hierarchical-gtq/logs/aquakv/llama31_8b_wikitext2_n8_s2048_higgs2bit_smoke_fixed.pid
PREDICTOR=/root/autodl-tmp/hierarchical-gtq/results/aquakv/predictors/llama31_8b_wikitext2_n8_s2048_higgs2bit_smoke_fixed.pt

(
  cd "$AQUAKV_REPO"
  exec "$PYTHON" -u train_predictors.py \
    --model_name "$MODEL" \
    --dataset wikitext2 \
    --torch_dtype float16 \
    --compute_dtype float32 \
    --model_seqlen 2048 \
    --devices cuda:0 \
    --seed 42 \
    --offload_activations \
    --total_nsamples 8 \
    --valid_nsamples 2 \
    --edenn_d 2 \
    --edenn_n 16 \
    --hadamard_groupsize 1024 \
    --predictors_output_path "$PREDICTOR"
) > "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"
wait "$PID"

#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/hierarchical-gtq
PY=/root/autodl-tmp/envs/kvquant/bin/python
MODEL=/root/autodl-tmp/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
MANIFEST="$ROOT/results/aime/manifests/aime24_validation_5_seed20260728.json"

mkdir -p "$ROOT/results/aime/manifests" "$ROOT/logs/aime"
cd "$ROOT"

CUDA_VISIBLE_DEVICES=0 "$PY" bench/bench_aime_blockgtq.py \
  --model "$MODEL" --dataset aime24 --method fp16 --manifest "$MANIFEST" \
  --subset-seed 20260728 --subset-count 5 --max-new-tokens 32768 \
  --temperature 0.6 --top-p 0.95 --output /tmp/aime_manifest_unused.jsonl \
  --make-manifest-only

bash scripts/run_aime_method.sh fp16 "$MANIFEST" results/aime/aime24_fp16_validation5.jsonl logs/aime/aime24_fp16_validation5.log
bash scripts/run_aime_method.sh channel_gtq "$MANIFEST" results/aime/aime24_channel_validation5.jsonl logs/aime/aime24_channel_validation5.log
bash scripts/run_aime_method.sh blockgtq "$MANIFEST" results/aime/aime24_block_validation5.jsonl logs/aime/aime24_block_validation5.log

"$PY" scripts/check_aime_fairness.py \
  --fp16 results/aime/aime24_fp16_validation5.jsonl \
  --channel results/aime/aime24_channel_validation5.jsonl \
  --block results/aime/aime24_block_validation5.jsonl \
  --out results/aime/aime24_validation5_fairness.json
"$PY" scripts/summarize_aime_validation.py \
  --fp16 results/aime/aime24_fp16_validation5.jsonl \
  --channel results/aime/aime24_channel_validation5.jsonl \
  --block results/aime/aime24_block_validation5.jsonl \
  --out-prefix results/aime/aime24_validation5_summary

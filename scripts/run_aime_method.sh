#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "usage: $0 <fp16|channel_gtq|blockgtq> <manifest> <output-jsonl> <log>" >&2
  exit 2
fi

ROOT=/root/autodl-tmp/hierarchical-gtq
PY=/root/autodl-tmp/envs/kvquant/bin/python
MODEL=/root/autodl-tmp/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
CALIB="$ROOT/calib_caches/deepseek_r1_distill_qwen7b_wt2_2k.pt"
METHOD=$1
MANIFEST=$2
OUTPUT=$3
LOG=$4

mkdir -p "$(dirname "$OUTPUT")" "$(dirname "$LOG")"
cd "$ROOT"
CUDA_VISIBLE_DEVICES=0 "$PY" -u bench/bench_aime_blockgtq.py \
  --model "$MODEL" --dataset aime24 --method "$METHOD" \
  --manifest "$MANIFEST" --subset-count 5 --seed 0 \
  --k-bits-budget 3.0 --v-bits 2 --setting nobuffer \
  --cache-block-size 128 --recent-window 0 --n-sink-token 0 \
  --max-new-tokens 32768 --temperature 0.6 --top-p 0.95 \
  --calib-cache "$CALIB" --allocation-seed 42 --calib-seed 42 \
  --resume --output "$OUTPUT" >"$LOG" 2>&1

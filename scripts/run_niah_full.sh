#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/hierarchical-gtq
PY=/root/autodl-tmp/envs/kvquant/bin/python
MODEL=/root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct
MANIFEST="$ROOT/results/niah/manifests/niah_4k_8k_16k_seed012.jsonl"
COMMON=(--model "$MODEL" --context-lengths 4096 8192 16384 --depths 0.1 0.3 0.5 0.7 0.9 --tasks single distractor multi multikey multivalue multiquery --trial-seeds 0 1 2 --manifest "$MANIFEST" --k-bits 2.0 --v-bits 2 --cache-block-size 128 --recent-window 0 --n-sink-token 0)

cd "$ROOT"
mkdir -p results/niah/manifests logs/niah
"$PY" bench/bench_niah_blockgtq.py "${COMMON[@]}" --method fp16 --out-tag niah_full_fp16 --make-manifest-only
for method in fp16 uniform_tqmse channel_gtq blockgtq; do
  "$PY" bench/bench_niah_blockgtq.py "${COMMON[@]}" --method "$method" --out-tag "niah_full_${method}" --log-file "logs/niah/${method}_niah_full.log"
done
"$PY" scripts/check_niah_fairness.py --fp16 results/niah/niah_full_fp16.json --uniform results/niah/niah_full_uniform_tqmse.json --channel results/niah/niah_full_channel_gtq.json --block results/niah/niah_full_blockgtq.json --out results/niah/niah_full_fairness.json
"$PY" scripts/summarize_niah.py --fp16 results/niah/niah_full_fp16.json --uniform results/niah/niah_full_uniform_tqmse.json --channel results/niah/niah_full_channel_gtq.json --block results/niah/niah_full_blockgtq.json --out-prefix results/niah/niah_full_summary

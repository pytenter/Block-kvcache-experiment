#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp/hierarchical-gtq; PY=/root/autodl-tmp/envs/kvquant/bin/python; MODEL=/root/autodl-tmp/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B; CALIB="$ROOT/calib_caches/deepseek_r1_distill_qwen7b_wt2_2k.pt"; MAN="$ROOT/results/aime/manifests/aime24_smoke_1_seed20260728.json"
mkdir -p "$ROOT/results/aime/manifests" "$ROOT/logs/aime"; cd "$ROOT"
for m in fp16 channel_gtq blockgtq; do "$PY" bench/bench_aime_blockgtq.py --model "$MODEL" --method "$m" --manifest "$MAN" --subset-count 1 --calib-cache "$CALIB" --output "results/aime/aime24_smoke_${m}.jsonl" --resume >"logs/aime/aime24_${m}_smoke.log" 2>&1; done
"$PY" scripts/check_aime_fairness.py --fp16 results/aime/aime24_smoke_fp16.jsonl --channel results/aime/aime24_smoke_channel_gtq.jsonl --block results/aime/aime24_smoke_blockgtq.jsonl --out results/aime/aime24_smoke_fairness.json
"$PY" scripts/estimate_aime_runtime.py results/aime/aime24_smoke_fp16.jsonl results/aime/aime24_smoke_channel_gtq.jsonl results/aime/aime24_smoke_blockgtq.jsonl --out results/aime/aime24_runtime_estimate.md

#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/hierarchical-gtq
PY=/root/autodl-tmp/envs/kvquant/bin/python
MODEL=/root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct
MANIFEST="$ROOT/results/niah/manifests/niah_smoke_4k_depth50_seed0.jsonl"
COMMON=(--model "$MODEL" --context-lengths 4096 --depths 0.5 --tasks single multikey --trial-seeds 0 --manifest "$MANIFEST" --k-bits 2.0 --v-bits 2 --cache-block-size 128 --recent-window 0 --n-sink-token 0)

cd "$ROOT"
mkdir -p results/niah/manifests logs/niah
"$PY" bench/bench_niah_blockgtq.py "${COMMON[@]}" --method fp16 --out-tag niah_smoke_fp16 --make-manifest-only
for method in fp16 uniform_tqmse channel_gtq blockgtq; do
  "$PY" bench/bench_niah_blockgtq.py "${COMMON[@]}" --method "$method" --out-tag "niah_smoke_${method}" --log-file "logs/niah/${method}_niah_smoke.log"
done
"$PY" scripts/check_niah_fairness.py --fp16 results/niah/niah_smoke_fp16.json --uniform results/niah/niah_smoke_uniform_tqmse.json --channel results/niah/niah_smoke_channel_gtq.json --block results/niah/niah_smoke_blockgtq.json --out results/niah/niah_smoke_fairness.json
"$PY" scripts/summarize_niah.py --fp16 results/niah/niah_smoke_fp16.json --uniform results/niah/niah_smoke_uniform_tqmse.json --channel results/niah/niah_smoke_channel_gtq.json --block results/niah/niah_smoke_blockgtq.json --out-prefix results/niah/niah_smoke_summary

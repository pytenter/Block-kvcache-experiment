#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/hierarchical-gtq
PYTHON=/root/autodl-tmp/envs/kvtuner/bin/python
MODEL=/root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct
CONFIG=$ROOT/third_party/kvtuner/calibration_presets/Meta-Llama-3.1-8B-Instruct_kivi_KVTuner4_0.yaml
LOGDIR=$ROOT/logs/longbench/kvtuner
RESULTDIR=$ROOT/results/longbench/kvtuner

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

mkdir -p "$LOGDIR" "$RESULTDIR"

export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_CACHE=/root/autodl-tmp/hf_cache/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LONGBENCH_DATA_DIR=$ROOT/data/LongBench/data

cd "$ROOT"

echo "===== KVTuner environment FP16 ====="

"$PYTHON" bench/bench_longbench_kvtuner.py \
  --model "$MODEL" \
  --subtasks "${TASKS[@]}" \
  --max-samples 50 \
  --max-input 8192 \
  --method fp16 \
  --results-dir "$RESULTDIR" \
  --out-tag llama31_8b_kvtuner_env_fp16_n50 \
  2>&1 | tee "$LOGDIR/llama31_8b_kvtuner_env_fp16_n50.log"

echo "===== KVTuner KIVI4-0 average 3.0625-bit ====="

"$PYTHON" bench/bench_longbench_kvtuner.py \
  --model "$MODEL" \
  --subtasks "${TASKS[@]}" \
  --max-samples 50 \
  --max-input 8192 \
  --method kvtuner \
  --kvtuner-config "$CONFIG" \
  --results-dir "$RESULTDIR" \
  --out-tag llama31_8b_kvtuner_kivi4_0_n50 \
  2>&1 | tee "$LOGDIR/llama31_8b_kvtuner_kivi4_0_n50.log"

echo "===== All KVTuner LongBench experiments completed ====="

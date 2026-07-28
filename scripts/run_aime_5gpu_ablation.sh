#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/data/zypan/kvarn-repro
cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/scripts/activate_kvarn_fixed.sh"

RESULTS="$PROJECT_ROOT/results/aime_kvarn_ablation"
LOGS="$PROJECT_ROOT/logs/aime_kvarn_ablation"
MODEL="$PROJECT_ROOT/models/Qwen3-4B"
DATA_ROOT="$PROJECT_ROOT/datasets/aime"
AIME24_PATH="$DATA_ROOT/aime24.jsonl"
AIME25_PATH="$DATA_ROOT/aime25.jsonl"
REPORT="$PROJECT_ROOT/reports/kvarn_h_varn_ablation_aime24_aime25_32768.md"

BENCHMARK=both
SEEDS=(42 43 44)
MAX_NEW_TOKENS=32768
MAX_MODEL_LEN=33792
MAX_SAMPLES=
STAGE=smoke
BATCH_SIZE=1
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.80}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --benchmark) BENCHMARK="$2"; shift 2 ;;
    --seeds)
      shift
      SEEDS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do SEEDS+=("$1"); shift; done
      ;;
    --max-new-tokens|--max-tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --max-samples) MAX_SAMPLES="$2"; shift 2 ;;
    --aime24-path) AIME24_PATH="$2"; shift 2 ;;
    --aime25-path) AIME25_PATH="$2"; shift 2 ;;
    --output-dir) RESULTS="$PROJECT_ROOT/$2"; LOGS="$PROJECT_ROOT/logs/$(basename "$2")"; shift 2 ;;
    --report-path) REPORT="$PROJECT_ROOT/$2"; shift 2 ;;
    --resume) shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$RESULTS" "$LOGS"

if [[ "$BENCHMARK" == "both" ]]; then
  BENCHMARKS=(aime24 aime25)
else
  BENCHMARKS=("$BENCHMARK")
fi

METHODS=(fp16 k2v2_plain k2v2_hadamard_only k2v2_varn_only k2v2_kvarn)
if [[ -n "${AIME_GPUS:-}" ]]; then
  read -r -a GPUS <<< "$AIME_GPUS"
else
  GPUS=(0 1 2 3 4)
fi
if [[ "${#GPUS[@]}" -lt 1 ]]; then echo "AIME_GPUS must contain at least one GPU id" >&2; exit 2; fi

run_one() {
  local benchmark=$1
  local method=$2
  local gpu=$3
  local seed=$4
  local max_samples_arg=()
  if [[ -n "${MAX_SAMPLES}" ]]; then
    max_samples_arg=(--max-samples "$MAX_SAMPLES")
  fi
  local stem="${benchmark}_${method}_seed${seed}"
  local dataset
  if [[ "$benchmark" == "aime24" ]]; then
    dataset="$AIME24_PATH"
  else
    dataset="$AIME25_PATH"
  fi
  if [[ -f "$RESULTS/${stem}.json" ]]; then
    if python3 - "$RESULTS/${stem}.json" "$dataset" "${MAX_SAMPLES:-}" <<'PYCHK'
import json, sys
summary=json.load(open(sys.argv[1]))
max_samples=sys.argv[3]
dataset_count=sum(1 for line in open(sys.argv[2], encoding="utf-8") if line.strip())
expected=int(max_samples) if max_samples else dataset_count
ok=int(summary.get("success_count") or 0)==expected and int(summary.get("failure_count") or 0)==0
raise SystemExit(0 if ok else 1)
PYCHK
    then
      echo "[skip] ${stem} already complete"
      return 0
    fi
  fi
  echo "[run] benchmark=$benchmark method=$method seed=$seed gpu=$gpu max_new_tokens=$MAX_NEW_TOKENS max_model_len=$MAX_MODEL_LEN"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" \
    python3 bench/bench_aime_kvarn.py \
      --benchmark "$benchmark" --method "$method" --seed "$seed" \
      --model "$MODEL" --dataset "$dataset" \
      --max-new-tokens "$MAX_NEW_TOKENS" --max-model-len "$MAX_MODEL_LEN" \
      --temperature 0.6 --top-p 0.95 --top-k 20 \
      --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --batch-size "$BATCH_SIZE" \
      "${max_samples_arg[@]}" \
      --output "$RESULTS/${stem}.json" \
      --samples-output "$RESULTS/${stem}.jsonl" \
      > "$LOGS/${stem}.log" 2>&1
}

case "$STAGE" in
  smoke)
    python3 scripts/download_aime.py --benchmark both --out-dir "$DATA_ROOT"
    python3 scripts/test_aime_answer_parser.py
    BENCHMARKS=(aime24)
    SEEDS=(42)
    MAX_SAMPLES=${MAX_SAMPLES:-3}
    nvidia-smi > "$LOGS/nvidia_smi_smoke_start.log"
    for ((base=0; base<${#METHODS[@]}; base+=${#GPUS[@]})); do
      for ((j=0; j<${#GPUS[@]} && base+j<${#METHODS[@]}; j++)); do
        i=$((base+j))
        run_one aime24 "${METHODS[$i]}" "${GPUS[$j]}" 42 &
      done
      wait
    done
    python3 scripts/summarize_aime_ablation.py --results-dir "$RESULTS" --report "$REPORT"
    nvidia-smi > "$LOGS/nvidia_smi_smoke_end.log"
    ;;
  full)
    python3 scripts/download_aime.py --benchmark both --out-dir "$DATA_ROOT"
    nvidia-smi > "$LOGS/nvidia_smi_full_start.log"
    for benchmark in "${BENCHMARKS[@]}"; do
      for ((base=0; base<${#METHODS[@]}; base+=${#GPUS[@]})); do
        for ((j=0; j<${#GPUS[@]} && base+j<${#METHODS[@]}; j++)); do
          i=$((base+j))
          (
            method="${METHODS[$i]}"
            gpu="${GPUS[$j]}"
            for seed in "${SEEDS[@]}"; do
              run_one "$benchmark" "$method" "$gpu" "$seed"
            done
          ) &
        done
        wait
      done
    done
    python3 scripts/summarize_aime_ablation.py --results-dir "$RESULTS" --report "$REPORT"
    nvidia-smi > "$LOGS/nvidia_smi_full_end.log"
    ;;
  halfday)
    mkdir -p "$RESULTS" "$LOGS"
    nvidia-smi > "$LOGS/nvidia_smi_halfday_start.log"
    for benchmark in "${BENCHMARKS[@]}"; do
      for ((base=0; base<${#METHODS[@]}; base+=${#GPUS[@]})); do
        for ((j=0; j<${#GPUS[@]} && base+j<${#METHODS[@]}; j++)); do
          i=$((base+j))
          (
            method="${METHODS[$i]}"
            gpu="${GPUS[$j]}"
            for seed in "${SEEDS[@]}"; do
              run_one "$benchmark" "$method" "$gpu" "$seed"
            done
          ) &
        done
        wait
      done
    done
    python3 scripts/summarize_aime_ablation.py --results-dir "$RESULTS" --report "$REPORT"
    nvidia-smi > "$LOGS/nvidia_smi_halfday_end.log"
    ;;
  *) echo "usage: $0 --stage {smoke|full} [--benchmark aime24|aime25|both] [--seeds 42 43 44] [--max-new-tokens 32768] [--resume] [--max-samples N]" >&2; exit 2 ;;
esac

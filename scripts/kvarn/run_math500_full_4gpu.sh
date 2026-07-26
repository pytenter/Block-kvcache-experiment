#!/usr/bin/env bash
set -u

PROJECT_ROOT="/data/zypan/kvarn-repro"
ACTIVATE="${PROJECT_ROOT}/scripts/activate_kvarn_fixed.sh"
RUNNER="${PROJECT_ROOT}/bench/bench_math500_kvarn_50.py"
MODEL="${PROJECT_ROOT}/models/Qwen3-4B"
DATASET="${PROJECT_ROOT}/datasets/math500/test.jsonl"
RESULTS="${PROJECT_ROOT}/results/math500_full"
LOGS="${PROJECT_ROOT}/logs/math500_full"
PYTHON="${PROJECT_ROOT}/envs/kvarn/bin/python"

mkdir -p "${RESULTS}" "${LOGS}"

LAUNCHER_LOG="${LOGS}/launcher.log"
COMMANDS_FILE="${LOGS}/commands_executed.txt"
PIDS_FILE="${LOGS}/process_pids.json"
EXIT_CODES_FILE="${LOGS}/process_exit_codes.json"

: > "${COMMANDS_FILE}"
{
  echo "launcher_start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "project_root=${PROJECT_ROOT}"
  echo "runner=${RUNNER}"
  echo "dataset=${DATASET}"
  echo "model=${MODEL}"
  echo "methods=${*:-all}"
  echo "--- nvidia-smi before ---"
  nvidia-smi || true
  echo "--- free before ---"
  free -h || true
  echo "--- df before ---"
  df -h "${PROJECT_ROOT}" || true
} >> "${LAUNCHER_LOG}" 2>&1

all_methods=(baseline k4v2 k2v2_fp16meta k2v2_fp8meta)
if [ "$#" -gt 0 ]; then
  selected_methods=("$@")
else
  selected_methods=("${all_methods[@]}")
fi

declare -A gpu_map=(
  [baseline]=4
  [k4v2]=5
  [k2v2_fp16meta]=6
  [k2v2_fp8meta]=7
)
declare -A runner_method_map=(
  [baseline]=fp16
  [k4v2]=k4v2
  [k2v2_fp16meta]=k2v2_fp16meta
  [k2v2_fp8meta]=k2v2_fp8meta
)
declare -A output_map=(
  [baseline]="${RESULTS}/baseline.json"
  [k4v2]="${RESULTS}/k4v2.json"
  [k2v2_fp16meta]="${RESULTS}/k2v2_fp16meta.json"
  [k2v2_fp8meta]="${RESULTS}/k2v2_fp8meta.json"
)
declare -A samples_map=(
  [baseline]="${RESULTS}/baseline_samples.jsonl"
  [k4v2]="${RESULTS}/k4v2_samples.jsonl"
  [k2v2_fp16meta]="${RESULTS}/k2v2_fp16meta_samples.jsonl"
  [k2v2_fp8meta]="${RESULTS}/k2v2_fp8meta_samples.jsonl"
)
declare -A log_map=(
  [baseline]="${LOGS}/baseline.log"
  [k4v2]="${LOGS}/k4v2.log"
  [k2v2_fp16meta]="${LOGS}/k2v2_fp16meta.log"
  [k2v2_fp8meta]="${LOGS}/k2v2_fp8meta.log"
)

declare -A pids=()
declare -A exit_codes=()

for method in "${selected_methods[@]}"; do
  if [ -z "${gpu_map[$method]+x}" ]; then
    echo "unknown method: ${method}" | tee -a "${LAUNCHER_LOG}"
    exit 2
  fi
  runner_method="${runner_method_map[$method]}"
  gpu="${gpu_map[$method]}"
  output="${output_map[$method]}"
  samples="${samples_map[$method]}"
  method_log="${log_map[$method]}"
  cmd="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${gpu} ${PYTHON} ${RUNNER} --method ${runner_method} --model ${MODEL} --dataset ${DATASET} --output ${output} --samples-output ${samples} --max-samples 500 --seed 42 --max-tokens 512 --temperature 0.0 --top-p 1.0 --top-k -1 --gpu-memory-utilization 0.80 --batch-size 10"
  echo "[${method}] ${cmd}" >> "${COMMANDS_FILE}"
  (
    source "${ACTIVATE}"
    cd "${PROJECT_ROOT}"
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" "${RUNNER}" \
      --method "${runner_method}" \
      --model "${MODEL}" \
      --dataset "${DATASET}" \
      --output "${output}" \
      --samples-output "${samples}" \
      --max-samples 500 \
      --seed 42 \
      --max-tokens 512 \
      --temperature 0.0 \
      --top-p 1.0 \
      --top-k -1 \
      --gpu-memory-utilization 0.80 \
      --batch-size 10
  ) > "${method_log}" 2>&1 &
  pids["${method}"]=$!
  echo "launched ${method} on physical_gpu=${gpu} pid=${pids[$method]} log=${method_log}" | tee -a "${LAUNCHER_LOG}"
  sleep 7
done

{
  echo "{"
  first=1
  for method in "${selected_methods[@]}"; do
    if [ "${first}" -eq 0 ]; then echo ","; fi
    first=0
    printf '  "%s": %s' "${method}" "${pids[$method]}"
  done
  echo
  echo "}"
} > "${PIDS_FILE}"

overall=0
for method in "${selected_methods[@]}"; do
  pid="${pids[$method]}"
  if wait "${pid}"; then
    exit_codes["${method}"]=0
  else
    exit_codes["${method}"]=$?
    overall=1
  fi
  echo "completed ${method} pid=${pid} exit_code=${exit_codes[$method]}" | tee -a "${LAUNCHER_LOG}"
done

{
  echo "{"
  first=1
  for method in "${selected_methods[@]}"; do
    if [ "${first}" -eq 0 ]; then echo ","; fi
    first=0
    printf '  "%s": %s' "${method}" "${exit_codes[$method]}"
  done
  echo
  echo "}"
} > "${EXIT_CODES_FILE}"

{
  echo "launcher_end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "--- nvidia-smi after ---"
  nvidia-smi || true
} >> "${LAUNCHER_LOG}" 2>&1

exit "${overall}"

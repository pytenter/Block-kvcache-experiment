#!/usr/bin/env bash
set -u

PROJECT_ROOT="/data/zypan/kvarn-repro"
ACTIVATE="${PROJECT_ROOT}/scripts/activate_kvarn_fixed.sh"
RUNNER="${PROJECT_ROOT}/bench/bench_math500_kvarn_50.py"
MODEL="${PROJECT_ROOT}/models/Qwen3-4B"
DATASET="${PROJECT_ROOT}/datasets/math500/test.jsonl"
PYTHON="${PROJECT_ROOT}/envs/kvarn/bin/python"
MODE="${1:-full}"

if [ "${MODE}" = "smoke" ]; then
  MAX_SAMPLES=20
  RESULTS="${PROJECT_ROOT}/results/math500_full_8192/smoke"
  LOGS="${PROJECT_ROOT}/logs/math500_full_8192/smoke"
elif [ "${MODE}" = "full" ]; then
  MAX_SAMPLES=500
  RESULTS="${PROJECT_ROOT}/results/math500_full_8192"
  LOGS="${PROJECT_ROOT}/logs/math500_full_8192"
else
  echo "usage: $0 [smoke|full]" >&2
  exit 2
fi

SEED=42
MAX_TOKENS=8192
MAX_MODEL_LEN=9216
TEMPERATURE=0.6
TOP_P=0.95
TOP_K=20
GPU_MEMORY_UTILIZATION=0.82
BATCH_SIZE=4

mkdir -p "${RESULTS}" "${LOGS}"

LAUNCHER_LOG="${LOGS}/launcher.log"
COMMANDS_FILE="${LOGS}/commands_executed.txt"
PIDS_FILE="${LOGS}/process_pids.json"
EXIT_CODES_FILE="${LOGS}/process_exit_codes.json"
GPU_BEFORE="${LOGS}/nvidia_smi_before.log"
GPU_AFTER="${LOGS}/nvidia_smi_after.log"

: > "${COMMANDS_FILE}"
{
  echo "launcher_start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "mode=${MODE}"
  echo "project_root=${PROJECT_ROOT}"
  echo "runner=${RUNNER}"
  echo "dataset=${DATASET}"
  echo "model=${MODEL}"
  echo "max_samples=${MAX_SAMPLES}"
  echo "seed=${SEED}"
  echo "max_tokens=${MAX_TOKENS}"
  echo "max_model_len=${MAX_MODEL_LEN}"
  echo "temperature=${TEMPERATURE}"
  echo "top_p=${TOP_P}"
  echo "top_k=${TOP_K}"
  echo "batch_size=${BATCH_SIZE}"
  echo "gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}"
  echo "--- git outer ---"
  git -C "${PROJECT_ROOT}" status -sb --untracked-files=all || true
  git -C "${PROJECT_ROOT}" rev-parse HEAD || true
  echo "--- git inner ---"
  git -C "${PROJECT_ROOT}/repos/KVarN" status -sb --untracked-files=all || true
  git -C "${PROJECT_ROOT}/repos/KVarN" rev-parse HEAD || true
  echo "--- nvidia-smi before ---"
  nvidia-smi || true
  echo "--- free before ---"
  free -h || true
  echo "--- df before ---"
  df -h "${PROJECT_ROOT}" || true
} >> "${LAUNCHER_LOG}" 2>&1
nvidia-smi > "${GPU_BEFORE}" 2>&1 || true

all_methods=(baseline k4v2 k2v2_fp16meta k2v2_fp8meta)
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
declare -A debug_map=(
  [baseline]=""
  [k4v2]="${LOGS}/k4v2_debug_stats.jsonl"
  [k2v2_fp16meta]="${LOGS}/k2v2_fp16meta_debug_stats.jsonl"
  [k2v2_fp8meta]="${LOGS}/k2v2_fp8meta_debug_stats.jsonl"
)

declare -A pids=()
declare -A exit_codes=()

for method in "${all_methods[@]}"; do
  runner_method="${runner_method_map[$method]}"
  gpu="${gpu_map[$method]}"
  output="${output_map[$method]}"
  samples="${samples_map[$method]}"
  method_log="${log_map[$method]}"
  debug_file="${debug_map[$method]}"
  debug_args=()
  debug_env=()
  if [ -n "${debug_file}" ]; then
    rm -f "${debug_file}"
    debug_args=(--debug-stats-file "${debug_file}")
    debug_env=(KVARN_DEBUG_STATS=1 KVARN_DEBUG_STATS_FILE="${debug_file}")
  fi
  cmd="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${gpu} ${debug_env[*]} ${PYTHON} ${RUNNER} --method ${runner_method} --model ${MODEL} --dataset ${DATASET} --output ${output} --samples-output ${samples} --max-samples ${MAX_SAMPLES} --seed ${SEED} --max-tokens ${MAX_TOKENS} --max-model-len ${MAX_MODEL_LEN} --temperature ${TEMPERATURE} --top-p ${TOP_P} --top-k ${TOP_K} --gpu-memory-utilization ${GPU_MEMORY_UTILIZATION} --batch-size ${BATCH_SIZE} ${debug_args[*]}"
  echo "[${method}] ${cmd}" >> "${COMMANDS_FILE}"
  (
    source "${ACTIVATE}"
    cd "${PROJECT_ROOT}"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES="${gpu}"
    if [ -n "${debug_file}" ]; then
      export KVARN_DEBUG_STATS=1
      export KVARN_DEBUG_STATS_FILE="${debug_file}"
    fi
    "${PYTHON}" "${RUNNER}" \
      --method "${runner_method}" \
      --model "${MODEL}" \
      --dataset "${DATASET}" \
      --output "${output}" \
      --samples-output "${samples}" \
      --max-samples "${MAX_SAMPLES}" \
      --seed "${SEED}" \
      --max-tokens "${MAX_TOKENS}" \
      --max-model-len "${MAX_MODEL_LEN}" \
      --temperature "${TEMPERATURE}" \
      --top-p "${TOP_P}" \
      --top-k "${TOP_K}" \
      --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
      --batch-size "${BATCH_SIZE}" \
      "${debug_args[@]}"
  ) > "${method_log}" 2>&1 &
  pids["${method}"]=$!
  echo "launched ${method} on physical_gpu=${gpu} pid=${pids[$method]} log=${method_log} output=${output}" | tee -a "${LAUNCHER_LOG}"
  sleep 7
done

{
  echo "{"
  first=1
  for method in "${all_methods[@]}"; do
    if [ "${first}" -eq 0 ]; then echo ","; fi
    first=0
    printf '  "%s": {"pid": %s, "physical_gpu": %s, "log": "%s", "output": "%s"}' \
      "${method}" "${pids[$method]}" "${gpu_map[$method]}" "${log_map[$method]}" "${output_map[$method]}"
  done
  echo
  echo "}"
} > "${PIDS_FILE}"

overall=0
for method in "${all_methods[@]}"; do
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
  for method in "${all_methods[@]}"; do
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
nvidia-smi > "${GPU_AFTER}" 2>&1 || true

exit "${overall}"

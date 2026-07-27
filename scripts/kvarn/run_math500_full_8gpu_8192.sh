#!/usr/bin/env bash
set -u

PROJECT_ROOT="/data/zypan/kvarn-repro"
ACTIVATE="${PROJECT_ROOT}/scripts/activate_kvarn_fixed.sh"
RUNNER="${PROJECT_ROOT}/bench/bench_math500_kvarn_50.py"
MODEL="${PROJECT_ROOT}/models/Qwen3-4B"
DATASET="${PROJECT_ROOT}/datasets/math500/test.jsonl"
PYTHON="${PROJECT_ROOT}/envs/kvarn/bin/python"
RESULTS="${PROJECT_ROOT}/results/math500_full_8192"
LOGS="${PROJECT_ROOT}/logs/math500_full_8192"

SEED=42
MAX_TOKENS=8192
MAX_MODEL_LEN=9216
TEMPERATURE=0.6
TOP_P=0.95
TOP_K=20
GPU_MEMORY_UTILIZATION=0.82
BATCH_SIZE=4

mkdir -p "${RESULTS}" "${LOGS}"

LAUNCHER_LOG="${LOGS}/launcher_8gpu.log"
COMMANDS_FILE="${LOGS}/commands_executed_8gpu.txt"
PIDS_FILE="${LOGS}/process_pids_8gpu.json"
EXIT_CODES_FILE="${LOGS}/process_exit_codes_8gpu.json"
GPU_BEFORE="${LOGS}/nvidia_smi_before_8gpu.log"
GPU_AFTER="${LOGS}/nvidia_smi_after_8gpu.log"

: > "${COMMANDS_FILE}"
{
  echo "launcher_start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "project_root=${PROJECT_ROOT}"
  echo "runner=${RUNNER}"
  echo "dataset=${DATASET}"
  echo "model=${MODEL}"
  echo "parallelism=8_processes_two_shards_per_method"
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
  echo "--- df before ---"
  df -h "${PROJECT_ROOT}" || true
} >> "${LAUNCHER_LOG}" 2>&1
nvidia-smi > "${GPU_BEFORE}" 2>&1 || true

jobs=(
  "baseline:0:fp16:0:250:0"
  "baseline:1:fp16:250:500:1"
  "k4v2:0:k4v2:0:250:2"
  "k4v2:1:k4v2:250:500:3"
  "k2v2_fp16meta:0:k2v2_fp16meta:0:250:4"
  "k2v2_fp16meta:1:k2v2_fp16meta:250:500:5"
  "k2v2_fp8meta:0:k2v2_fp8meta:0:250:6"
  "k2v2_fp8meta:1:k2v2_fp8meta:250:500:7"
)

declare -A pids=()
declare -A exit_codes=()

for item in "${jobs[@]}"; do
  IFS=: read -r method shard runner_method start_index end_index gpu <<< "${item}"
  name="${method}_shard${shard}"
  output="${RESULTS}/${name}.json"
  samples="${RESULTS}/${name}_samples.jsonl"
  method_log="${LOGS}/${name}.log"
  debug_file=""
  debug_args=()
  debug_env=()
  if [ "${method}" != "baseline" ]; then
    debug_file="${LOGS}/${name}_debug_stats.jsonl"
    rm -f "${debug_file}"
    debug_args=(--debug-stats-file "${debug_file}")
    debug_env=(KVARN_DEBUG_STATS=1 KVARN_DEBUG_STATS_FILE="${debug_file}")
  fi
  cmd="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${gpu} ${debug_env[*]} ${PYTHON} ${RUNNER} --method ${runner_method} --model ${MODEL} --dataset ${DATASET} --output ${output} --samples-output ${samples} --start-index ${start_index} --end-index ${end_index} --max-samples 500 --seed ${SEED} --max-tokens ${MAX_TOKENS} --max-model-len ${MAX_MODEL_LEN} --temperature ${TEMPERATURE} --top-p ${TOP_P} --top-k ${TOP_K} --gpu-memory-utilization ${GPU_MEMORY_UTILIZATION} --batch-size ${BATCH_SIZE} ${debug_args[*]}"
  echo "[${name}] ${cmd}" >> "${COMMANDS_FILE}"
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
      --start-index "${start_index}" \
      --end-index "${end_index}" \
      --max-samples 500 \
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
  pids["${name}"]=$!
  echo "launched ${name} on physical_gpu=${gpu} dataset_index=[${start_index},${end_index}) pid=${pids[$name]} log=${method_log} output=${output}" | tee -a "${LAUNCHER_LOG}"
  sleep 5
done

{
  echo "{"
  first=1
  for item in "${jobs[@]}"; do
    IFS=: read -r method shard runner_method start_index end_index gpu <<< "${item}"
    name="${method}_shard${shard}"
    if [ "${first}" -eq 0 ]; then echo ","; fi
    first=0
    printf '  "%s": {"pid": %s, "physical_gpu": %s, "dataset_index_range": [%s, %s], "log": "%s", "output": "%s"}' \
      "${name}" "${pids[$name]}" "${gpu}" "${start_index}" "${end_index}" "${LOGS}/${name}.log" "${RESULTS}/${name}.json"
  done
  echo
  echo "}"
} > "${PIDS_FILE}"

overall=0
for item in "${jobs[@]}"; do
  IFS=: read -r method shard runner_method start_index end_index gpu <<< "${item}"
  name="${method}_shard${shard}"
  pid="${pids[$name]}"
  if wait "${pid}"; then
    exit_codes["${name}"]=0
  else
    exit_codes["${name}"]=$?
    overall=1
  fi
  echo "completed ${name} pid=${pid} exit_code=${exit_codes[$name]}" | tee -a "${LAUNCHER_LOG}"
done

{
  echo "{"
  first=1
  for item in "${jobs[@]}"; do
    IFS=: read -r method shard runner_method start_index end_index gpu <<< "${item}"
    name="${method}_shard${shard}"
    if [ "${first}" -eq 0 ]; then echo ","; fi
    first=0
    printf '  "%s": %s' "${name}" "${exit_codes[$name]}"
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

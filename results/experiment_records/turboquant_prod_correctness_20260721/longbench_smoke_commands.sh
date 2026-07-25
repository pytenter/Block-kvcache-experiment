#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/hierarchical-gtq
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_CACHE=/root/autodl-tmp/hf_cache/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LONGBENCH_DATA_DIR=/root/autodl-tmp/hierarchical-gtq/data/LongBench/data
export BLOCKGTQ_RESULTS_DIR=/root/autodl-tmp/hierarchical-gtq/results/longbench/blockgtq

/root/autodl-tmp/envs/aquakv/bin/python third_party/blockgtq/bench/bench_longbench.py --model /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct --method tq_prod --k-bits 3 --v-bits 3 --tq-seed 42 --qjl-seed 1042 --subtasks qasper --max-samples 1 --max-input 8192 --out-tag tq_prod_k3_v3_qasper_n1
/root/autodl-tmp/envs/aquakv/bin/python third_party/blockgtq/bench/bench_longbench.py --model /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct --method tq_prod --k-bits 3 --v-bits 3 --tq-seed 42 --qjl-seed 1042 --subtasks qasper --max-samples 5 --max-input 8192 --out-tag tq_prod_k3_v3_qasper_n5
/root/autodl-tmp/envs/aquakv/bin/python third_party/blockgtq/bench/bench_longbench.py --model /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct --method tq_prod --k-bits 3 --v-bits 3 --tq-seed 42 --qjl-seed 1042 --subtasks qasper hotpotqa multifieldqa_en passage_retrieval_en --max-samples 1 --max-input 8192 --out-tag tq_prod_k3_v3_4tasks_n1

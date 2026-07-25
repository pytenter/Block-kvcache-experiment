#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/hierarchical-gtq
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_CACHE=/root/autodl-tmp/hf_cache/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LONGBENCH_DATA_DIR=/root/autodl-tmp/hierarchical-gtq/data/LongBench/data
export BLOCKGTQ_RESULTS_DIR=/root/autodl-tmp/hierarchical-gtq/results/longbench/blockgtq

mkdir -p logs/longbench/turboquant_prod_theory_validation

/root/autodl-tmp/envs/aquakv/bin/python third_party/blockgtq/bench/bench_longbench.py --model /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct --method tq_prod --k-bits 3 --v-bits 3 --tq-seed 42 --qjl-seed 2042 --subtasks qasper --max-samples 5 --max-input 8192 --out-tag tq_prod_k3_v3_qasper_n5_r42_q2042 > logs/longbench/turboquant_prod_theory_validation/tq_prod_k3_v3_qasper_n5_r42_q2042.log 2>&1
/root/autodl-tmp/envs/aquakv/bin/python third_party/blockgtq/bench/bench_longbench.py --model /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct --method tq_prod --k-bits 3 --v-bits 3 --tq-seed 42 --qjl-seed 3042 --subtasks qasper --max-samples 5 --max-input 8192 --out-tag tq_prod_k3_v3_qasper_n5_r42_q3042 > logs/longbench/turboquant_prod_theory_validation/tq_prod_k3_v3_qasper_n5_r42_q3042.log 2>&1
/root/autodl-tmp/envs/aquakv/bin/python third_party/blockgtq/bench/bench_longbench.py --model /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct --method tq_prod --k-bits 3 --v-bits 3 --tq-seed 42 --qjl-seed 4042 --subtasks qasper --max-samples 5 --max-input 8192 --out-tag tq_prod_k3_v3_qasper_n5_r42_q4042 > logs/longbench/turboquant_prod_theory_validation/tq_prod_k3_v3_qasper_n5_r42_q4042.log 2>&1
/root/autodl-tmp/envs/aquakv/bin/python third_party/blockgtq/bench/bench_longbench.py --model /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct --method tq_prod --k-bits 3 --v-bits 3 --tq-seed 42 --qjl-seed 5042 --subtasks qasper --max-samples 5 --max-input 8192 --out-tag tq_prod_k3_v3_qasper_n5_r42_q5042 > logs/longbench/turboquant_prod_theory_validation/tq_prod_k3_v3_qasper_n5_r42_q5042.log 2>&1
/root/autodl-tmp/envs/aquakv/bin/python third_party/blockgtq/bench/bench_longbench.py --model /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct --method tq_prod --k-bits 3 --v-bits 3 --tq-seed 43 --qjl-seed 1042 --subtasks qasper --max-samples 5 --max-input 8192 --out-tag tq_prod_k3_v3_qasper_n5_r43_q1042 > logs/longbench/turboquant_prod_theory_validation/tq_prod_k3_v3_qasper_n5_r43_q1042.log 2>&1
/root/autodl-tmp/envs/aquakv/bin/python third_party/blockgtq/bench/bench_longbench.py --model /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct --method tq_prod --k-bits 3 --v-bits 3 --tq-seed 44 --qjl-seed 1042 --subtasks qasper --max-samples 5 --max-input 8192 --out-tag tq_prod_k3_v3_qasper_n5_r44_q1042 > logs/longbench/turboquant_prod_theory_validation/tq_prod_k3_v3_qasper_n5_r44_q1042.log 2>&1
/root/autodl-tmp/envs/aquakv/bin/python third_party/blockgtq/bench/bench_longbench.py --model /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct --method tq_prod --k-bits 3 --v-bits 3 --tq-seed 45 --qjl-seed 1042 --subtasks qasper --max-samples 5 --max-input 8192 --out-tag tq_prod_k3_v3_qasper_n5_r45_q1042 > logs/longbench/turboquant_prod_theory_validation/tq_prod_k3_v3_qasper_n5_r45_q1042.log 2>&1
/root/autodl-tmp/envs/aquakv/bin/python third_party/blockgtq/bench/bench_longbench.py --model /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct --method tq_prod --k-bits 3 --v-bits 3 --tq-seed 46 --qjl-seed 1042 --subtasks qasper --max-samples 5 --max-input 8192 --out-tag tq_prod_k3_v3_qasper_n5_r46_q1042 > logs/longbench/turboquant_prod_theory_validation/tq_prod_k3_v3_qasper_n5_r46_q1042.log 2>&1

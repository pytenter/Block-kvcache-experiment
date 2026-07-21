#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/hierarchical-gtq
/root/autodl-tmp/envs/aquakv/bin/python scripts/analyze_turboquant_outlier_channels.py --calib-cache calib_caches/llama31_8b_instruct_wt2_test_2k.pt --output-dir results/experiment_records/turboquant_oa_stage_a_20260721 --score-type channel_l2 --top-k 32 --sample-offset 0 --seed 20260721

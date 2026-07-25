#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/hierarchical-gtq

/root/autodl-tmp/envs/aquakv/bin/python scripts/validate_turboquant_prod_theory.py --dimension 128 --qjl-trials 2000 --prod-trials 1000 --data-seed 20260721 --dtype float64 --output-dir results/experiment_records/turboquant_prod_theory_validation_20260721

bash results/experiment_records/turboquant_prod_theory_validation_20260721/qasper_seed_sweep_commands.sh

/root/autodl-tmp/envs/aquakv/bin/python scripts/summarize_turboquant_prod_theory_results.py

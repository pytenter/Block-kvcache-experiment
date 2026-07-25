# Missing or Incomplete Tasks

Only items confirmed missing or incomplete from inspected artifacts are listed here.

## Missing

- QJL-only fixed-vector Monte Carlo: no artifact with fixed `(x,y)`, varying QJL matrix/seed, `num_seeds`, `bias`, `variance`, `normalized_variance`, `theoretical_bound`, or `variance_to_bound_ratio`.
- Full Prod3 fixed-vector Monte Carlo: no artifact with fixed unit `(x,y)`, rotation/QJL seed trials, MSE2/MSE3/Prod3 comparison, or normalized inner-product MSE.
- Rotation seed sweep: no artifact fixing QJL seed while varying rotation seed.
- Raw trial data: no per-seed or per-trial CSV/JSON for QJL-only MC, Prod3 MC, or seed sensitivity.

## Incomplete

- qasper n=5 seed sensitivity: one run exists with `tq_seed_base=42`, `qjl_seed_base=1042`, score `12.16`; this is a single-seed smoke, not a sweep.
- Seed reproducibility: unit-level determinism exists, but no repeated qasper run with identical seeds was found.

## Minimal Commands To Run Later

Do not run these until explicitly requested.

```bash
# QJL-only MC: expected to create raw per-seed rows and summary.
python <theory_validation_script>.py --mode qjl_only --d 128 --num-seeds 2000 --fixed-vectors all --out results/experiment_records/turboquant_prod_theory_validation_20260721/qjl_only_trials.csv

# Prod3 MC: expected to compare MSE2, MSE3, Prod3 and save raw trials.
python <theory_validation_script>.py --mode prod3 --d 128 --num-trials 2000 --compare mse2 mse3 prod3 --out results/experiment_records/turboquant_prod_theory_validation_20260721/prod3_trials.csv

# qasper QJL seed sweep: fixed rotation seed, vary QJL seed, n=5.
for qjl_seed in 1042 2042 3042 4042 5042; do
  /root/autodl-tmp/envs/aquakv/bin/python third_party/blockgtq/bench/bench_longbench.py --model /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct --method tq_prod --k-bits 3 --v-bits 3 --tq-seed 42 --qjl-seed "$qjl_seed" --subtasks qasper --max-samples 5 --max-input 8192 --out-tag "tq_prod_k3_v3_qasper_n5_qjl_${qjl_seed}"
done
```

The placeholder `<theory_validation_script>.py` is intentional: no existing script implementing the required theory protocol was found.

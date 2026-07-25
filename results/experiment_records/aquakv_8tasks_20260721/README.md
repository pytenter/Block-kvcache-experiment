# AQUA-KV LongBench 8x50 Baseline

Date: 2026-07-21

## Purpose

This record archives the formal AQUA-KV LongBench baseline for 8 tasks x 50 samples on Llama-3.1-8B-Instruct.
The earlier 4-task experiment is treated as runner protocol alignment evidence. The four overlapping tasks reach exact task-level parity with the old 4x50 AQUA-KV result.

## Model and Environment

- Model: `/root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct`
- Python: `3.10.20`
- PyTorch: `2.5.1+cu121`
- Transformers: `4.46.3`
- Datasets: `2.20.0`
- PyTorch CUDA: `12.1`
- GPU: `NVIDIA GeForce RTX 4090 D`
- AQUA-KV commit: `e744183f2f3a4a90381f20a6975456871fd1ae29`

## Predictor

- Path: `results/aquakv/predictors/llama31_8b_wikitext2_n8_s2048_higgs2bit_smoke_fixed.pt`
- Size: `390379770` bytes
- SHA256: `c09d62a77c6db972f8c9f755e1daec139f91af9ab379eb4d26c2ed632be1036f`
- Predictor dtype: `torch.float32`

## AQUA-KV Configuration

- Method: `AQUA-KV-HIGGS-d2n16`
- Model dtype: `torch.float16`
- Max input: `8192`
- `edenn_d=2`
- `edenn_n=16`
- `hadamard_groupsize=1024`
- FP16 prefix: `4`
- FP16 recent buffer: `128`
- Layer 0: HIGGS `d=2,n=256`, nominal 4-bit configuration
- Layers 1-31: predictor residual HIGGS `d=2,n=16`, nominal 2-bit configuration

AQUA-KV keeps the prefix tokens and recent buffer in FP16, and layer 0 uses a nominal 4-bit configuration. Therefore this result must not be described as every layer and every token being strictly uniform 2-bit. Without real KV memory measurements, this result also must not be described as having the same compression budget as Block-GTQ K2V2.

Buffered Block-GTQ is not part of this AQUA-KV experiment. The runner uses AQUA-KV's `get_aqua_cache` path.

## LongBench Protocol

- Tasks: `qasper`, `hotpotqa`, `multifieldqa_en`, `2wikimqa`, `gov_report`, `trec`, `passage_retrieval_en`, `lcc`
- Samples per task: `50`
- Sample selection: fixed first 50 rows per task
- Prompt, chat template, middle truncation, generation length, and scorer: unchanged from the validated runner
- `do_sample=False`
- LongBench pin: `2e00731f8d0bff23dc4325161044d0ed8af94c1e`

## Command

```bash
#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/hierarchical-gtq

exec /root/autodl-tmp/envs/aquakv/bin/python \
  bench/bench_longbench_aquakv.py \
  --method aquakv \
  --model /root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct \
  --subtasks \
    qasper \
    hotpotqa \
    multifieldqa_en \
    2wikimqa \
    gov_report \
    trec \
    passage_retrieval_en \
    lcc \
  --max-samples 50 \
  --max-input 8192 \
  --predictors-path \
    results/aquakv/predictors/llama31_8b_wikitext2_n8_s2048_higgs2bit_smoke_fixed.pt \
  --edenn-d 2 \
  --edenn-n 16 \
  --hadamard-groupsize 1024 \
  --out-tag aquakv_8tasks_50
```

## Scores

| Task | Metric | Samples | Score | Runtime |
|---|---|---:|---:|---:|
| qasper | qa_f1 | 50 | 45.01 | 119.5s |
| hotpotqa | qa_f1 | 50 | 42.49 | 151.1s |
| multifieldqa_en | qa_f1 | 50 | 60.43 | 135.7s |
| 2wikimqa | qa_f1 | 50 | 50.55 | 114.7s |
| gov_report | rouge_l | 50 | 32.49 | 925.8s |
| trec | classification | 50 | 72.00 | 195.6s |
| passage_retrieval_en | retrieval | 50 | 76.00 | 149.2s |
| lcc | code_sim | 50 | 65.46 | 128.1s |

- Recomputed 8-task average: `55.55375`
- Displayed average: `55.55`
- Sum of per-task runtimes: `1919.7s`

## Overlap With Old 4-Task Result

| Task | Old 4x50 | New 8x50 | Delta |
|---|---:|---:|---:|
| qasper | 45.01 | 45.01 | 0.00 |
| hotpotqa | 42.49 | 42.49 | 0.00 |
| multifieldqa_en | 60.43 | 60.43 | 0.00 |
| passage_retrieval_en | 76.00 | 76.00 | 0.00 |

The parity claim is task-level exact parity. The current runner does not save per-sample prediction, reference, prompt token length, or sample index, so this archive cannot prove per-sample text identity.

## Integrity Check

- Result JSON exists: yes
- Log exists: yes
- All 8 tasks present: yes
- Each task has `n=50`: yes
- Scores are finite: yes
- Runtimes are finite: yes
- Recomputed average equals `55.55375`: yes
- JSON displayed average is `55.55`: yes
- Total runtime is approximately `1919.7s`: yes
- Log contains normal `Saved ... longbench_aquakv_8tasks_50.json`: yes
- Log scan found traceback, CUDA OOM, NaN, Inf, killed, error, or abnormal exit: no
- Old 4-task result files were not overwritten: yes

## Artifacts

- Result: `/root/autodl-tmp/hierarchical-gtq/results/longbench/aquakv/longbench_aquakv_8tasks_50.json`
- Log: `/root/autodl-tmp/hierarchical-gtq/logs/longbench/aquakv_8tasks_50.log`
- Record directory: `/root/autodl-tmp/hierarchical-gtq/results/experiment_records/aquakv_8tasks_20260721`

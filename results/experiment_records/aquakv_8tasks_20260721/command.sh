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

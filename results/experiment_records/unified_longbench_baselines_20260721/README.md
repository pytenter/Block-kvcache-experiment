# Unified LongBench 8x50 Baselines

Date: 2026-07-21

## 1. Purpose

This archive consolidates existing Llama-3.1-8B-Instruct LongBench baselines. It is a read-only audit and reporting pass: no new experiment was launched, no runner was changed, and no result value was modified.

## 2. Formal 8x50 Main Table

Only complete 8-task x 50-sample results are included in the main score table. Scores are ordered as qasper, hotpotqa, multifieldqa_en, 2wikimqa, gov_report, trec, passage_retrieval_en, lcc. The average is recomputed from the eight task scores rather than trusted from the JSON summary field.

| Method | Qasper | HotpotQA | MultiFieldQA_EN | 2WikiMQA | GovReport | TREC | PassageRetrieval_EN | LCC | Avg Recomputed | Avg Recorded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16, Block-GTQ runner | 43.40 | 42.52 | 58.55 | 51.29 | 34.89 | 72.00 | 76.00 | 65.64 | 55.53625 | 55.54 |
| Uniform TurboQuant-MSE K3V3, Block-GTQ runner | 41.86 | 45.99 | 55.08 | 42.13 | 32.78 | 74.00 | 74.00 | 63.32 | 53.64500 | 53.65 |
| Block-GTQ K3V3, original projection wrapper | 43.33 | 44.04 | 53.88 | 43.36 | 34.27 | 68.00 | 76.00 | 69.18 | 54.00750 | 54.01 |
| Uniform TurboQuant-MSE K2V2, Block-GTQ runner | 37.06 | 29.45 | 44.46 | 22.47 | 29.10 | 66.00 | 34.00 | 40.36 | 37.86250 | 37.86 |
| Block-GTQ K2V2, original projection wrapper | 41.55 | 41.25 | 50.84 | 40.07 | 32.81 | 72.00 | 68.00 | 56.22 | 50.34250 | 50.34 |
| FP16, KVTuner runner | 43.14 | 42.52 | 58.55 | 51.29 | 34.61 | 72.00 | 76.00 | 65.64 | 55.46875 | 55.47 |
| KIVI K2V2 | 30.23 | 33.34 | 45.82 | 39.72 | 27.97 | 60.00 | 66.00 | 43.74 | 43.35250 | 43.35 |
| KVTuner KIVI4-0 mixed | 45.15 | 42.26 | 58.62 | 45.45 | 32.67 | 72.00 | 76.00 | 60.48 | 54.07875 | 54.08 |
| AQUA-KV prefix4/recent128/L0-4bit/L1-31-2bit | 45.01 | 42.49 | 60.43 | 50.55 | 32.49 | 72.00 | 76.00 | 65.46 | 55.55375 | 55.55 |

## 3. Comparability Conclusions

Directly comparable:

- FP16, Uniform TurboQuant-MSE K2V2/K3V3, and original Block-GTQ K2V2/K3V3 within the original Block-GTQ runner. They share result schema, runner, task protocol, prompt config, truncation, generation settings, and scorer evidence.

Comparable with caveats:

- AQUA-KV: it uses a separate runner, but the runner reuses the same vendored LongBench config/scorer and the four overlapping tasks have exact task-level parity with the old AQUA-KV 4x50 protocol alignment result.
- KIVI K2V2 and KVTuner KIVI4-0: they use a separate KVTuner runner that mirrors the same LongBench protocol, but use Transformers 4.47.1 and lack full cross-runner parity evidence against every main-table method.
- FP16 under the KVTuner runner: useful as a runner-local reference for KIVI/KVTuner, but not a replacement for the original Block-GTQ runner FP16 baseline.

Not directly comparable or insufficient evidence:

- Buffered Block-GTQ K2V2 currently has only four-task results and is an independent cache-hook variant. It is not a substitute for original Block-GTQ K2V2.
- Any Qwen results are excluded because this table targets Llama-3.1-8B-Instruct.
- Any result without all eight tasks or without 50 samples per task is excluded from the main table.

Compression budget comparability:

- No method has a true KV cache bytes/token measurement in these result artifacts.
- Therefore no compressed methods should be described as strictly equal-budget against each other based only on nominal K/V bits.

## 4. AQUA-KV Positioning

- Formal 8-task average: `55.55` displayed, `55.55375` exact recomputed.
- The four overlapping tasks match the old AQUA-KV 4x50 result exactly at task-score level: qasper `45.01`, hotpotqa `42.49`, multifieldqa_en `60.43`, passage_retrieval_en `76.00`.
- The runner does not save per-sample prediction, reference, prompt token length, or sample index. It cannot prove per-sample text identity.
- AQUA-KV keeps FP16 prefix tokens: `prefix=4`.
- AQUA-KV keeps an FP16 recent window: `recent_buffer=128`.
- Layer 0 uses HIGGS `d=2,n=256`, a nominal 4-bit configuration.
- Layers 1-31 use predictor residual HIGGS `d=2,n=16`, a nominal 2-bit configuration.
- AQUA-KV must not be described as all layers and all tokens being strictly uniform 2-bit.
- Without real effective bits/token or KV bytes/token measurement, AQUA-KV must not be claimed to have the same compression budget as Block-GTQ K2V2.

## 5. Buffered Block-GTQ Positioning

- Buffered Block-GTQ is an independent variant using `patch_model_kv_buffered`.
- It is not equivalent to original Block-GTQ's projection-wrapper path.
- It must not replace original Block-GTQ K2V2 as the main baseline.
- Existing buffered Block-GTQ K2V2 evidence is four tasks x 50 samples, so it is in `incomplete_or_noncomparable_results.csv`.
- Recorded buffered cache parameters include `n_sink_token=4`, `recent_window=128`, and `cache_block_size=128`.
- A later sink/recent buffer ablation is needed before treating buffered Block-GTQ as a calibrated main baseline.

## 6. Current Gaps

- Buffered Block-GTQ K2V2 lacks a complete 8-task x 50 result.
- Block-GTQ original result JSON lacks Transformers, Torch, Datasets, tokenizer metadata, and detailed runtime metadata; environment is available only from reproduction metadata.
- KIVI K2V2 has complete result/log evidence but the referenced run wrapper file is missing; exact launch command evidence is incomplete.
- KVTuner and KIVI lack direct all-task parity against the original Block-GTQ runner.
- No method records true KV cache bytes/token.
- No compressed method records full effective cache memory including scale/metadata and FP16 residual regions.
- The AQUA-KV runner does not save per-sample outputs, so per-sample parity cannot be audited.
- Several methods lack explicit model layer count in result JSON; layer count is inferred only where runner metadata or model config evidence exists.

## 7. KVTuner Layerwise Bits

KVTuner KIVI4-0 uses the YAML file `third_party/kvtuner/calibration_presets/Meta-Llama-3.1-8B-Instruct_kivi_KVTuner4_0.yaml`.

- Average K bits: `3.5625`
- Average V bits: `2.5625`
- Average KV bits: `3.0625`
- Distribution: `K2_V2=9`, `K4_V2=16`, `K4_V4=6`, `K8_V8=1`
- Per-layer K/V bits: `0 K8/V8; 1 K4/V4; 2 K4/V4; 3 K4/V4; 4 K2/V2; 5 K2/V2; 6 K4/V2; 7 K4/V4; 8 K4/V2; 9 K4/V2; 10 K4/V2; 11 K4/V2; 12 K4/V2; 13 K2/V2; 14 K4/V2; 15 K4/V2; 16 K4/V2; 17 K2/V2; 18 K4/V2; 19 K4/V2; 20 K4/V2; 21 K2/V2; 22 K4/V2; 23 K2/V2; 24 K2/V2; 25 K2/V2; 26 K4/V2; 27 K2/V2; 28 K4/V2; 29 K4/V4; 30 K4/V2; 31 K4/V4`.

## 8. Next Stage

- P0: complete buffered Block-GTQ K2V2 as an 8-task x 50 run if it is intended to become a main baseline.
- P1: measure true KV cache bytes/token for AQUA-KV, original Block-GTQ, buffered Block-GTQ, KIVI, and KVTuner.
- P2: run buffered Block-GTQ sink/recent ablations.
- P3: run Qwen sensitive-layer mixed-precision joint experiments.
- P4: move to Block-GTQ and PM-KVQ fusion.

Because the main non-buffered baselines are complete, the highest-value next experiment is either P0 for buffered Block-GTQ completeness or P1 for true memory-budget comparability.

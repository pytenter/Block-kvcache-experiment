# KVarN MATH-500 Full Protocol Audit

Audit date: 2026-07-26

Scope: read-only audit of the existing full MATH-500 outputs under `results/math500_full/` and logs under `logs/math500_full/`. No 500-sample evaluation was rerun, no GPU workload was launched, and no implementation files were modified.

## One-page conclusion

1. The primary reason the FP16 baseline is only `86/500 = 17.2%` is not an observed FP16 model-quality failure. Every FP16 sample generated exactly 512 tokens and ended with `finish_reason=length`; every wrong FP16 sample was length-truncated. The outputs also contain `<think>` in `500/500`, contain `</think>` in `0/500`, and contain `\boxed{` in `0/500`. See `results/math500_full/token_statistics.json` and runner token persistence in `bench/bench_math500_kvarn_50.py:418`.

2. Thinking mode was actually enabled. The runner calls `apply_chat_template(..., add_generation_prompt=True, enable_thinking=True)` in `build_prompt` (`bench/bench_math500_kvarn_50.py:93-101`). The tokenizer template only injects an empty closed thinking block when `enable_thinking is false` (`models/Qwen3-4B/tokenizer_config.json:230`), and observed outputs begin thinking but never close it.

3. Actual average generated tokens are `512.0` for every method. Existing result files already save `generated_tokens`, so token counts do not need reconstruction from text. No output token IDs are saved, so exact token-id-level post-hoc analysis is unavailable without rerun.

4. There is massive length truncation: `500/500` samples for all four methods have `finish_reason=length`; `finish_reason=stop` is `0/500`.

5. There are likely answer-extraction/score risks, but the dominant current failure is incomplete generation. FP16 has `414` wrong samples; all `414` are length-truncated and have no `\boxed{`. One sample has an empty extracted answer, and `83` wrong FP16 samples contain the reference answer literal somewhere in raw text. These are listed, without changing scores, in `results/math500_full/suspected_scoring_errors.json`.

6. Average bitwidths derived from current implementation are:

| Method | Body bits/element | Metadata bits/element | Theoretical effective bits/element | Physical bits/element |
|---|---:|---:|---:|---:|
| FP16 baseline | 16.000 | 0.000 | 16.000 | 16.000 |
| K4V2 | 3.000 | 0.375 | 3.375 | 3.375 |
| K2V2 FP16meta | 2.000 | 0.375 | 2.375 | 2.375 |
| K2V2 FP8meta | 2.000 | 0.250 | 2.250 | 2.250 |

The previously reported K2V2 FP16meta values `tile_bytes=9728` and `physical bits/element=2.375` are confirmed from the current final code path, not just accepted by name. The calculation follows `KVarNConfig.tile_bytes` and `tile_bytes_aligned` (`repos/KVarN/vllm/model_executor/layers/quantization/kvarn/config.py:141-168`) and the actual packed write order in `_write_packed` (`repos/KVarN/vllm/v1/attention/backends/kvarn_attn.py:1423-1452`).

7. This experiment should not be called a paper-level MATH-500 reproduction yet. It is a useful four-method code-path acceptance run over all 500 MATH-500 samples. The local files do not contain enough evidence for the paper's exact MATH-500 prompt, thinking setting, generation length, stop criteria, or evaluator. The current project report also says the result is not a paper benchmark claim (`reports/kvarn_math500_full_reproduction_report.md:93-96`).

8. From existing files we can supplement: generated-token statistics, finish reasons, prompt lengths, backend/dtype evidence, answer-extraction diagnostics, suspected scoring-risk lists, and bitwidth derivation. A rerun is required for non-truncated answers with a larger `max_tokens`, persisted `prompt_token_ids`/output token IDs/stop reasons, and any claim that depends on the exact paper protocol or official evaluator.

## Git status record

Start status was recorded before this audit output was generated:

- Outer repo commit: `e923ee8281ce9893ce62dfe414dc68d1731ed748`
- Outer branch: `master`
- Outer `git status --short`: clean
- Inner KVarN commit: `e6dbd0fc930d3cead936150ea5b1873dd9799d1b`
- Inner KVarN branch: `repro/kvarn-k2v2-fp8meta`
- Inner `git status --short`: clean

End status was recorded after writing only audit artifacts; see the final section.

## A. FP16 baseline accuracy

The baseline result file has `86` correct samples and `414` wrong samples. Its token statistics show:

- total generated tokens: `256000`
- mean / median / min / max: `512.0 / 512 / 512 / 512`
- `finish_reason=length`: `500`
- `finish_reason=stop`: `0`
- `<think>` count: `500`
- `</think>` count: `0`
- `\boxed{` count: `0`

The runner stores `generated_tokens` directly from vLLM output token IDs (`len(out.token_ids)`) at `bench/bench_math500_kvarn_50.py:418`, so the count is not a text reconstruction. The result schema does not contain `prompt_token_ids`, output token IDs, or `stop_reason`; it contains `prompt_tokens`, `generated_tokens`, `finish_reason`, `raw_prediction`, `extracted_answer`, and correctness fields.

Primary conclusion: the FP16 score is low because the run is capped at 512 generated tokens while Qwen3 thinking output continues and never reaches a closed reasoning section or boxed final answer.

## B. Can token counts be supplemented?

Yes, for generated-token counts. Existing result files already save `generated_tokens`, and those values come from output token IDs during generation (`bench/bench_math500_kvarn_50.py:418`). Therefore the generated-token statistics are direct.

No, for exact post-hoc output token ID analysis. The saved JSONL rows do not include output token IDs, `prompt_token_ids`, or `stop_reason`. Text re-tokenization is unnecessary for aggregate generated-token counts, but would only be a reconstruction if exact token IDs were required later.

Per-method generated-token statistics:

| Method | Total gen tokens | Mean | Std | Median | Min | Max | P90 | P95 | Length | Stop | Tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16 baseline | 256000 | 512.0 | 0.0 | 512 | 512 | 512 | 512 | 512 | 500 | 0 | 384.965 |
| K4V2 | 256000 | 512.0 | 0.0 | 512 | 512 | 512 | 512 | 512 | 500 | 0 | 207.422 |
| K2V2 FP16meta | 256000 | 512.0 | 0.0 | 512 | 512 | 512 | 512 | 512 | 500 | 0 | 214.534 |
| K2V2 FP8meta | 256000 | 512.0 | 0.0 | 512 | 512 | 512 | 512 | 512 | 500 | 0 | 199.739 |

The end-to-end `tokens/s` values above use `total_generated_tokens / runtime`, not total runtime alone.

## C. Bitwidth derivation

The KVarN presets are defined in `repos/KVarN/vllm/model_executor/layers/quantization/kvarn/config.py:21-38`. The actual storage math comes from:

- packed K bytes: `k_packed_bytes` (`config.py:86-88`)
- packed V bytes: `v_packed_bytes` (`config.py:90-93`)
- FP8 scale-byte switch: `metadata_scale_is_fp8` and `scale_bytes_per_value` (`config.py:95-101`)
- zero-point bytes: `zero_point_bytes_per_value` (`config.py:103-105`)
- K metadata bytes: `k_metadata_bytes` (`config.py:108-112`)
- V metadata bytes: `v_metadata_bytes` (`config.py:115-119`)
- logical and physical bit formulas: `logical_bits_per_element` and `physical_bits_per_element` (`config.py:133-139`)
- tile bytes and alignment: `tile_bytes` / `tile_bytes_aligned` (`config.py:141-168`)

The runtime KVarN cache shape allocates one packed record per block/head using `cfg.tile_bytes_aligned` in `get_kv_cache_shape` (`repos/KVarN/vllm/v1/attention/backends/kvarn_attn.py:213-240`). The packed record write order is K packed, K column scale, K zero point, K row scale, V packed, V column scale, V row scale, V zero point in `_write_packed` (`kvarn_attn.py:1423-1452`) and in the batched flush path (`kvarn_attn.py:1638-1656`).

For `head_dim=128`, `group_size=128`, each full tile carries `128 * 128 = 16384` K scalars and the same number of V scalars, so the denominator is `32768` K+V scalars.

### FP16 baseline

- K body: 16 bits
- V body: 16 bits
- metadata: none
- theoretical body bits/element: 16.0
- physical bits/element: 16.0

Runtime evidence: baseline log loads dtype `torch.float16`, `kv_cache_dtype=auto`, and `max_seq_len=4096` (`logs/math500_full/baseline.log:15`). It uses the FLASH_ATTN backend (`logs/math500_full/baseline.log:21`).

### K4V2

- K body: 4 bits
- V body: 2 bits
- group size: 128
- K packed bytes: `8192`
- V packed bytes: `4096`
- metadata: six FP16 vectors of length 128, total `1536` bytes
- tile bytes: `13824`
- padding/alignment: `0`
- theoretical body bits/element: `(4 + 2) / 2 = 3.0`
- metadata amortized bits/element: `1536 * 8 / 32768 = 0.375`
- theoretical effective bits/element: `3.375`
- physical bits/element: `13824 * 8 / 32768 = 3.375`

### K2V2 FP16meta

- K body: 2 bits
- V body: 2 bits
- group size: 128
- K packed bytes: `4096`
- V packed bytes: `4096`
- metadata: six FP16 vectors of length 128, total `1536` bytes
- tile bytes: `9728`
- padding/alignment: `0`
- theoretical body bits/element: `2.0`
- metadata amortized bits/element: `1536 * 8 / 32768 = 0.375`
- theoretical effective bits/element: `2.375`
- physical bits/element: `9728 * 8 / 32768 = 2.375`

This confirms the earlier `tile_bytes=9728` and `physical bits/element=2.375` from the current implementation.

### K2V2 FP8meta

- K body: 2 bits
- V body: 2 bits
- group size: 128
- K packed bytes: `4096`
- V packed bytes: `4096`
- metadata: four FP8 scale vectors and two FP16 zero-point vectors, total `1024` bytes
- tile bytes: `9216`
- padding/alignment: `0`
- theoretical body bits/element: `2.0`
- metadata amortized bits/element: `1024 * 8 / 32768 = 0.25`
- theoretical effective bits/element: `2.25`
- physical bits/element: `9216 * 8 / 32768 = 2.25`

The FP8 metadata is not a native FP8 tensor in the saved tile record. It is a `torch.uint8` bit-pattern candidate encoding selected by `_encode_scale_metadata` (`repos/KVarN/vllm/model_executor/layers/quantization/kvarn/kvarn_store.py:32-37`) and decoded in Triton through `_fp8_e4m3fn_uint8_to_f32` / `_load_scale_metadata` (`repos/KVarN/vllm/v1/attention/backends/triton_kvarn_decode.py:55-75`). The implementation itself marks this format as unconfirmed (`repos/KVarN/vllm/model_executor/layers/quantization/kvarn/fp8.py:3-9`), so `PAPER_FP8_FORMAT_UNCONFIRMED` must remain.

FP8 behavior in the current code: NaN encodes to `0`, infinities and out-of-range values clamp to finite max magnitude, and rounding is nearest by lookup (`fp8.py:46-69`). The decode table treats exponent/mantissa patterns as finite E4M3FN-style values and does not produce Inf/NaN (`fp8.py:22-38`).

Unquantized regions: KVarN keeps `sink_tokens=128` in config (`config.py:76-78`) and has a pool for sink plus in-progress tail blocks (`config.py:203-231`). Incoming K/V first enters the FP16 tail pool in `do_kv_cache_update` (`kvarn_attn.py:1753-1809`); full blocks are flushed to packed tiles later. The per-tile physical bitwidths above therefore describe full packed blocks, not the transient FP16 sink/tail pool overhead of a live serving sequence.

## Model, prompt, and generation protocol

Actual model evidence:

- local model path: `/data/zypan/kvarn-repro/models/Qwen3-4B`
- config architecture: `Qwen3ForCausalLM` (`models/Qwen3-4B/config.json:2-4`)
- model type: `qwen3` (`models/Qwen3-4B/config.json:16`)
- config dtype: `bfloat16` (`models/Qwen3-4B/config.json:25`)
- runtime dtype: `torch.float16` (`logs/math500_full/baseline.log:15`)
- tokenizer path: same model path (`logs/math500_full/baseline.log:15`)
- tokenizer config class: `Qwen2Tokenizer` (`models/Qwen3-4B/tokenizer_config.json:237`)
- EOS token: `<|im_end|>` (`models/Qwen3-4B/tokenizer_config.json:232`)
- tokenizer max length: `131072` (`models/Qwen3-4B/tokenizer_config.json:234`)
- revision: `None` in runtime log (`logs/math500_full/baseline.log:15`)

Prompt evidence:

- `build_prompt` creates only a user message; there is no system prompt (`bench/bench_math500_kvarn_50.py:93-96`).
- It calls `apply_chat_template(..., add_generation_prompt=True, enable_thinking=True)` (`bench/bench_math500_kvarn_50.py:97-101`).
- The fallback call without `enable_thinking` only runs on `TypeError` (`bench/bench_math500_kvarn_50.py:102-107`).

Observed rendered prompt template:

```text
<|im_start|>user
{problem}<|im_end|>
<|im_start|>assistant
```

De-identified sample prefix:

```text
<|im_start|>user
Convert the point $(0,3)$ in rectangular coordinates to polar coordinates.  Enter your answer in the form $(r,\theta),$ where ...
<|im_end|>
<|im_start|>assistant
```

Generation evidence:

- default `max_tokens`: `512` (`bench/bench_math500_kvarn_50.py:279`)
- default seed: `42` (`bench/bench_math500_kvarn_50.py:280`)
- default temperature: `0.0` (`bench/bench_math500_kvarn_50.py:283`)
- default top_p: `1.0` (`bench/bench_math500_kvarn_50.py:284`)
- default top_k: `-1` (`bench/bench_math500_kvarn_50.py:285`)
- `do_sample`: `False` because temperature is not greater than zero (`bench/bench_math500_kvarn_50.py:303`)
- `SamplingParams` include `max_tokens`, `temperature`, `top_p`, `top_k`, and `seed`, but no explicit stop string, stop token, or repetition penalty (`bench/bench_math500_kvarn_50.py:384-390`)
- vLLM `max_model_len`: `4096` (`bench/bench_math500_kvarn_50.py:391-399`)
- launcher uses the same `--max-tokens 512`, `--seed 42`, `--temperature 0`, `--top-p 1`, `--top-k -1`, and `--batch-size 10` for all methods (`scripts/run_math500_full_4gpu.sh:87`)

Input truncation: no explicit tokenizer truncation is performed in the runner. It records prompt length with `len(tokenizer(prompt).input_ids)` (`bench/bench_math500_kvarn_50.py:381-383`). Existing prompts have mean `78.94`, min `16`, and max `799`, below the runtime `max_model_len=4096`, so the current saved run does not show prompt-side truncation pressure.

Paper protocol comparison: no local paper or official MATH-500 protocol file was found that states the exact paper evaluation prompt, thinking setting, generation length, stop criteria, or evaluator. Therefore these items are `unable_to_confirm_against_paper_from_local_files`.

## Answer extraction and scoring

Extractor and evaluator are in `bench/bench_math500_kvarn_50.py`:

- `extract_answer` strips complete `<think>...</think>` only when both opening and closing tags exist (`bench_math500_kvarn_50.py:110-111`).
- `last_boxed` returns the last `\boxed{...}` or `\fbox{...}` match by brace balancing (`bench_math500_kvarn_50.py:114-130`).
- If a boxed answer exists, it is returned first (`bench_math500_kvarn_50.py:133-137`).
- Fallbacks look for textual answer phrases and then the last non-empty line (`bench_math500_kvarn_50.py:138-149`).
- `normalize_answer` removes formatting tokens and normalizes a few TeX variants (`bench_math500_kvarn_50.py:152-161`).
- `judge_correct` accepts exact normalized equality or substring containment either way (`bench_math500_kvarn_50.py:164-167`).

Handling summary:

- `\boxed{}`: last boxed/fboxed content is used.
- `\frac{1}{2}` vs `0.5`: not mathematically normalized; only string rules apply.
- radicals: no symbolic equivalence.
- percentages: no numeric percent conversion.
- intervals: no interval parser.
- sets: no set parser.
- `x=3` vs `3`: no explicit variable-equation normalization; substring containment may accidentally pass.
- multiple boxed answers: last boxed answer wins.
- no boxed answer: fallback textual regex, then last non-empty line.

Current evaluator consistency with paper or official MATH-500 evaluator: unable to confirm from local files. The current evaluator is a local string heuristic, not an identified official MATH-500 evaluator.

Suspected scoring-risk summary for FP16:

- wrong samples: `414`
- empty extracted answer: `1`
- wrong samples with `finish_reason=length`: `414`
- wrong samples without `\boxed{`: `414`
- wrong samples where raw output contains the reference literal: `83`
- stratified 30-sample review set: saved in `results/math500_full/suspected_scoring_errors.json`

The suspected list is diagnostic only; no scores were changed.

## Four-method fairness

The four runs use the same dataset path, model path, max sample count, and generation parameters in `scripts/run_math500_full_4gpu.sh:4-11` and the shared command template at `scripts/run_math500_full_4gpu.sh:87`. GPU assignment is method-separated across physical GPUs 4, 5, 6, and 7 in `scripts/run_math500_full_4gpu.sh:43-48` and launch lines `92-105`.

Backend evidence:

- baseline uses FLASH_ATTN (`logs/math500_full/baseline.log:21`)
- K4V2 uses KVARN (`logs/math500_full/k4v2.log:23`)
- K2V2 FP16meta uses KVARN (`logs/math500_full/k2v2_fp16meta.log:23`)
- K2V2 FP8meta uses KVARN (`logs/math500_full/k2v2_fp8meta.log:23`)

The result files each contain 500 unique dataset indices covering `0..499`; no missing, duplicate, or shifted rows were detected in `results/math500_full/protocol_audit.json`.

The first-50 exact match check can only prove the new full runner reproduces the old first-50 runner's behavior on those samples. It does not prove consistency with the paper protocol, because the paper protocol itself was not locally confirmed.

Supported conclusions:

- the four code paths run end-to-end over the same 500 samples
- baseline uses FP16/FLASH_ATTN while KVarN methods enter the KVARN backend
- the saved outputs are heavily length-truncated at 512 tokens
- token throughput can be computed from existing outputs
- packed full-tile bitwidths can be derived from current implementation

Unsupported conclusions:

- paper-level MATH-500 accuracy
- official MATH-500 evaluator equivalence
- final-answer quality under a non-truncated generation budget
- exact paper FP8 metadata format
- exact post-hoc token ID traces

## Generated audit artifacts

- `reports/kvarn_math500_protocol_audit.md`
- `results/math500_full/protocol_audit.json`
- `results/math500_full/token_statistics.json`
- `results/math500_full/suspected_scoring_errors.json`
- `results/math500_full/bitwidth_breakdown.json`

## End status

End git status was recorded after generating only the audit artifacts. The outer repo contains the uncommitted audit outputs above. The inner KVarN repo remains unchanged.

- Outer repo commit: `e923ee8281ce9893ce62dfe414dc68d1731ed748`
- Outer `git status --short --untracked-files=all`:

```text
?? reports/kvarn_math500_protocol_audit.md
```

- Inner KVarN commit: `e6dbd0fc930d3cead936150ea5b1873dd9799d1b`
- Inner KVarN `git status --short --untracked-files=all`: clean

The four JSON audit artifacts under `results/math500_full/` exist on disk but are not shown by the outer short status, consistent with result-path ignore rules:

```text
results/math500_full/protocol_audit.json
results/math500_full/token_statistics.json
results/math500_full/suspected_scoring_errors.json
results/math500_full/bitwidth_breakdown.json
```

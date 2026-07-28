The result JSON files produced before the DynamicCache hook fix are invalid
for quantization conclusions.

Invalidated on 2026-07-27 after diagnosis:

- The completed quantized 4x5 runs had predictions identical to FP16 on all
  20 samples.
- The completed uniform/random 4x20 runs had predictions identical to FP16 on
  all 80 samples.
- A zero-quantizer probe attached through `patch_model_kv_buffered` produced
  the same output as FP16 and reported `flush_count=0`.

Root cause:

The buffered cache hook only read legacy `DynamicCache.key_cache` and
`DynamicCache.value_cache` attributes. The installed Transformers version uses
`DynamicCache.layers[layer_idx].keys` and `.values`, so `_flush()` was never
called. These files are retained for audit trail only and must not be used as
Block-GTQ ablation evidence.

Valid reruns should use result tags that include `fixedhook`.

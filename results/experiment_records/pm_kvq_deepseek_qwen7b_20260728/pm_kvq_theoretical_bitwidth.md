# PM-KVQ Effective Theoretical Average Bitwidth

This note computes the PM-KVQ theoretical bitwidth used in the current
DeepSeek-R1-Distill-Qwen-7B reproduction snapshot.

## Model Geometry

| field | value |
|---|---:|
| layers | 28 |
| hidden size | 3584 |
| attention heads | 28 |
| KV heads | 4 |
| head dim | 128 |
| physical K width | 512 |
| physical V width | 512 |
| physical K+V width per token | 1024 |
| max length used for allocation | 32768 |

The matched-memory comparison uses the physical GQA KV width, not the model
hidden size. This follows the PM-KVQ Qwen2 fake-progressive runtime check:

```text
number_per_token = self.k_proj.out_features + self.v_proj.out_features
```

For this model, that is `512 + 512 = 1024` scalars per layer per token.

## Effective Mixed 2/4-Bit Allocation With Metadata

Current allocation:

| quantity | value |
|---|---:|
| 2-bit layers | 14 |
| 4-bit layers | 14 |
| 2-bit per layer memory at 32768 | 8 MiB |
| 4-bit per layer memory at 32768 | 16 MiB |
| total PM-KVQ budget | 336 MiB |
| full FP16 KV memory at 32768 | 1792 MiB |

The integer payload-only average bitwidth is:

```text
(14 * 2 + 14 * 4) / 28 = 3.0 bit/scalar
```

PM-KVQ uses per-group affine quantization with:

```text
group_size = 128
metadata per group = scale + zero = 16 bit + 16 bit = 32 bit
metadata overhead = 32 / 128 = 0.25 bit/scalar
```

Therefore the effective theoretical average bitwidth, including scale/zero
metadata, is:

```text
(14 * (2 + 0.25) + 14 * (4 + 0.25)) / 28 = 3.25 bit/scalar
```

Equivalently, the payload-only allocation gives:

```text
336 MiB / 1792 MiB * 16 = 3.0 bit/scalar
```

and adding metadata gives the effective compression ratio relative to FP16 KV:

```text
16 / 3.25 = 4.923x
```

## Progressive Sink/Window Accounting

The PM-KVQ fake-progressive configuration used in the diagnostic runs is:

| field | value |
|---|---:|
| sink tokens | 1 |
| sink token bits | 16 |
| window tokens | 128 |
| window token bits | 16 |
| initial KV bits | 16 |

In the Qwen2 implementation, the current 16-bit window is a residual modulo the
window size. For total KV length `L`, the protected 16-bit token count is:

```text
protected_tokens(L) = 1 + ((L - 1) mod 128)
```

after the first sink token exists. Including scale/zero metadata and ignoring
transient requantization states, the effective theoretical bitwidth is:

```text
effective_bits(L)
  = (protected_tokens(L) * 16.25 + (L - protected_tokens(L)) * 3.25) / L
```

Examples:

| KV length | protected 16-bit tokens | effective bit/scalar | compression vs FP16 |
|---:|---:|---:|---:|
| 2048 | 128 | 4.0625 | 3.938x |
| 4096 | 128 | 3.6563 | 4.376x |
| 8192 | 128 | 3.4531 | 4.633x |
| 16384 | 128 | 3.3516 | 4.774x |
| 32768 | 128 | 3.3008 | 4.847x |
| 32900 | 4 | 3.2516 | 4.921x |

Near 32768 total KV tokens, the exact value depends on prompt plus generated
length modulo 128. The theoretical range is approximately:

```text
3.2504 to 3.3008 bit/scalar
```

## Caveats

- PM-KVQ's fake backend stores fake-quantized/reconstructed tensors in the
  HuggingFace cache, so the quality path still occupies FP16 tensor storage on
  GPU.
- The values above include the main per-group scale/zero metadata term but
  still ignore lower-level tensor layout overhead and allocator fragmentation.
- PM-KVQ's current allocation chooses one shared layer bitwidth for K and V.

# PM-KVQ Theoretical Average Bitwidth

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

## Nominal Mixed 2/4-Bit Allocation

Current allocation:

| quantity | value |
|---|---:|
| 2-bit layers | 14 |
| 4-bit layers | 14 |
| 2-bit per layer memory at 32768 | 8 MiB |
| 4-bit per layer memory at 32768 | 16 MiB |
| total PM-KVQ budget | 336 MiB |
| full FP16 KV memory at 32768 | 1792 MiB |

Therefore the nominal average bitwidth is:

```text
(14 * 2 + 14 * 4) / 28 = 3.0 bit/scalar
```

Equivalently:

```text
336 MiB / 1792 MiB * 16 = 3.0 bit/scalar
```

So the nominal compression ratio relative to FP16 KV is:

```text
16 / 3.0 = 5.333x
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

after the first sink token exists. Ignoring quantizer metadata and transient
requantization states, the effective theoretical bitwidth is:

```text
effective_bits(L)
  = (protected_tokens(L) * 16 + (L - protected_tokens(L)) * 3.0) / L
```

Examples:

| KV length | protected 16-bit tokens | effective bit/scalar | compression vs FP16 |
|---:|---:|---:|---:|
| 2048 | 128 | 3.8125 | 4.197x |
| 4096 | 128 | 3.4063 | 4.697x |
| 8192 | 128 | 3.2031 | 4.995x |
| 16384 | 128 | 3.1016 | 5.159x |
| 32768 | 128 | 3.0508 | 5.245x |
| 32900 | 4 | 3.0016 | 5.331x |

Near 32768 total KV tokens, the exact value depends on prompt plus generated
length modulo 128. The theoretical range is approximately:

```text
3.0004 to 3.0508 bit/scalar
```

## Caveats

- PM-KVQ's fake backend stores fake-quantized/reconstructed tensors in the
  HuggingFace cache, so the quality path still occupies FP16 tensor storage on
  GPU.
- The values above are theoretical packed-cache bit accounting and ignore
  quantizer scale/zero-point metadata.
- PM-KVQ's current allocation chooses one shared layer bitwidth for K and V.

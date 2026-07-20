# Block-GTQ Llama-3.1-8B Reproduction

## Setting

- Model: Llama-3.1-8B-Instruct
- Benchmark: LongBench-EN
- Tasks: 8
- Samples per task: 50
- Maximum input: 8192
- Attention implementation: SDPA
- Evaluation path: unaccelerated quality simulation

## Results

| Method | Average |
|---|---:|
| FP16 | 55.54 |
| TQ-MSE K3V3 | 53.65 |
| Block-GTQ K3V3 | 54.01 |
| TQ-MSE K2V2 | 37.86 |
| Block-GTQ K2V2 | 50.34 |

## Main observation

At K2V2, Block-GTQ improves over uniform TQ-MSE by 12.48
LongBench points and preserves 90.64% of FP16 performance.

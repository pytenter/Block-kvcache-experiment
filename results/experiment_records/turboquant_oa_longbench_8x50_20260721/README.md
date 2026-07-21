# OA TurboQuant-MSE K3.5/V2 LongBench 8x50

Method: Artifact-recovered Outlier-Aware TurboQuant-MSE K3.5 / V2

Boundary: based on recovered/reported artifact specification; not an unambiguous official TurboQuant reproduction; pre-RoPE FP reconstruction simulation; no packed KV cache; no fused kernel; no real memory-reduction or speedup claim.

## Result
- Average: 53.21
- Total task runtime: 3852.5 sec
- Average task-summed runtime per sample: 9.6312 sec
- Judgement band: 局部收益未完全转移

## Scores
- qasper: 46.89 (qa_f1, n=50)
- hotpotqa: 38.16 (qa_f1, n=50)
- multifieldqa_en: 53.25 (qa_f1, n=50)
- 2wikimqa: 43.97 (qa_f1, n=50)
- gov_report: 33.59 (rouge_l, n=50)
- trec: 70.0 (classification, n=50)
- passage_retrieval_en: 76.0 (retrieval, n=50)
- lcc: 63.8 (code_sim, n=50)

## Key Comparisons
- vs FP16: -2.33
- vs Uniform TQ-MSE K3V3: -0.44
- vs Uniform TQ-MSE K2V2: 15.35
- vs Block-GTQ K3V3: -0.80
- vs AQUA-KV: -2.34

Per-sample predictions are not available because this runner saves task-level scores only.

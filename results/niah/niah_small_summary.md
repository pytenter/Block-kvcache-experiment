# NIAH Summary

Manifest SHA256: `43597d5a05f39fbdb6366a0641c29014b3d377a6dc35851e2a1ce603d1fe8cee`

## By Context
| Method | 4K | 8K | Overall |
|---|---|---|---|
| FP16 | 100.00 | 94.44 | 97.22 |
| Channel-GTQ | 94.44 | 91.67 | 93.06 |
| Block-GTQ | 97.22 | 91.67 | 94.44 |

## By Task
| Method | Single | Distractor | Multi | MultiKey | MultiValue | MultiQuery | Complex Avg |
|---|---|---|---|---|---|---|---|
| FP16 | 100.00 | 100.00 | NA | 100.00 | NA | 88.89 | 96.30 |
| Channel-GTQ | 100.00 | 100.00 | NA | 100.00 | NA | 72.22 | 90.74 |
| Block-GTQ | 100.00 | 100.00 | NA | 100.00 | NA | 77.78 | 92.59 |

## Block Minus Channel
| Task | 4K Delta | 8K Delta |
|---|---|---|
| single | +0.00 | +0.00 |
| distractor | +0.00 | +0.00 |
| multi | NA | NA |
| multikey | +0.00 | +0.00 |
| multivalue | NA | NA |
| multiquery | +11.11 | +0.00 |

## By Requested Needle Depth
| Method | 10% | 50% | 90% |
|---|---|---|---|
| FP16 | 100.00 | 91.67 | 100.00 |
| Channel-GTQ | 95.83 | 87.50 | 95.83 |
| Block-GTQ | 95.83 | 91.67 | 95.83 |

## Paired Block Minus Channel
| Scope | N | Mean Delta | 95% Bootstrap CI |
|---|---|---|---|
| all | 24 | +1.39 | [-5.56, +8.33] |
| complex | 18 | +1.85 | [-7.41, +12.96] |
| 4k | 12 | +2.78 | [-8.33, +16.67] |
| 8k | 12 | +0.00 | [-8.33, +8.33] |
| single | 6 | +0.00 | [+0.00, +0.00] |
| distractor | 6 | +0.00 | [+0.00, +0.00] |
| multi | 0 | NA | NA |
| multikey | 6 | +0.00 | [+0.00, +0.00] |
| multivalue | 0 | NA | NA |
| multiquery | 6 | +5.56 | [-22.22, +38.89] |


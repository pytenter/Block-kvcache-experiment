from __future__ import annotations

import argparse
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

METHOD_ORDER = ['fp16', 'k2v2_plain', 'k2v2_hadamard_only', 'k2v2_varn_only', 'k2v2_kvarn']
LABELS = {
    'fp16': 'FP16 baseline',
    'k2v2_plain': 'K2V2 plain RTN',
    'k2v2_hadamard_only': 'K2V2 Hadamard only',
    'k2v2_varn_only': 'K2V2 VarN only',
    'k2v2_kvarn': 'K2V2 KVarN',
}
PRIORITY_PAIRS = [
    ('k2v2_plain', 'k2v2_hadamard_only'),
    ('k2v2_plain', 'k2v2_varn_only'),
    ('k2v2_hadamard_only', 'k2v2_kvarn'),
    ('k2v2_varn_only', 'k2v2_kvarn'),
    ('k2v2_plain', 'k2v2_kvarn'),
    ('fp16', 'k2v2_kvarn'),
]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    xs = sorted(vals)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * pct / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return xs[lo]
    return xs[lo] * (hi - pos) + xs[hi] * (pos - lo)


def exact_mcnemar_p(b: int, c: int) -> float | None:
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    prob = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * prob)


def bootstrap_diff(a: list[bool], b: list[bool], reps: int = 2000) -> dict[str, float | None]:
    if not a or len(a) != len(b):
        return {'mean': None, 'low': None, 'high': None}
    import random
    rng = random.Random(20260727)
    n = len(a)
    diffs = []
    for _ in range(reps):
        s = 0
        for _ in range(n):
            i = rng.randrange(n)
            s += int(b[i]) - int(a[i])
        diffs.append(s / n)
    diffs.sort()
    return {'mean': (sum(b) - sum(a)) / n, 'low': diffs[int(0.025 * reps)], 'high': diffs[int(0.975 * reps)]}


def summarize_rows(summary: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r.get('success')]
    gen = [int(r.get('generated_tokens') or 0) for r in ok]
    elapsed = float(summary.get('elapsed_seconds') or 0.0)
    finish_counts: dict[str, int] = {}
    for r in ok:
        finish_counts[str(r.get('finish_reason'))] = finish_counts.get(str(r.get('finish_reason')), 0) + 1
    total = len(rows)
    correct = sum(1 for r in ok if r.get('correct'))
    return {
        'method': summary.get('method'),
        'label': LABELS.get(summary.get('method'), summary.get('method')),
        'samples_output': summary.get('samples_output'),
        'success_count': len(ok),
        'failure_count': total - len(ok),
        'correct_count': correct,
        'total_count': total,
        'accuracy': correct / total if total else None,
        'runtime_seconds': elapsed,
        'total_generated_tokens': sum(gen),
        'tokens_per_second': sum(gen) / elapsed if elapsed > 0 else None,
        'mean_generated_tokens': statistics.mean(gen) if gen else None,
        'std_generated_tokens': statistics.pstdev(gen) if len(gen) > 1 else (0.0 if gen else None),
        'median_generated_tokens': statistics.median(gen) if gen else None,
        'min_generated_tokens': min(gen) if gen else None,
        'max_generated_tokens': max(gen) if gen else None,
        'p90_generated_tokens': percentile(gen, 90),
        'p95_generated_tokens': percentile(gen, 95),
        'finish_reason_counts': finish_counts,
        'contains_think_open_count': sum(1 for r in ok if '<think>' in (r.get('raw_prediction') or '')),
        'contains_think_close_count': sum(1 for r in ok if '</think>' in (r.get('raw_prediction') or '')),
        'contains_boxed_count': sum(1 for r in ok if '\\boxed{' in (r.get('raw_prediction') or '')),
        'dataset_indices': [r.get('dataset_index') for r in rows],
        'prompt_hashes': sorted({r.get('prompt_sha256') for r in rows}),
        'generation_parameters': summary.get('generation_parameters'),
        'cache_dtype': summary.get('cache_dtype'),
        'hadamard_enabled': summary.get('hadamard_enabled'),
        'varn_enabled': summary.get('varn_enabled'),
        'effective_sinkhorn_iters': summary.get('effective_sinkhorn_iters'),
        'key_bits': summary.get('key_bits'),
        'value_bits': summary.get('value_bits'),
        'group_size': summary.get('group_size'),
        'tile_bytes': summary.get('tile_bytes'),
        'logical_tile_bytes': summary.get('logical_tile_bytes'),
        'physical_bits_per_element': summary.get('physical_bits_per_element'),
        'logical_bits_per_element': summary.get('logical_bits_per_element'),
        'theoretical_body_bits_per_element': summary.get('theoretical_body_bits_per_element'),
        'metadata_bits_per_element': summary.get('metadata_bits_per_element'),
        'debug_stats': summary.get('debug_stats'),
    }


def pairwise(rows_by_method: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    maps = {m: {r['dataset_index']: r for r in rows} for m, rows in rows_by_method.items()}
    out = {}
    for a, b in PRIORITY_PAIRS:
        if a not in maps or b not in maps:
            continue
        common = sorted(set(maps[a]) & set(maps[b]))
        ac = [bool(maps[a][i].get('correct')) for i in common]
        bc = [bool(maps[b][i].get('correct')) for i in common]
        a_only = sum(1 for x, y in zip(ac, bc) if x and not y)
        b_only = sum(1 for x, y in zip(ac, bc) if (not x) and y)
        out[f'{a}_vs_{b}'] = {
            'method_a': a,
            'method_b': b,
            'n_common': len(common),
            'both_correct': sum(1 for x, y in zip(ac, bc) if x and y),
            'both_wrong': sum(1 for x, y in zip(ac, bc) if not x and not y),
            'method_a_only': a_only,
            'method_b_only': b_only,
            'accuracy_diff_b_minus_a': (sum(bc) - sum(ac)) / len(common) if common else None,
            'bootstrap_95_ci_b_minus_a': bootstrap_diff(ac, bc) if common else None,
            'exact_mcnemar_p_value': exact_mcnemar_p(a_only, b_only),
        }
    return out


def validate_fairness(methods: dict[str, dict[str, Any]], rows_by_method: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    base = rows_by_method.get('fp16') or next(iter(rows_by_method.values()), [])
    base_idx = [r.get('dataset_index') for r in base]
    base_prompt = {r.get('dataset_index'): r.get('prompt_sha256') for r in base}
    base_params = next(iter(methods.values())).get('generation_parameters') if methods else None
    out = {}
    for m, rows in rows_by_method.items():
        idx = [r.get('dataset_index') for r in rows]
        prompt = {r.get('dataset_index'): r.get('prompt_sha256') for r in rows}
        out[m] = {
            'count': len(idx),
            'unique_count': len(set(idx)),
            'same_order_as_fp16': idx == base_idx,
            'same_prompts_as_fp16': all(prompt.get(i) == base_prompt.get(i) for i in set(idx) & set(base_prompt)),
            'same_generation_params_as_first_method': methods[m].get('generation_parameters') == base_params,
            'missing_from_0_to_499': sorted(set(range(500)) - set(idx)) if len(idx) >= 400 else [],
            'duplicates': sorted({x for x in idx if idx.count(x) > 1}),
        }
    return out


def effects(methods: dict[str, dict[str, Any]]) -> dict[str, float | None]:
    acc = {m: rec.get('accuracy') for m, rec in methods.items()}
    def sub(x, y):
        return None if acc.get(x) is None or acc.get(y) is None else acc[x] - acc[y]
    plain = acc.get('k2v2_plain')
    h = acc.get('k2v2_hadamard_only')
    v = acc.get('k2v2_varn_only')
    kv = acc.get('k2v2_kvarn')
    interaction = None if None in (plain, h, v, kv) else kv - h - v + plain
    return {
        'delta_H': sub('k2v2_hadamard_only', 'k2v2_plain'),
        'delta_V': sub('k2v2_varn_only', 'k2v2_plain'),
        'delta_V_given_H': sub('k2v2_kvarn', 'k2v2_hadamard_only'),
        'delta_H_given_V': sub('k2v2_kvarn', 'k2v2_varn_only'),
        'delta_interaction': interaction,
    }


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = ['# KVarN Hadamard / VarN MATH-500 Ablation', '', f"Generated UTC: {payload['generated_utc']}", '']
    lines += ['## One-page Conclusion', '']
    if len(payload['methods']) == 5 and all(v.get('total_count') == 500 for v in payload['methods'].values()):
        lines.append('- Full 500-row ablation completed for all five methods.')
    else:
        lines.append('- Full 500-row ablation is incomplete; treat current numbers as stage results only.')
    for m in METHOD_ORDER:
        rec = payload['methods'].get(m)
        if rec:
            lines.append(f"- {LABELS[m]}: {rec['correct_count']}/{rec['total_count']} = {rec['accuracy']:.4f}, mean generated tokens {rec['mean_generated_tokens']:.1f}, tokens/s {rec['tokens_per_second']:.2f}.")
    e = payload['effects']
    lines.append(f"- Effects: delta_H={e.get('delta_H')}, delta_V={e.get('delta_V')}, delta_V|H={e.get('delta_V_given_H')}, delta_H|V={e.get('delta_H_given_V')}, interaction={e.get('delta_interaction')}.")
    lines += ['', '## Method Table', '', '| method | H | VarN | iters | accuracy | length stops | bits physical | tile bytes |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in METHOD_ORDER:
        rec = payload['methods'].get(m)
        if not rec:
            continue
        lines.append(f"| {m} | {rec.get('hadamard_enabled')} | {rec.get('varn_enabled')} | {rec.get('effective_sinkhorn_iters')} | {rec.get('accuracy'):.4f} | {rec.get('finish_reason_counts', {}).get('length', 0)} | {rec.get('physical_bits_per_element')} | {rec.get('tile_bytes')} |")
    lines += ['', '## Pairwise Priority Comparisons', '']
    for k, rec in payload['pairwise'].items():
        lines.append(f"- {k}: diff_b_minus_a={rec['accuracy_diff_b_minus_a']}, CI={rec['bootstrap_95_ci_b_minus_a']}, McNemar p={rec['exact_mcnemar_p_value']}")
    lines += ['', '## Fairness Checks', '']
    for m, rec in payload['fairness'].items():
        lines.append(f"- {m}: same_order={rec['same_order_as_fp16']}, same_prompt={rec['same_prompts_as_fp16']}, same_generation_params={rec['same_generation_params_as_first_method']}, duplicates={len(rec['duplicates'])}")
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', type=Path, default=Path('/data/zypan/kvarn-repro/results/math500_ablation_h_varn_8192'))
    ap.add_argument('--report', type=Path, default=Path('/data/zypan/kvarn-repro/reports/kvarn_h_varn_ablation_math500.md'))
    args = ap.parse_args()
    methods = {}
    rows_by_method = {}
    for m in METHOD_ORDER:
        summary_path = args.results_dir / f'{m}.json'
        samples_path = args.results_dir / f'{m}_samples.jsonl'
        if not summary_path.exists() or not samples_path.exists():
            continue
        summ = load_json(summary_path)
        rows = load_jsonl(samples_path)
        rows_by_method[m] = rows
        methods[m] = summarize_rows(summ, rows)
    payload = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'methods': methods,
        'pairwise': pairwise(rows_by_method),
        'effects': effects(methods),
        'fairness': validate_fairness(methods, rows_by_method) if rows_by_method else {},
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / 'summary.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    (args.results_dir / 'pairwise_contingency.json').write_text(json.dumps(payload['pairwise'], indent=2, ensure_ascii=False) + '\n')
    (args.results_dir / 'token_statistics.json').write_text(json.dumps({m: {'total_generated_tokens': r['total_generated_tokens'], 'mean_generated_tokens': r['mean_generated_tokens'], 'std_generated_tokens': r['std_generated_tokens'], 'finish_reason_counts': r['finish_reason_counts'], 'tokens_per_second': r['tokens_per_second']} for m, r in methods.items()}, indent=2, ensure_ascii=False) + '\n')
    write_report(args.report, payload)
    print(json.dumps({'methods': list(methods), 'report': str(args.report)}, indent=2))


if __name__ == '__main__':
    main()

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

METHOD_ORDER = ["fp16", "k2v2_plain", "k2v2_hadamard_only", "k2v2_varn_only", "k2v2_kvarn"]
LABELS = {
    "fp16": "FP16",
    "k2v2_plain": "K2V2 plain",
    "k2v2_hadamard_only": "Hadamard only",
    "k2v2_varn_only": "VarN only",
    "k2v2_kvarn": "KVarN",
}
PAIR_METHODS = ["k2v2_plain", "k2v2_hadamard_only", "k2v2_varn_only", "fp16"]
BUCKETS = [(0, 4095), (4096, 8191), (8192, 16383), (16384, 24575), (24576, 32768)]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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


def bootstrap_diff(a: list[bool], b: list[bool], reps: int = 10000) -> dict[str, float | None]:
    if not a or len(a) != len(b):
        return {"mean": None, "low": None, "high": None}
    rng = random.Random(20260728)
    n = len(a)
    diffs = []
    for _ in range(reps):
        s = 0
        for _ in range(n):
            i = rng.randrange(n)
            s += int(b[i]) - int(a[i])
        diffs.append(100.0 * s / n)
    diffs.sort()
    return {
        "mean": 100.0 * (sum(b) - sum(a)) / n,
        "low": diffs[int(0.025 * reps)],
        "high": diffs[int(0.975 * reps)],
    }


def summarize_rows(summary: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    gen = [int(r.get("generated_tokens") or 0) for r in rows if r.get("success")]
    wall = [float(r.get("wall_time_seconds") or 0) for r in rows if r.get("success") and r.get("wall_time_seconds")]
    tps = [float(r.get("tokens_per_second") or 0) for r in rows if r.get("success") and r.get("tokens_per_second")]
    total = len(rows)
    correct = sum(1 for r in rows if r.get("is_correct") or r.get("correct"))
    finish_counts: dict[str, int] = {}
    terminal_counts: dict[str, int] = {}
    for r in rows:
        finish_counts[str(r.get("finish_reason"))] = finish_counts.get(str(r.get("finish_reason")), 0) + 1
        terminal_counts[str(r.get("terminal_status"))] = terminal_counts.get(str(r.get("terminal_status")), 0) + 1
    return {
        "benchmark": summary.get("benchmark"),
        "method": summary.get("method"),
        "seed": summary.get("seed"),
        "total": total,
        "success_count": sum(1 for r in rows if r.get("success")),
        "error_count": sum(1 for r in rows if r.get("terminal_status") == "error"),
        "parse_failure_count": sum(1 for r in rows if r.get("terminal_status") == "parse_failure"),
        "correct_count": correct,
        "accuracy": correct / total if total else None,
        "stop_count": sum(1 for r in rows if r.get("finish_reason") == "stop"),
        "length_count": sum(1 for r in rows if r.get("finish_reason") == "length"),
        "length_and_wrong": sum(1 for r in rows if r.get("finish_reason") == "length" and not (r.get("is_correct") or r.get("correct"))),
        "length_and_correct": sum(1 for r in rows if r.get("finish_reason") == "length" and (r.get("is_correct") or r.get("correct"))),
        "stop_and_wrong": sum(1 for r in rows if r.get("finish_reason") == "stop" and not (r.get("is_correct") or r.get("correct"))),
        "stop_and_correct": sum(1 for r in rows if r.get("finish_reason") == "stop" and (r.get("is_correct") or r.get("correct"))),
        "mean_generated_tokens": statistics.mean(gen) if gen else None,
        "median_generated_tokens": statistics.median(gen) if gen else None,
        "p90_generated_tokens": percentile(gen, 90),
        "p95_generated_tokens": percentile(gen, 95),
        "p99_generated_tokens": percentile(gen, 99),
        "max_generated_tokens": max(gen) if gen else None,
        "mean_wall_time_seconds": statistics.mean(wall) if wall else None,
        "mean_tokens_per_second": statistics.mean(tps) if tps else None,
        "total_generated_tokens": sum(gen),
        "finish_reason_counts": finish_counts,
        "terminal_status_counts": terminal_counts,
        "generation_parameters": summary.get("generation_parameters"),
        "method_config": {
            k: summary.get(k) for k in [
                "cache_dtype", "torch_dtype", "attention_backend", "key_bits", "value_bits",
                "block_size", "group_size", "metadata_scale_dtype", "metadata_zero_point_dtype",
                "metadata_format", "hadamard_enabled", "varn_enabled", "effective_sinkhorn_iters",
                "physical_bits_per_element", "logical_bits_per_element", "k_quant_granularity",
                "v_quant_granularity",
            ]
        },
    }


def seed_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    acc = [r["accuracy"] for r in records if r.get("accuracy") is not None]
    return {
        "seeds": [r["seed"] for r in records],
        "mean_accuracy": statistics.mean(acc) if acc else None,
        "std_accuracy": statistics.pstdev(acc) if len(acc) > 1 else (0.0 if acc else None),
        "min_accuracy": min(acc) if acc else None,
        "max_accuracy": max(acc) if acc else None,
        "correct_counts": [r["correct_count"] for r in records],
        "totals": [r["total"] for r in records],
    }


def pairwise(rows_by_key: dict[tuple[str, str, int], list[dict[str, Any]]]) -> dict[str, Any]:
    out = {}
    for (bench, _, seed), kvarn_rows in sorted(rows_by_key.items()):
        if _ != "k2v2_kvarn":
            continue
        kvarn = {r["sample_id"]: r for r in kvarn_rows}
        for other in PAIR_METHODS:
            other_rows = rows_by_key.get((bench, other, seed), [])
            omap = {r["sample_id"]: r for r in other_rows}
            common = sorted(set(kvarn) & set(omap))
            kc = [bool(kvarn[s].get("is_correct") or kvarn[s].get("correct")) for s in common]
            oc = [bool(omap[s].get("is_correct") or omap[s].get("correct")) for s in common]
            k_only = sum(1 for k, o in zip(kc, oc) if k and not o)
            o_only = sum(1 for k, o in zip(kc, oc) if (not k) and o)
            key = f"{bench}_seed{seed}_kvarn_vs_{other}"
            out[key] = {
                "benchmark": bench,
                "seed": seed,
                "method_a": "k2v2_kvarn",
                "method_b": other,
                "n_common": len(common),
                "both_correct": sum(1 for k, o in zip(kc, oc) if k and o),
                "both_wrong": sum(1 for k, o in zip(kc, oc) if not k and not o),
                "A_correct_B_wrong": k_only,
                "A_wrong_B_correct": o_only,
                "net_correct_difference": k_only - o_only,
                "accuracy_diff_A_minus_B_percentage_points": 100.0 * (sum(kc) - sum(oc)) / len(common) if common else None,
                "mcnemar_exact_p": exact_mcnemar_p(k_only, o_only),
                "paired_bootstrap_95_ci_percentage_points": bootstrap_diff(oc, kc),
            }
    return out


def length_bucket(rows_by_key: dict[tuple[str, str, int], list[dict[str, Any]]]) -> dict[str, Any]:
    out = {}
    for bench in sorted({k[0] for k in rows_by_key}):
        for seed in sorted({k[2] for k in rows_by_key if k[0] == bench}):
            fp16 = {r["sample_id"]: int(r.get("generated_tokens") or 0) for r in rows_by_key.get((bench, "fp16", seed), [])}
            for lo, hi in BUCKETS:
                sample_ids = [sid for sid, n in fp16.items() if lo <= n <= hi]
                rec = {"benchmark": bench, "seed": seed, "bucket": f"{lo}-{hi}", "sample_count": len(sample_ids)}
                for method in METHOD_ORDER:
                    rows = {r["sample_id"]: r for r in rows_by_key.get((bench, method, seed), [])}
                    vals = [bool(rows[s].get("is_correct") or rows[s].get("correct")) for s in sample_ids if s in rows]
                    rec[f"{method}_accuracy"] = sum(vals) / len(vals) if vals else None
                if rec.get("k2v2_kvarn_accuracy") is not None and rec.get("k2v2_plain_accuracy") is not None:
                    rec["kvarn_minus_plain_accuracy"] = rec["k2v2_kvarn_accuracy"] - rec["k2v2_plain_accuracy"]
                out[f"{bench}_seed{seed}_{lo}_{hi}"] = rec
    return out


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# KVarN Hadamard / VarN AIME24+AIME25 Ablation",
        "",
        f"Generated UTC: {payload['generated_utc']}",
        "",
        "## One-page Conclusion",
        "",
        "- This report is data-driven; small AIME differences of 1-2 problems are not treated as significant improvements.",
    ]
    if "halfday" in str(path):
        lines.append("- This is a fixed 10+10 question validation subset with seed 42. It is not the complete AIME24/AIME25 evaluation.")
    for bench in ["aime24", "aime25", "combined"]:
        group = payload.get(f"{bench}_by_method", {})
        if not group:
            continue
        lines += ["", f"## {bench.upper()} Three-seed Summary", "", "| method | mean acc | std | min | max | correct counts |", "|---|---:|---:|---:|---:|---|"]
        for method in METHOD_ORDER:
            rec = group.get(method)
            if not rec:
                continue
            lines.append(f"| {LABELS[method]} | {rec['mean_accuracy']:.4f} | {rec['std_accuracy']:.4f} | {rec['min_accuracy']:.4f} | {rec['max_accuracy']:.4f} | {rec['correct_counts']} |")
    lines += ["", "## Per-run Metrics", "", "| benchmark | seed | method | correct/total | acc | stop | length | error | parse_failure | mean tok | p95 tok | tok/s |", "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for rec in payload["runs"]:
        lines.append(f"| {rec['benchmark']} | {rec['seed']} | {LABELS[rec['method']]} | {rec['correct_count']}/{rec['total']} | {rec['accuracy']:.4f} | {rec['stop_count']} | {rec['length_count']} | {rec['error_count']} | {rec['parse_failure_count']} | {rec['mean_generated_tokens'] or 0:.1f} | {rec['p95_generated_tokens'] or 0:.1f} | {rec['mean_tokens_per_second'] or 0:.2f} |")
    lines += ["", "## Pairwise KVarN Comparisons", ""]
    for key, rec in payload["pairwise"].items():
        lines.append(f"- {key}: both_correct={rec['both_correct']}, both_wrong={rec['both_wrong']}, KVarN_only={rec['A_correct_B_wrong']}, other_only={rec['A_wrong_B_correct']}, diff={rec['accuracy_diff_A_minus_B_percentage_points']}, CI={rec['paired_bootstrap_95_ci_percentage_points']}, McNemar p={rec['mcnemar_exact_p']}")
    lines += ["", "## Length Buckets", "", "Buckets use the corresponding seed's FP16 generated-token count.", ""]
    for key, rec in payload["length_buckets"].items():
        lines.append(f"- {key}: n={rec['sample_count']}, fp16={rec.get('fp16_accuracy')}, plain={rec.get('k2v2_plain_accuracy')}, kvarn={rec.get('k2v2_kvarn_accuracy')}, kvarn-plain={rec.get('kvarn_minus_plain_accuracy')}")
    lines += ["", "## Method Configuration", ""]
    configs = payload.get("method_configs", {})
    for method in METHOD_ORDER:
        if method in configs:
            lines.append(f"- {method}: `{json.dumps(configs[method], ensure_ascii=False)}`")
    lines += ["", "## Limitations", "", "- AIME has only 30 questions per year; report correct counts alongside percentages.", "- Any conclusion about long-generation robustness should be checked against length buckets and paired comparisons, not only aggregate accuracy."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("/data/zypan/kvarn-repro/results/aime_kvarn_ablation"))
    ap.add_argument("--report", type=Path, default=Path("/data/zypan/kvarn-repro/reports/kvarn_h_varn_ablation_aime24_aime25_32768.md"))
    args = ap.parse_args()
    runs = []
    rows_by_key: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for bench in ["aime24", "aime25"]:
        for method in METHOD_ORDER:
            for path in sorted(args.results_dir.glob(f"{bench}_{method}_seed*.json")):
                summary = load_json(path)
                seed = int(summary["seed"])
                samples = load_jsonl(args.results_dir / f"{bench}_{method}_seed{seed}.jsonl")
                rows_by_key[(bench, method, seed)] = samples
                runs.append(summarize_rows(summary, samples))
    by_bench_method: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for rec in runs:
        by_bench_method[rec["benchmark"]][rec["method"]].append(rec)
    payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "runs": runs,
        "pairwise": pairwise(rows_by_key),
        "length_buckets": length_bucket(rows_by_key),
        "method_configs": {},
    }
    for bench, methods in by_bench_method.items():
        payload[f"{bench}_by_method"] = {m: seed_stats(rs) for m, rs in methods.items()}
    combined_by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for method in METHOD_ORDER:
        for seed in sorted({r["seed"] for r in runs if r["method"] == method}):
            relevant = [r for r in runs if r["method"] == method and r["seed"] == seed]
            if not relevant:
                continue
            total = sum(r["total"] for r in relevant)
            correct = sum(r["correct_count"] for r in relevant)
            combined_by_method[method].append({"seed": seed, "accuracy": correct / total if total else None, "correct_count": correct, "total": total})
    payload["combined_by_method"] = {m: seed_stats(rs) for m, rs in combined_by_method.items()}
    for rec in runs:
        payload["method_configs"].setdefault(rec["method"], rec["method_config"])
    args.results_dir.mkdir(parents=True, exist_ok=True)
    for bench in ["aime24", "aime25"]:
        sub = {
            "runs": [r for r in runs if r["benchmark"] == bench],
            "by_method": payload.get(f"{bench}_by_method", {}),
        }
        (args.results_dir / f"{bench}_summary.json").write_text(json.dumps(sub, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.results_dir / "aime24_aime25_combined_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_report(args.report, payload)
    print(json.dumps({"runs": len(runs), "report": str(args.report)}, indent=2))


if __name__ == "__main__":
    main()

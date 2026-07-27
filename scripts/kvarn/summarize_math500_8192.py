from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path("/data/zypan/kvarn-repro")
METHOD_ORDER = ["baseline", "k4v2", "k2v2_fp16meta", "k2v2_fp8meta"]
METHOD_LABELS = {
    "baseline": "FP16 baseline",
    "k4v2": "KVarN K4V2",
    "k2v2_fp16meta": "KVarN K2V2 FP16meta",
    "k2v2_fp8meta": "KVarN K2V2 FP8meta candidate",
}
BITWIDTHS = {
    "baseline": {"theoretical_bits_per_element": 16.0, "physical_bits_per_element": 16.0, "compression_vs_fp16": 1.0},
    "k4v2": {"theoretical_bits_per_element": 3.375, "physical_bits_per_element": 3.375, "compression_vs_fp16": 16.0 / 3.375},
    "k2v2_fp16meta": {"theoretical_bits_per_element": 2.375, "physical_bits_per_element": 2.375, "compression_vs_fp16": 16.0 / 2.375, "tile_bytes": 9728},
    "k2v2_fp8meta": {"theoretical_bits_per_element": 2.25, "physical_bits_per_element": 2.25, "compression_vs_fp16": 16.0 / 2.25, "metadata_status": "PAPER_FP8_FORMAT_UNCONFIRMED:e4m3fn_uint8_candidate"},
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_out(args: list[str], cwd: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(cwd), *args], text=True).strip()
    except Exception:
        return None


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * pct / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return xs[lo]
    return xs[lo] * (hi - pos) + xs[hi] * (pos - lo)


def wilson(correct: int, total: int, z: float = 1.959963984540054) -> dict[str, float | None]:
    if total == 0:
        return {"low": None, "high": None}
    phat = correct / total
    denom = 1 + z * z / total
    center = (phat + z * z / (2 * total)) / denom
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * total)) / total) / denom
    return {"low": center - margin, "high": center + margin}


def exact_mcnemar_p(b: int, c: int) -> float | None:
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    prob = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * prob)


def summarize_method(summary: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    successes = [r for r in rows if r.get("success")]
    total = len(rows)
    correct = sum(1 for r in successes if r.get("correct"))
    gen = [int(r.get("generated_tokens") or 0) for r in successes]
    runtimes = [float(r["runtime_seconds"]) for r in successes if r.get("runtime_seconds") is not None]
    elapsed = float(summary.get("elapsed_seconds") or 0.0)
    finish_counts: dict[str, int] = {}
    stop_reason_counts: dict[str, int] = {}
    for r in successes:
        finish_counts[str(r.get("finish_reason"))] = finish_counts.get(str(r.get("finish_reason")), 0) + 1
        stop_reason_counts[str(r.get("stop_reason"))] = stop_reason_counts.get(str(r.get("stop_reason")), 0) + 1
    total_gen = sum(gen)
    return {
        "method": summary.get("method"),
        "label": METHOD_LABELS.get(summary.get("method"), summary.get("method")),
        "result_file": summary.get("samples_output"),
        "success_count": len(successes),
        "failure_count": total - len(successes),
        "correct_count": correct,
        "total_count": total,
        "accuracy": correct / total if total else None,
        "wilson_95_ci": wilson(correct, total),
        "runtime_seconds": elapsed,
        "runtime_per_sample_seconds": elapsed / total if total else None,
        "total_generated_tokens": total_gen,
        "mean_generated_tokens": statistics.mean(gen) if gen else None,
        "std_generated_tokens": statistics.pstdev(gen) if len(gen) > 1 else 0.0 if gen else None,
        "median_generated_tokens": statistics.median(gen) if gen else None,
        "min_generated_tokens": min(gen) if gen else None,
        "max_generated_tokens": max(gen) if gen else None,
        "p90_generated_tokens": percentile(gen, 90),
        "p95_generated_tokens": percentile(gen, 95),
        "finish_reason_counts": finish_counts,
        "finish_reason_stop_count": finish_counts.get("stop", 0),
        "finish_reason_length_count": finish_counts.get("length", 0),
        "stop_reason_counts": stop_reason_counts,
        "contains_think_open_count": sum(1 for r in successes if r.get("contains_think_open") or "<think>" in (r.get("raw_prediction") or "")),
        "contains_think_close_count": sum(1 for r in successes if r.get("contains_think_close") or "</think>" in (r.get("raw_prediction") or "")),
        "contains_boxed_count": sum(1 for r in successes if r.get("contains_boxed") or "\\\\boxed{" in (r.get("raw_prediction") or "")),
        "tokens_per_second": total_gen / elapsed if elapsed > 0 else None,
        "mean_recorded_runtime_seconds": statistics.mean(runtimes) if runtimes else None,
        "prompt_sha256_set_size": len({r.get("prompt_sha256") for r in rows}),
        "dataset_indices": [r.get("dataset_index") for r in rows],
        "generation_parameters": summary.get("generation_parameters"),
        "cache_dtype": summary.get("cache_dtype"),
        "metadata_format": summary.get("metadata_format"),
        "debug_stats": summary.get("debug_stats"),
        "bitwidth": BITWIDTHS.get(summary.get("method"), {}),
    }


def pairwise(rows_by_method: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    row_maps = {m: {r["dataset_index"]: r for r in rows} for m, rows in rows_by_method.items()}
    for i, a in enumerate(METHOD_ORDER):
        for b in METHOD_ORDER[i + 1:]:
            if a not in row_maps or b not in row_maps:
                continue
            common = sorted(set(row_maps[a]) & set(row_maps[b]))
            both_correct = both_wrong = a_only = b_only = 0
            raw_match = extracted_match = 0
            for idx in common:
                ra = row_maps[a][idx]
                rb = row_maps[b][idx]
                ca = bool(ra.get("correct"))
                cb = bool(rb.get("correct"))
                both_correct += int(ca and cb)
                both_wrong += int((not ca) and (not cb))
                a_only += int(ca and not cb)
                b_only += int((not ca) and cb)
                raw_match += int((ra.get("raw_prediction") or "") == (rb.get("raw_prediction") or ""))
                extracted_match += int((ra.get("extracted_answer") or "") == (rb.get("extracted_answer") or ""))
            key = f"{a}_vs_{b}"
            out[key] = {
                "method_a": a,
                "method_b": b,
                "n_common": len(common),
                "both_correct": both_correct,
                "both_wrong": both_wrong,
                "method_a_correct_method_b_wrong": a_only,
                "method_a_wrong_method_b_correct": b_only,
                "correctness_agreement": (both_correct + both_wrong) / len(common) if common else None,
                "raw_output_exact_match": raw_match,
                "raw_output_exact_match_rate": raw_match / len(common) if common else None,
                "extracted_answer_exact_match": extracted_match,
                "extracted_answer_exact_match_rate": extracted_match / len(common) if common else None,
                "exact_mcnemar_p_value": exact_mcnemar_p(a_only, b_only),
            }
    return out


def validate_alignment(rows_by_method: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    baseline = rows_by_method.get("baseline", [])
    base_indices = [r.get("dataset_index") for r in baseline]
    base_prompts = {r.get("dataset_index"): r.get("prompt_sha256") for r in baseline}
    result: dict[str, Any] = {}
    for method, rows in rows_by_method.items():
        indices = [r.get("dataset_index") for r in rows]
        prompts = {r.get("dataset_index"): r.get("prompt_sha256") for r in rows}
        result[method] = {
            "count": len(indices),
            "unique_count": len(set(indices)),
            "min_index": min(indices) if indices else None,
            "max_index": max(indices) if indices else None,
            "missing_indices": sorted(set(range(500 if len(indices) > 20 else 20)) - set(indices)),
            "duplicate_indices": sorted({idx for idx in indices if indices.count(idx) > 1}),
            "same_order_as_baseline": indices == base_indices if baseline else None,
            "same_prompts_as_baseline": all(prompts.get(i) == base_prompts.get(i) for i in set(indices) & set(base_indices)) if baseline else None,
        }
    return result


def write_report(path: Path, payload: dict[str, Any], mode: str) -> None:
    methods = payload["methods"]
    pair = payload["pairwise_contingency"]
    lines = []
    lines.append("# KVarN MATH-500 8192-token Full Report" if mode == "full" else "# KVarN MATH-500 8192-token Smoke Report")
    lines.append("")
    lines.append(f"Generated UTC: {payload['generated_utc']}")
    lines.append("")
    lines.append("## Protocol")
    lines.append("")
    gp = payload["protocol_manifest"]["generation_parameters"]
    lines.append(f"- max_tokens: `{gp.get('max_tokens')}`")
    lines.append(f"- max_model_len: `{gp.get('max_model_len')}`")
    lines.append(f"- temperature/top_p/top_k: `{gp.get('temperature')}` / `{gp.get('top_p')}` / `{gp.get('top_k')}`")
    lines.append(f"- seed: `{gp.get('seed')}`")
    lines.append("- thinking mode: enabled via `apply_chat_template(..., enable_thinking=True)`")
    lines.append("- FP8 metadata: `PAPER_FP8_FORMAT_UNCONFIRMED:e4m3fn_uint8_candidate`")
    lines.append("")
    lines.append("## Method Results")
    lines.append("")
    lines.append("| Method | Correct | Accuracy | Wilson 95% CI | Runtime s | Failures | Total gen tokens | Mean gen | P95 gen | stop | length | think close | boxed | tokens/s |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in METHOD_ORDER:
        x = methods[m]
        ci = x["wilson_95_ci"]
        lines.append(
            f"| {METHOD_LABELS[m]} | {x['correct_count']}/{x['total_count']} | {x['accuracy']:.4f} | "
            f"[{ci['low']:.4f}, {ci['high']:.4f}] | {x['runtime_seconds']:.1f} | {x['failure_count']} | "
            f"{x['total_generated_tokens']} | {x['mean_generated_tokens']:.1f} | {x['p95_generated_tokens']:.1f} | "
            f"{x['finish_reason_stop_count']} | {x['finish_reason_length_count']} | {x['contains_think_close_count']} | "
            f"{x['contains_boxed_count']} | {x['tokens_per_second']:.3f} |"
        )
    lines.append("")
    lines.append("## Relative To FP16")
    lines.append("")
    lines.append("| Method | Accuracy diff | Compression | Runtime ratio | tokens/s ratio | Mean gen length diff |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    base = methods["baseline"]
    for m in METHOD_ORDER[1:]:
        x = methods[m]
        rel = payload["relative_to_fp16"][m]
        lines.append(
            f"| {METHOD_LABELS[m]} | {rel['accuracy_diff']:.4f} | {rel['compression_vs_fp16']:.3f}x | "
            f"{rel['runtime_ratio']:.3f} | {rel['tokens_per_second_ratio']:.3f} | {rel['mean_generated_tokens_diff']:.1f} |"
        )
    lines.append("")
    lines.append("## Bitwidth")
    lines.append("")
    lines.append("| Method | Theoretical bits/element | Physical bits/element | Notes |")
    lines.append("|---|---:|---:|---|")
    for m in METHOD_ORDER:
        bw = BITWIDTHS[m]
        note = ""
        if m == "k2v2_fp16meta":
            note = "tile_bytes=9728"
        elif m == "k2v2_fp8meta":
            note = "PAPER_FP8_FORMAT_UNCONFIRMED"
        lines.append(f"| {METHOD_LABELS[m]} | {bw['theoretical_bits_per_element']:.3f} | {bw['physical_bits_per_element']:.3f} | {note} |")
    lines.append("")
    lines.append("## Pairwise")
    lines.append("")
    lines.append("| Pair | both correct | both wrong | A only | B only | Agreement | Raw exact | Extracted exact | McNemar p |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, x in pair.items():
        p = x["exact_mcnemar_p_value"]
        p_s = "null" if p is None else f"{p:.6g}"
        lines.append(
            f"| {key} | {x['both_correct']} | {x['both_wrong']} | "
            f"{x['method_a_correct_method_b_wrong']} | {x['method_a_wrong_method_b_correct']} | "
            f"{x['correctness_agreement']:.4f} | {x['raw_output_exact_match']} | "
            f"{x['extracted_answer_exact_match']} | {p_s} |"
        )
    lines.append("")
    lines.append("## Boundaries")
    lines.append("")
    lines.append("The old 512-token run is an engineering path acceptance run, not a valid task-quality run. This 8192-token run is a single-seed full run; it is not Avg@3. Paper-level Avg@3 requires three confirmed independent seeds. FP8 metadata remains a candidate implementation.")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")



def load_method_outputs(results_dir: Path, method: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    direct_summary = results_dir / f"{method}.json"
    direct_rows = results_dir / f"{method}_samples.jsonl"
    if direct_summary.exists() and direct_rows.exists():
        return load_json(direct_summary), load_jsonl(direct_rows)

    summary_files = sorted(results_dir.glob(f"{method}_shard*.json"))
    row_files = sorted(results_dir.glob(f"{method}_shard*_samples.jsonl"))
    if not summary_files or not row_files:
        raise FileNotFoundError(f"missing result files for {method} in {results_dir}")

    summaries = [load_json(path) for path in summary_files]
    rows: list[dict[str, Any]] = []
    for path in row_files:
        rows.extend(load_jsonl(path))
    rows.sort(key=lambda r: int(r.get("dataset_index", -1)))

    combined = dict(summaries[0])
    combined["shards"] = [
        {
            "summary_file": str(path),
            "samples_file": str(path.with_name(path.stem + "_samples.jsonl")),
            "start_index": item.get("start_index"),
            "end_index": item.get("end_index"),
            "elapsed_seconds": item.get("elapsed_seconds"),
            "success_count": item.get("success_count"),
            "failure_count": item.get("failure_count"),
        }
        for path, item in zip(summary_files, summaries)
    ]
    combined["elapsed_seconds"] = max(float(item.get("elapsed_seconds") or 0.0) for item in summaries)
    combined["success_count"] = sum(1 for r in rows if r.get("success"))
    combined["failure_count"] = len(rows) - combined["success_count"]
    combined["correct_count"] = sum(1 for r in rows if r.get("success") and r.get("correct"))
    combined["accuracy"] = combined["correct_count"] / len(rows) if rows else 0.0
    combined["sample_range"] = [rows[0]["dataset_index"], rows[-1]["dataset_index"]] if rows else []
    combined["samples_output"] = str(results_dir / f"{method}_samples.jsonl")
    combined["samples"] = rows
    return combined, rows

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--logs-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    args = parser.parse_args()

    summaries: dict[str, dict[str, Any]] = {}
    rows_by_method: dict[str, list[dict[str, Any]]] = {}
    for method in METHOD_ORDER:
        summaries[method], rows_by_method[method] = load_method_outputs(args.results_dir, method)
        merged_path = args.results_dir / f"{method}_samples.jsonl"
        merged_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_by_method[method]),
            encoding="utf-8",
        )

    methods = {m: summarize_method(summaries[m], rows_by_method[m]) for m in METHOD_ORDER}
    pairs = pairwise(rows_by_method)
    alignment = validate_alignment(rows_by_method)
    base = methods["baseline"]
    relative: dict[str, Any] = {}
    for m in METHOD_ORDER[1:]:
        x = methods[m]
        relative[m] = {
            "accuracy_diff": x["accuracy"] - base["accuracy"],
            "compression_vs_fp16": BITWIDTHS[m]["compression_vs_fp16"],
            "runtime_ratio": x["runtime_seconds"] / base["runtime_seconds"] if base["runtime_seconds"] else None,
            "tokens_per_second_ratio": x["tokens_per_second"] / base["tokens_per_second"] if base["tokens_per_second"] else None,
            "mean_generated_tokens_diff": x["mean_generated_tokens"] - base["mean_generated_tokens"],
        }

    protocol = {
        "results_dir": str(args.results_dir),
        "logs_dir": str(args.logs_dir),
        "commands_file": str(args.logs_dir / "commands_executed.txt"),
        "gpu_mapping": (
            {"baseline": 4, "k4v2": 5, "k2v2_fp16meta": 6, "k2v2_fp8meta": 7}
            if args.mode == "smoke"
            else {"baseline": [0, 1], "k4v2": [2, 3], "k2v2_fp16meta": [4, 5], "k2v2_fp8meta": [6, 7]}
        ),
        "generation_parameters": summaries["baseline"].get("generation_parameters"),
        "model_path": summaries["baseline"].get("model_path"),
        "dataset_path": summaries["baseline"].get("dataset_path"),
        "dataset_sha256": summaries["baseline"].get("dataset_sha256"),
        "runner_path": summaries["baseline"].get("runner_path"),
        "runner_sha256": summaries["baseline"].get("runner_sha256"),
        "outer_commit_at_run": summaries["baseline"].get("outer_commit"),
        "inner_kvarn_commit_at_run": summaries["baseline"].get("inner_kvarn_commit"),
        "outer_commit_current": git_out(["rev-parse", "HEAD"], PROJECT_ROOT),
        "inner_kvarn_commit_current": git_out(["rev-parse", "HEAD"], PROJECT_ROOT / "repos" / "KVarN"),
        "outer_status_current": git_out(["status", "-sb", "--untracked-files=all"], PROJECT_ROOT),
        "inner_status_current": git_out(["status", "-sb", "--untracked-files=all"], PROJECT_ROOT / "repos" / "KVarN"),
        "vllm_runtime_binary_sha256_after_math500_full": (PROJECT_ROOT / "reports" / "binary_sha256_after_math500_full.txt").read_text(encoding="utf-8") if (PROJECT_ROOT / "reports" / "binary_sha256_after_math500_full.txt").exists() else None,
        "qwen_thinking_mode_enabled": True,
        "chat_template_kwargs": summaries["baseline"].get("chat_template_kwargs"),
        "stop_policy": "No explicit stop strings were passed to SamplingParams; vLLM/model EOS handling is used.",
        "unsupported_or_implicit_parameters": {"do_sample": "vLLM SamplingParams has no explicit do_sample flag here; temperature=0.6 implies sampling and the manifest records do_sample=true."},
    }

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "methods": methods,
        "relative_to_fp16": relative,
        "pairwise_contingency": pairs,
        "alignment": alignment,
        "bitwidths": BITWIDTHS,
        "protocol_manifest": protocol,
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "summary.json").write_text(json.dumps({"methods": methods, "relative_to_fp16": relative, "alignment": alignment}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.results_dir / "token_statistics.json").write_text(json.dumps({m: methods[m] for m in METHOD_ORDER}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.results_dir / "pairwise_contingency.json").write_text(json.dumps(pairs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.results_dir / "protocol_manifest.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_report(args.report, payload, args.mode)
    print(json.dumps({"report": str(args.report), "results_dir": str(args.results_dir), "mode": args.mode}, indent=2))


if __name__ == "__main__":
    main()

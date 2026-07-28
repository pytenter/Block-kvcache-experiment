"""Validate NIAH manifest alignment and Channel/Block allocation fairness."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def allocation_map(run: dict) -> dict[tuple[int, int], dict]:
    return {
        (entry["layer"], entry["kv_head"]): entry
        for entry in run.get("key_per_layer_head_allocation", [])
    }


def assert_quantized_run(run: dict) -> list[str]:
    issues = []
    method = run["method"]
    stats = run.get("cache_patch_runtime_stats", {})
    if not run.get("fp_reconstruction_quality_path"):
        issues.append(f"{method}: fp_reconstruction_quality_path is false")
    if run.get("actual_packed_cache"):
        issues.append(f"{method}: actual_packed_cache must be false")
    if stats.get("flush_calls", 0) <= 0:
        issues.append(f"{method}: no cache flush recorded")
    for entry in run.get("key_per_layer_head_allocation", []):
        if abs(float(entry["effective_bits"]) - 2.0) > 1e-6:
            issues.append(f"{method}: L{entry['layer']} H{entry['kv_head']} is not exactly 2 bit/d")
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp16", required=True)
    parser.add_argument("--uniform")
    parser.add_argument("--channel", required=True)
    parser.add_argument("--block", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    runs = {
        name: load_json(Path(path))
        for name, path in vars(args).items()
        if name != "out" and path is not None
    }
    issues = []
    manifests = {run.get("manifest_sha256") for run in runs.values()}
    if len(manifests) != 1:
        issues.append("methods do not reference the same manifest SHA256")
    common = ["cache_block_size", "recent_window", "n_sink_token", "generation_params"]
    for field in common:
        if len({json.dumps(run.get(field), sort_keys=True) for run in runs.values()}) != 1:
            issues.append(f"methods differ on {field}")
    for name in ("channel", "block"):
        issues.extend(assert_quantized_run(runs[name]))
    if "uniform" in runs:
        issues.extend(assert_quantized_run(runs["uniform"]))
    if runs["fp16"].get("fp_reconstruction_quality_path"):
        issues.append("fp16 reports a quantization quality path")
    channel, block = allocation_map(runs["channel"]), allocation_map(runs["block"])
    if channel.keys() != block.keys():
        issues.append("Channel and Block do not cover the same layer/head keys")
    per_head = []
    for key in sorted(channel.keys() & block.keys()):
        c, b = channel[key], block[key]
        equal_hist = c["expanded_channel_histogram"] == b["expanded_channel_histogram"]
        per_head.append({
            "layer": key[0], "kv_head": key[1],
            "channel_effective_bits": c["effective_bits"],
            "block_effective_bits": b["effective_bits"],
            "expanded_histogram_equal": equal_hist,
            "channel_histogram": c["expanded_channel_histogram"],
            "block_histogram": b["expanded_channel_histogram"],
        })
        if not equal_hist:
            issues.append(f"L{key[0]} H{key[1]} Channel/Block expanded bit histograms differ")
        if b["allocation_unit"] != "rope_block" or b["allocation_shape"] != [64]:
            issues.append(f"L{key[0]} H{key[1]} Block is not 64 RoPE blocks")
        if c["allocation_unit"] != "channel" or c["allocation_shape"] != [128]:
            issues.append(f"L{key[0]} H{key[1]} Channel is not 128 channels")
    report = {
        "passed": not issues,
        "issues": issues,
        "alignment": {
            "manifest_sha256": next(iter(manifests)) if len(manifests) == 1 else None,
            "strict_budget_alignment": "per_layer_per_kv_head",
            "rope_layout": runs["block"].get("rope_layout"),
            "rope_pair_example": runs["block"].get("rope_pairs", [])[:3],
        },
        "per_layer_head": per_head,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "issues": issues}, ensure_ascii=True))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

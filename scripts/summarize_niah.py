"""Summarize fixed-manifest NIAH runs and paired Block-vs-Channel effects."""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


METHOD_ORDER = ("fp16", "uniform_tqmse", "channel_gtq", "blockgtq")
METHOD_LABEL = {"fp16": "FP16", "uniform_tqmse": "Uniform-TQ-MSE", "channel_gtq": "Channel-GTQ", "blockgtq": "Block-GTQ"}
COMPLEX_TASKS = {"distractor", "multi", "multikey", "multivalue", "multiquery"}


def load_run(path: Path) -> tuple[dict, list[dict]]:
    with path.open(encoding="utf-8") as handle:
        meta = json.load(handle)
    records = []
    record_path = Path(meta["records_file"])
    with record_path.open(encoding="utf-8") as handle:
        for line in handle:
            records.append(json.loads(line))
    return meta, records


def mean(records: list[dict]) -> float | None:
    return sum(item["score"] for item in records) / len(records) if records else None


def fmt(value: float | None) -> str:
    return "NA" if value is None else f"{value * 100:.2f}"


def markdown_table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"] + [
        "| " + " | ".join(row) + " |" for row in rows
    ]


def paired(records_a: list[dict], records_b: list[dict], seed: int, n_bootstrap: int) -> dict:
    a, b = {x["sample_id"]: x for x in records_a}, {x["sample_id"]: x for x in records_b}
    common = sorted(a.keys() & b.keys())
    diffs = [a[key]["score"] - b[key]["score"] for key in common]
    if not diffs:
        return {"n": 0, "mean_delta": None, "ci95": None}
    rng = random.Random(seed)
    boot = []
    for _ in range(n_bootstrap):
        boot.append(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs))
    boot.sort()
    both_correct = sum(a[key]["exact_match"] and b[key]["exact_match"] for key in common)
    block_only = sum(a[key]["exact_match"] and not b[key]["exact_match"] for key in common)
    channel_only = sum(not a[key]["exact_match"] and b[key]["exact_match"] for key in common)
    both_wrong = len(common) - both_correct - block_only - channel_only
    return {
        "n": len(diffs), "mean_delta": sum(diffs) / len(diffs),
        "ci95": [boot[int(0.025 * n_bootstrap)], boot[min(n_bootstrap - 1, int(0.975 * n_bootstrap))]],
        "mcnemar_counts": {"block_correct_channel_wrong": block_only, "channel_correct_block_wrong": channel_only,
                            "both_correct": both_correct, "both_wrong": both_wrong},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp16", required=True)
    parser.add_argument("--uniform")
    parser.add_argument("--channel", required=True)
    parser.add_argument("--block", required=True)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--bootstrap-seed", type=int, default=12345)
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    args = parser.parse_args()
    paths = {"fp16": args.fp16, "uniform_tqmse": args.uniform, "channel_gtq": args.channel, "blockgtq": args.block}
    metas, all_records = {}, {}
    for method, path in paths.items():
        if path is None:
            continue
        metas[method], all_records[method] = load_run(Path(path))
    manifest_hashes = {meta["manifest_sha256"] for meta in metas.values()}
    if len(manifest_hashes) != 1:
        raise ValueError("cannot summarize runs with different manifests")
    contexts = sorted({r["context_length"] for rs in all_records.values() for r in rs})
    tasks = ["single", "distractor", "multi", "multikey", "multivalue", "multiquery"]
    depths = sorted({r["needle_depth"] for rs in all_records.values() for r in rs})
    lines = ["# NIAH Summary", "", f"Manifest SHA256: `{next(iter(manifest_hashes))}`", ""]
    rows = []
    methods = [method for method in METHOD_ORDER if method in all_records]
    for method in methods:
        records = all_records[method]
        vals = [fmt(mean([r for r in records if r["context_length"] == ctx])) for ctx in contexts]
        rows.append([METHOD_LABEL[method], *vals, fmt(mean(records))])
    lines += ["## By Context", *markdown_table(["Method", *[f"{ctx // 1024}K" for ctx in contexts], "Overall"], rows), ""]
    rows = []
    for method in methods:
        records = all_records[method]
        vals = [fmt(mean([r for r in records if r["task"] == task])) for task in tasks]
        rows.append([METHOD_LABEL[method], *vals, fmt(mean([r for r in records if r["task"] in COMPLEX_TASKS]))])
    lines += ["## By Task", *markdown_table(["Method", "Single", "Distractor", "Multi", "MultiKey", "MultiValue", "MultiQuery", "Complex Avg"], rows), ""]
    rows = []
    for task in tasks:
        values = []
        for ctx in contexts:
            block = mean([r for r in all_records["blockgtq"] if r["task"] == task and r["context_length"] == ctx])
            channel = mean([r for r in all_records["channel_gtq"] if r["task"] == task and r["context_length"] == ctx])
            values.append("NA" if block is None or channel is None else f"{(block - channel) * 100:+.2f}")
        rows.append([task, *values])
    lines += ["## Block Minus Channel", *markdown_table(["Task", *[f"{ctx // 1024}K Delta" for ctx in contexts]], rows), ""]
    rows = []
    for method in methods:
        rows.append([METHOD_LABEL[method], *[fmt(mean([r for r in all_records[method] if r["needle_depth"] == depth])) for depth in depths]])
    lines += ["## By Requested Needle Depth", *markdown_table(["Method", *[f"{depth:.0%}" for depth in depths]], rows), ""]
    scopes = {"all": lambda r: True, "complex": lambda r: r["task"] in COMPLEX_TASKS}
    scopes.update({f"{ctx // 1024}k": lambda r, ctx=ctx: r["context_length"] == ctx for ctx in contexts})
    scopes.update({task: lambda r, task=task: r["task"] == task for task in tasks})
    paired_stats = {}
    for index, (name, predicate) in enumerate(scopes.items()):
        paired_stats[name] = paired(
            [r for r in all_records["blockgtq"] if predicate(r)],
            [r for r in all_records["channel_gtq"] if predicate(r)],
            args.bootstrap_seed + index, args.n_bootstrap,
        )
    rows = []
    for name, stat in paired_stats.items():
        ci = stat["ci95"]
        rows.append([name, str(stat["n"]), "NA" if stat["mean_delta"] is None else f"{stat['mean_delta'] * 100:+.2f}",
                     "NA" if ci is None else f"[{ci[0] * 100:+.2f}, {ci[1] * 100:+.2f}]"])
    lines += ["## Paired Block Minus Channel", *markdown_table(["Scope", "N", "Mean Delta", "95% Bootstrap CI"], rows), ""]
    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with prefix.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump({"manifest_sha256": next(iter(manifest_hashes)), "paired_block_minus_channel": paired_stats,
                   "runs": {method: {"average": mean(records), "n": len(records)} for method, records in all_records.items()}}, handle, indent=2)
    with prefix.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "sample_id", "task", "context_length", "needle_depth", "trial_seed", "score", "exact_match"])
        writer.writeheader()
        for method, records in all_records.items():
            for record in records:
                writer.writerow({"method": method, **{field: record[field] for field in writer.fieldnames if field != "method"}})
    print(f"Saved {prefix.with_suffix('.md')}")


if __name__ == "__main__":
    main()

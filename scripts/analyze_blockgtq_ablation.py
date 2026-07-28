"""Analyze Block-GTQ allocation-ablation LongBench result files."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import mean


DEFAULT_COMPARISONS = (
    ("blockgtq", "uniform_tqmse"),
    ("blockgtq", "random_alloc"),
    ("blockgtq", "shuffled_alloc"),
    ("blockgtq", "channel_gtq"),
    ("channel_gtq", "random_alloc"),
)


def _is_valid_quantized_run(data: dict) -> bool:
    method = data.get("method")
    if method in (None, "fp16"):
        return True
    stats = data.get("cache_patch_runtime_stats") or {}
    return int(stats.get("flush_calls", 0) or 0) > 0


def _load_result_file(path: Path, include_invalid: bool) -> tuple[str, dict] | None:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    method = data.get("method")
    if method == "block_gtq":
        method = "blockgtq"
    if not method:
        return None
    if not include_invalid and not _is_valid_quantized_run(data):
        print(f"Skipping invalid quantized result without flushes: {path}")
        return None
    return method, data | {"method": method, "_path": str(path)}


def _add_run(runs: dict[str, dict], method: str, run: dict) -> None:
    if method in runs:
        raise ValueError(
            "Duplicate result for method {!r}: {!r} and {!r}. "
            "Pass an explicit matched set of result files, or move old runs "
            "out of the analysis directory.".format(
                method, runs[method].get("_path"), run.get("_path")
            )
        )
    runs[method] = run


def load_results(results_dir: Path, include_invalid: bool = False) -> dict[str, dict]:
    runs = {}
    for path in sorted(results_dir.glob("*.json")):
        loaded = _load_result_file(path, include_invalid)
        if loaded is None:
            continue
        method, run = loaded
        _add_run(runs, method, run)
    return runs


def load_result_files(paths: list[Path], include_invalid: bool = False) -> dict[str, dict]:
    runs = {}
    for path in paths:
        loaded = _load_result_file(path, include_invalid)
        if loaded is None:
            continue
        method, run = loaded
        _add_run(runs, method, run)
    return runs


def sample_key(sample: dict) -> str:
    sid = sample.get("sample_id")
    if sid is not None:
        return str(sid)
    return str(sample.get("sample_index"))


def scores_by_sample(run: dict, subtask: str) -> dict[str, float]:
    task = run["subtasks"][subtask]
    return {sample_key(sample): float(sample["score"]) for sample in task.get("samples", [])}


def paired_bootstrap(deltas: list[float], seed: int, n_bootstrap: int) -> dict:
    if not deltas:
        return {"mean_delta": None, "ci95": [None, None], "n": 0}
    rng = random.Random(seed)
    n = len(deltas)
    means = []
    for _ in range(n_bootstrap):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        means.append(mean(sample))
    means.sort()
    lo_idx = int(0.025 * (n_bootstrap - 1))
    hi_idx = int(0.975 * (n_bootstrap - 1))
    return {
        "mean_delta": mean(deltas),
        "ci95": [means[lo_idx], means[hi_idx]],
        "n": n,
    }


def compare_runs(a: dict, b: dict, seed: int, n_bootstrap: int) -> dict:
    out = {}
    common_tasks = sorted(set(a.get("subtasks", {})) & set(b.get("subtasks", {})))
    all_deltas = []
    for subtask in common_tasks:
        a_scores = scores_by_sample(a, subtask)
        b_scores = scores_by_sample(b, subtask)
        keys = sorted(set(a_scores) & set(b_scores))
        deltas = [a_scores[key] - b_scores[key] for key in keys]
        all_deltas.extend(deltas)
        wins = sum(1 for d in deltas if d > 0)
        ties = sum(1 for d in deltas if d == 0)
        losses = sum(1 for d in deltas if d < 0)
        out[subtask] = {
            **paired_bootstrap(deltas, seed, n_bootstrap),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "sample_keys": keys,
        }
    out["all_samples"] = {
        **paired_bootstrap(all_deltas, seed, n_bootstrap),
        "wins": sum(1 for d in all_deltas if d > 0),
        "ties": sum(1 for d in all_deltas if d == 0),
        "losses": sum(1 for d in all_deltas if d < 0),
    }
    return out


def summarize_run(run: dict) -> dict:
    subtasks = run.get("subtasks", {})
    scores = {name: task.get("score") for name, task in subtasks.items()}
    failures = 0
    for task in subtasks.values():
        failures += int(task.get("failures", 0) or 0)
    return {
        "method": run.get("method"),
        "method_label": run.get("method_label"),
        "path": run.get("_path"),
        "scores": scores,
        "average": run.get("avg_normalized"),
        "runtime_s": run.get("total_wall_time_s"),
        "failures": failures,
        "max_samples": run.get("max_samples"),
        "max_input": run.get("max_input"),
        "key_bits": run.get("key_bits_requested"),
        "value_bits": run.get("value_bits"),
        "allocation_seed": run.get("key_allocation_seed"),
        "calib_seed": run.get("calib_seed"),
    }


def write_markdown(summary: dict, path: Path) -> None:
    tasks = ["qasper", "hotpotqa", "2wikimqa", "passage_retrieval_en"]
    lines = [
        "# Block-GTQ Ablation Summary",
        "",
        "| Method | Qasper | HotpotQA | 2WikiMQA | Passage Retrieval | Average | Runtime | Failures |",
        "| ------ | -----: | -------: | -------: | ----------------: | ------: | ------: | -------: |",
    ]
    for row in summary["runs"].values():
        scores = row["scores"]
        values = [scores.get(task) for task in tasks]
        lines.append(
            "| {method} | {qasper} | {hotpotqa} | {twiki} | {retrieval} | {avg} | {runtime} | {failures} |".format(
                method=row["method"],
                qasper="" if values[0] is None else values[0],
                hotpotqa="" if values[1] is None else values[1],
                twiki="" if values[2] is None else values[2],
                retrieval="" if values[3] is None else values[3],
                avg=row["average"],
                runtime=row["runtime_s"],
                failures=row["failures"],
            )
        )
    lines.extend(["", "## Paired Comparisons", ""])
    for name, comp in summary["comparisons"].items():
        lines.append(f"### {name}")
        lines.append("| Scope | Mean Delta | 95% CI | W/T/L | N |")
        lines.append("| ----- | ---------: | -----: | ----: | -: |")
        for scope, stats in comp.items():
            ci = stats["ci95"]
            lines.append(
                f"| {scope} | {stats['mean_delta']} | [{ci[0]}, {ci[1]}] | "
                f"{stats['wins']}/{stats['ties']}/{stats['losses']} | {stats['n']} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/blockgtq_ablation")
    parser.add_argument("--out-json", default="results/blockgtq_ablation/analysis.json")
    parser.add_argument("--out-md", default="results/blockgtq_ablation/analysis.md")
    parser.add_argument("--bootstrap-seed", type=int, default=12345)
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument(
        "--include-invalid",
        action="store_true",
        help="Include quantized runs whose cache hook never flushed. Default: skip them.",
    )
    parser.add_argument(
        "result_files",
        nargs="*",
        help="Optional explicit result JSON files. Use this to avoid mixing old and new runs.",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if args.result_files:
        runs = load_result_files([Path(path) for path in args.result_files], args.include_invalid)
        input_label = [str(path) for path in args.result_files]
    else:
        runs = load_results(results_dir, args.include_invalid)
        input_label = str(results_dir)
    summary = {
        "config": {
            "results_dir": str(results_dir),
            "inputs": input_label,
            "include_invalid": args.include_invalid,
            "bootstrap_seed": args.bootstrap_seed,
            "n_bootstrap": args.n_bootstrap,
        },
        "runs": {method: summarize_run(run) for method, run in sorted(runs.items())},
        "comparisons": {},
    }
    for left, right in DEFAULT_COMPARISONS:
        if left in runs and right in runs:
            summary["comparisons"][f"{left}_minus_{right}"] = compare_runs(
                runs[left], runs[right], args.bootstrap_seed, args.n_bootstrap
            )

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    write_markdown(summary, Path(args.out_md))
    print(f"Saved {out_json}")
    print(f"Saved {args.out_md}")


if __name__ == "__main__":
    main()

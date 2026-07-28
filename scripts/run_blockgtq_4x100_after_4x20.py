"""Validate fixedhook 4x20 Block-GTQ ablations, then run fixedhook 4x100.

This script is intentionally conservative: it refuses to launch the expensive
4x100 runs until all six 4x20 runs exist and pass the fairness checks.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PYTHON = "/root/autodl-tmp/envs/kvquant/bin/python"
DEFAULT_MODEL = "/root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_RESULTS_DIR = ROOT / "results" / "blockgtq_ablation"
DEFAULT_LOGS_DIR = ROOT / "logs" / "blockgtq_ablation"
TASKS = ("qasper", "hotpotqa", "2wikimqa", "passage_retrieval_en")
METHODS = (
    "fp16",
    "uniform_tqmse",
    "random_alloc",
    "shuffled_alloc",
    "channel_gtq",
    "blockgtq",
)
QUANTIZED_METHODS = set(METHODS) - {"fp16"}


def method_tag(method: str, samples: int, allocation_seed: int) -> str:
    if method == "fp16":
        return f"fixedhook_fp16_4tasks_{samples}"
    if method in {"random_alloc", "shuffled_alloc"}:
        return f"fixedhook_{method}_k2v2_seed{allocation_seed}_4tasks_{samples}"
    return f"fixedhook_{method}_k2v2_4tasks_{samples}"


def result_path(results_dir: Path, method: str, samples: int, allocation_seed: int) -> Path:
    return results_dir / f"{method_tag(method, samples, allocation_seed)}.json"


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def sample_key(sample: dict[str, Any]) -> str:
    sid = sample.get("sample_id")
    return str(sample.get("sample_index")) if sid is None else str(sid)


def fail(message: str) -> None:
    raise RuntimeError(message)


def assert_close(actual: Any, expected: float, name: str, eps: float = 1e-6) -> None:
    if actual is None or abs(float(actual) - expected) > eps:
        fail(f"{name}: expected {expected}, got {actual}")


def assert_int(actual: Any, expected: int, name: str) -> None:
    if actual is None or int(actual) != expected:
        fail(f"{name}: expected {expected}, got {actual}")


def check_result(
    data: dict[str, Any],
    path: Path,
    method: str,
    samples: int,
    max_input: int,
    k_bits: float,
    v_bits: int,
) -> None:
    if data.get("method") != method:
        fail(f"{path}: method mismatch, expected {method}, got {data.get('method')}")
    assert_int(data.get("max_samples"), samples, f"{path}: max_samples")
    assert_int(data.get("max_input"), max_input, f"{path}: max_input")
    subtasks = data.get("subtasks") or {}
    if set(subtasks) != set(TASKS):
        fail(f"{path}: subtasks mismatch, expected {TASKS}, got {sorted(subtasks)}")
    for task in TASKS:
        task_data = subtasks[task]
        assert_int(task_data.get("n"), samples, f"{path}: {task} n")
        task_samples = task_data.get("samples") or []
        if len(task_samples) != samples:
            fail(f"{path}: {task} sample list length mismatch, expected {samples}, got {len(task_samples)}")
        for sample in task_samples:
            if "score" not in sample or "prediction" not in sample:
                fail(f"{path}: {task} sample missing score or prediction")

    if method == "fp16":
        if data.get("cache_patch_runtime_stats") is not None:
            fail(f"{path}: fp16 should not have cache_patch_runtime_stats")
        return

    stats = data.get("cache_patch_runtime_stats") or {}
    if int(stats.get("flush_calls") or 0) <= 0:
        fail(f"{path}: quantized run has no cache flushes")
    if int(stats.get("flushed_tokens") or 0) <= 0:
        fail(f"{path}: quantized run has no flushed tokens")
    if not stats.get("flushes_partial_tail_when_recent_window_is_zero"):
        fail(f"{path}: partial-tail flushing marker is false")

    assert_close(data.get("key_bits_requested"), k_bits, f"{path}: key_bits_requested")
    assert_int(data.get("value_bits"), v_bits, f"{path}: value_bits")
    assert_close(data.get("key_effective_bits_avg"), k_bits, f"{path}: key_effective_bits_avg")
    assert_close(data.get("key_effective_bits_min"), k_bits, f"{path}: key_effective_bits_min")
    assert_close(data.get("key_effective_bits_max"), k_bits, f"{path}: key_effective_bits_max")
    assert_int(data.get("cache_block_size"), 128, f"{path}: cache_block_size")
    assert_int(data.get("recent_window"), 0, f"{path}: recent_window")
    assert_int(data.get("n_sink_token"), 0, f"{path}: n_sink_token")
    if not data.get("key_per_layer_head_allocation"):
        fail(f"{path}: missing key allocation metadata")


def check_matched_samples(runs: dict[str, dict[str, Any]], samples: int) -> None:
    fp16 = runs["fp16"]
    reference: dict[str, list[tuple[str, int]]] = {}
    for task in TASKS:
        reference[task] = [
            (sample_key(sample), int(sample.get("prompt_tokens") or -1))
            for sample in fp16["subtasks"][task]["samples"]
        ]
    for method, data in runs.items():
        for task in TASKS:
            current = [
                (sample_key(sample), int(sample.get("prompt_tokens") or -1))
                for sample in data["subtasks"][task]["samples"]
            ]
            if current != reference[task]:
                fail(f"{method}: {task} sample ids/order or prompt_tokens differ from fp16")
            if len(current) != samples:
                fail(f"{method}: {task} expected {samples} samples, got {len(current)}")


def validate_suite(
    results_dir: Path,
    samples: int,
    allocation_seed: int,
    max_input: int,
    k_bits: float,
    v_bits: int,
) -> list[Path]:
    runs: dict[str, dict[str, Any]] = {}
    paths: list[Path] = []
    for method in METHODS:
        path = result_path(results_dir, method, samples, allocation_seed)
        if not path.exists():
            fail(f"missing required result: {path}")
        data = load_json(path)
        check_result(data, path, method, samples, max_input, k_bits, v_bits)
        runs[method] = data
        paths.append(path)
    check_matched_samples(runs, samples)
    print(f"[validate] fixedhook 4x{samples} suite passed")
    return paths


def analyze_suite(python_bin: str, paths: list[Path], samples: int, results_dir: Path) -> None:
    out_json = results_dir / f"fixedhook_4tasks_{samples}_analysis.json"
    out_md = results_dir / f"fixedhook_4tasks_{samples}_analysis.md"
    cmd = [
        python_bin,
        str(ROOT / "scripts" / "analyze_blockgtq_ablation.py"),
        *[str(path) for path in paths],
        "--out-json",
        str(out_json),
        "--out-md",
        str(out_md),
    ]
    print("[analyze]", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def run_one(args: argparse.Namespace, method: str, samples: int) -> None:
    tag = method_tag(method, samples, args.allocation_seed)
    out_path = Path(args.results_dir) / f"{tag}.json"
    if out_path.exists():
        data = load_json(out_path)
        check_result(data, out_path, method, samples, args.max_input, args.k_bits, args.v_bits)
        print(f"[skip] existing valid result: {out_path}")
        return

    log_path = Path(args.logs_dir) / f"{tag}.log"
    cmd = [
        args.python,
        str(ROOT / "bench" / "bench_longbench_blockgtq.py"),
        "--method",
        method,
        "--model",
        args.model,
        "--subtasks",
        *TASKS,
        "--max-samples",
        str(samples),
        "--max-input",
        str(args.max_input),
        "--avg-k-bits",
        str(args.k_bits),
        "--v-bits",
        str(args.v_bits),
        "--allocation-seed",
        str(args.allocation_seed),
        "--calib-seed",
        str(args.calib_seed),
        "--cache-block-size",
        "128",
        "--recent-window",
        "0",
        "--n-sink-token",
        "0",
        "--out-tag",
        tag,
        "--results-dir",
        str(args.results_dir),
        "--log-file",
        str(log_path),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    print("[run]", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def wait_for_20(args: argparse.Namespace) -> list[Path]:
    while True:
        try:
            return validate_suite(
                Path(args.results_dir),
                args.samples_20,
                args.allocation_seed,
                args.max_input,
                args.k_bits,
                args.v_bits,
            )
        except RuntimeError as exc:
            if not args.wait_for_20:
                raise
            print(f"[wait] {exc}")
            print(f"[wait] sleeping {args.poll_seconds}s before checking 4x20 again")
            time.sleep(args.poll_seconds)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", default=DEFAULT_PYTHON)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--logs-dir", default=str(DEFAULT_LOGS_DIR))
    parser.add_argument("--cuda-visible-devices", default="0")
    parser.add_argument("--samples-20", type=int, default=20)
    parser.add_argument("--samples-100", type=int, default=100)
    parser.add_argument("--max-input", type=int, default=16384)
    parser.add_argument("--k-bits", type=float, default=2.0)
    parser.add_argument("--v-bits", type=int, default=2)
    parser.add_argument("--allocation-seed", type=int, default=42)
    parser.add_argument("--calib-seed", type=int, default=42)
    parser.add_argument("--wait-for-20", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only-validate-20", action="store_true")
    parser.add_argument("--skip-analysis", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results_dir = Path(args.results_dir)
    logs_dir = Path(args.logs_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    paths_20 = wait_for_20(args)
    if not args.skip_analysis:
        analyze_suite(args.python, paths_20, args.samples_20, results_dir)
    if args.only_validate_20:
        return 0

    print(f"[gate] 4x{args.samples_20} is valid; launching 4x{args.samples_100}")
    if args.dry_run:
        for method in METHODS:
            print("[dry-run]", method_tag(method, args.samples_100, args.allocation_seed))
        return 0

    for method in METHODS:
        run_one(args, method, args.samples_100)

    paths_100 = validate_suite(
        results_dir,
        args.samples_100,
        args.allocation_seed,
        args.max_input,
        args.k_bits,
        args.v_bits,
    )
    if not args.skip_analysis:
        analyze_suite(args.python, paths_100, args.samples_100, results_dir)
    print("[done] fixedhook 4x100 suite completed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        raise SystemExit(130)

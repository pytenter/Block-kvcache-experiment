"""Run the six fixedhook 4x20 Block-GTQ ablation jobs sequentially."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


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


def method_tag(method: str, samples: int, allocation_seed: int) -> str:
    if method == "fp16":
        return f"fixedhook_fp16_4tasks_{samples}"
    if method in {"random_alloc", "shuffled_alloc"}:
        return f"fixedhook_{method}_k2v2_seed{allocation_seed}_4tasks_{samples}"
    return f"fixedhook_{method}_k2v2_4tasks_{samples}"


def result_is_complete(path: Path, method: str, samples: int) -> bool:
    if not path.exists():
        return False
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if data.get("method") != method or int(data.get("max_samples") or -1) != samples:
        return False
    subtasks = data.get("subtasks") or {}
    if set(subtasks) != set(TASKS):
        return False
    if any(int(subtasks[task].get("n") or -1) != samples for task in TASKS):
        return False
    if method == "fp16":
        return True
    stats = data.get("cache_patch_runtime_stats") or {}
    return int(stats.get("flush_calls") or 0) > 0


def run_one(args: argparse.Namespace, method: str) -> None:
    tag = method_tag(method, args.samples, args.allocation_seed)
    out_path = Path(args.results_dir) / f"{tag}.json"
    if result_is_complete(out_path, method, args.samples):
        print(f"[skip] existing complete result: {out_path}", flush=True)
        return
    if out_path.exists():
        raise RuntimeError(f"refusing to overwrite incomplete or mismatched result: {out_path}")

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
        str(args.samples),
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
    print("[run] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", default=DEFAULT_PYTHON)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--logs-dir", default=str(DEFAULT_LOGS_DIR))
    parser.add_argument("--cuda-visible-devices", default="0")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--max-input", type=int, default=16384)
    parser.add_argument("--k-bits", type=float, default=2.0)
    parser.add_argument("--v-bits", type=int, default=2)
    parser.add_argument("--allocation-seed", type=int, default=42)
    parser.add_argument("--calib-seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    Path(args.logs_dir).mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        run_one(args, method)
    print("[done] fixedhook 4x20 suite completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

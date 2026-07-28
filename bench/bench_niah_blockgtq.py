"""Fair, resumable NIAH quality runner using the LongBench Block-GTQ path.

This is an fp-reconstruction quality runner. DynamicCache retains fp16
reconstruction tensors, so wall time and memory are not packed-cache metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
BLOCKGTQ_ROOT = ROOT / "third_party" / "blockgtq"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BLOCKGTQ_ROOT))
sys.path.insert(0, str(BLOCKGTQ_ROOT / "bench"))

from _niah_tasks import (  # noqa: E402
    NEEDLE_SETS,
    build_distractor_prompt,
    build_multi_needle_prompt,
    build_multikey_prompt,
    build_multiquery_prompt,
    build_multivalue_prompt,
    build_single_needle_prompt,
)
from bench.bench_longbench_blockgtq import (  # noqa: E402
    DEFAULT_CALIB_CACHE,
    DEFAULT_MODEL,
    build_blockgtq_cache_patch,
    sha256_file,
    sha256_text,
)
from blockgtq.allocation_ablation import rope_split_half_pairs  # noqa: E402

TASKS = ("single", "distractor", "multi", "multikey", "multivalue", "multiquery")
DEFAULT_DEPTHS = (0.1, 0.3, 0.5, 0.7, 0.9)
QUANTIZED_METHODS = {"uniform_tqmse", "channel_gtq", "blockgtq"}
METHOD_LABELS = {
    "fp16": "FP16", "uniform_tqmse": "Uniform-TQ-MSE",
    "channel_gtq": "Channel-GTQ", "blockgtq": "Block-GTQ",
}


def canonical_method(value: str) -> str:
    return {"uniform_tq_mse": "uniform_tqmse", "block_gtq": "blockgtq"}.get(value, value)


def config_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sample_id(task: str, context_length: int, depth: float, trial_seed: int) -> str:
    return f"{task}_ctx{context_length}_depth{depth:.3f}_seed{trial_seed}"


def build_prompt(task: str, tokenizer, context_length: int, depth: float, needle_set: int):
    """Call the upstream builders and retain their original needle behavior."""
    if task == "single":
        return build_single_needle_prompt(tokenizer, context_length, depth)
    if task == "distractor":
        return build_distractor_prompt(tokenizer, context_length, depth)
    if task == "multi":
        return build_multi_needle_prompt(tokenizer, context_length, query_key="multi1")
    if task == "multikey":
        return build_multikey_prompt(tokenizer, context_length, depth, needle_set=needle_set)
    if task == "multivalue":
        return build_multivalue_prompt(tokenizer, context_length, depth, needle_set=needle_set)
    if task == "multiquery":
        return build_multiquery_prompt(tokenizer, context_length, depth, needle_set=needle_set)
    raise ValueError(f"unsupported task {task!r}")


def effective_depths(task: str, depth: float) -> list[float]:
    if task == "multi":
        return [0.2, 0.5, 0.8]
    if task == "distractor":
        return [depth, min(depth + 0.1, 0.95), min(depth + 0.2, 0.95)]
    if task == "multikey":
        return [max(0.0, depth - 0.05), depth, min(1.0, depth + 0.05)]
    if task == "multiquery":
        return [max(0.0, depth - 0.3), depth, min(1.0, depth + 0.3)]
    if task == "multivalue":
        return [0.15, 0.45, 0.75]
    return [depth]


def manifest_spec(tasks, context_lengths, depths, trial_seeds) -> dict:
    task_file = BLOCKGTQ_ROOT / "bench" / "_niah_tasks.py"
    return {
        "tasks": list(tasks), "context_lengths": list(context_lengths),
        "depths": list(depths), "trial_seeds": list(trial_seeds),
        "upstream_task_sha256": sha256_file(task_file),
    }


def load_manifest(path: Path, expected_spec: dict | None = None) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"manifest does not exist: {path}")
    metadata, records = None, []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            if item.get("record_type") == "manifest_metadata":
                metadata = item
            else:
                records.append(item)
    if metadata is None:
        raise ValueError(f"manifest lacks metadata record: {path}")
    if expected_spec is not None and metadata["spec_hash"] != config_hash(expected_spec):
        raise ValueError("existing manifest specification differs from requested experiment")
    ids = [record["sample_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("manifest contains duplicate sample IDs")
    for record in records:
        if sha256_text(record["prompt"]) != record["prompt_sha256"]:
            raise ValueError(f"manifest prompt hash mismatch for {record['sample_id']}")
    return {"metadata": metadata, "records": records}


def make_manifest(path: Path, tokenizer, tasks, context_lengths, depths, trial_seeds,
                  overwrite: bool = False) -> dict:
    spec = manifest_spec(tasks, context_lengths, depths, trial_seeds)
    if path.exists() and not overwrite:
        return load_manifest(path, expected_spec=spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for task in tasks:
        for context_length in context_lengths:
            for depth in depths:
                for trial_seed in trial_seeds:
                    haystack_seed = 424242 + context_length * 13 + int(round(depth * 1000)) * 31 + trial_seed * 7919
                    needle_set = trial_seed % len(NEEDLE_SETS)
                    random.seed(haystack_seed)
                    prompt, expected = build_prompt(task, tokenizer, context_length, depth, needle_set)
                    records.append({
                        "sample_id": sample_id(task, context_length, depth, trial_seed),
                        "task": task, "context_length": context_length, "needle_depth": depth,
                        "effective_needle_depths": effective_depths(task, depth),
                        "trial_seed": trial_seed, "haystack_seed": haystack_seed,
                        "needle_set": needle_set, "expected_answer": expected,
                        "query": prompt.rsplit("\n\n", 1)[-1], "prompt": prompt,
                        "prompt_sha256": sha256_text(prompt),
                        "prompt_tokens": len(tokenizer(prompt, add_special_tokens=False).input_ids),
                    })
    header = {"record_type": "manifest_metadata", "spec": spec, "spec_hash": config_hash(spec), "count": len(records)}
    with path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(header, ensure_ascii=True) + "\n")
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    return {"metadata": header, "records": records}


def load_completed(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    completed = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            if item["sample_id"] in completed:
                raise ValueError(f"duplicate sample in result JSONL: {item['sample_id']}")
            completed[item["sample_id"]] = item
    return completed


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=True, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def get_model_metadata(model, config) -> dict:
    n_kv = getattr(config, "num_key_value_heads", config.num_attention_heads)
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    return {
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": n_kv, "head_dim": head_dim,
        "gqa_groups": config.num_attention_heads // n_kv,
        "torch_dtype": str(next(model.parameters()).dtype),
    }


def validate_quantizer_metadata(metadata: dict, method: str) -> None:
    for entry in metadata["key_per_layer_head_allocation"]:
        if abs(float(entry["effective_bits"]) - 2.0) > 1e-6:
            raise AssertionError(f"{method} budget mismatch at L{entry['layer']} H{entry['kv_head']}")
        if method == "blockgtq":
            total = sum(int(bit) * int(count) for bit, count in entry["bit_histogram"].items())
            if entry["allocation_unit"] != "rope_block" or entry["allocation_shape"] != [64] or total != 128:
                raise AssertionError("Block-GTQ failed 64 RoPE-pair / 2 bit-per-dimension validation")


@torch.inference_mode()
def run_sample(model, tokenizer, device: str, sample: dict, cache_patch, max_new_tokens: int) -> dict:
    if cache_patch is not None:
        cache_patch.reset()
    inputs = tokenizer(sample["prompt"], return_tensors="pt", add_special_tokens=True).to(device)
    prompt_len = int(inputs.input_ids.shape[1])
    start = time.time()
    output = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
    )
    prediction = tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True).strip()
    answers = sample["expected_answer"] if isinstance(sample["expected_answer"], list) else [sample["expected_answer"]]
    score = sum(answer.lower() in prediction.lower() for answer in answers) / len(answers)
    return {
        "prediction": prediction, "reference_answer": sample["expected_answer"],
        "score": score, "exact_match": bool(score == 1.0),
        "prompt_tokens": prompt_len, "generated_tokens": int(output.shape[1] - prompt_len),
        "runtime_seconds": round(time.time() - start, 4),
    }


def write_summary(path: Path, metadata: dict, records_path: Path, completed: dict, expected_ids: list[str]) -> None:
    missing = [sid for sid in expected_ids if sid not in completed]
    data = dict(metadata)
    data.update({
        "records_file": str(records_path), "completed_samples": len(completed),
        "expected_samples": len(expected_ids), "missing_sample_ids": missing,
        "complete": not missing,
        "average_score": (sum(record["score"] for record in completed.values()) / len(completed)) if completed else None,
    })
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True, default=str) + "\n", encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default="blockgtq")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--context-lengths", type=int, nargs="+", default=[4096, 8192, 16384])
    parser.add_argument("--depths", type=float, nargs="+", default=list(DEFAULT_DEPTHS))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--trial-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--make-manifest-only", action="store_true")
    parser.add_argument("--overwrite-manifest", action="store_true")
    parser.add_argument("--results-dir", default=str(ROOT / "results" / "niah"))
    parser.add_argument("--out-tag", required=True)
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--calib-cache", default=str(DEFAULT_CALIB_CACHE))
    parser.add_argument("--k-bits", type=float, default=2.0)
    parser.add_argument("--v-bits", type=int, default=2)
    parser.add_argument("--allocation-seed", type=int, default=42)
    parser.add_argument("--calib-seed", type=int, default=42)
    parser.add_argument("--rotation-threshold", type=int, default=1)
    parser.add_argument("--min-bits", type=int, default=1)
    parser.add_argument("--max-bits", type=int, default=8)
    parser.add_argument("--cache-block-size", type=int, default=128)
    parser.add_argument("--recent-window", type=int, default=0)
    parser.add_argument("--n-sink-token", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=30)
    return parser.parse_args()


def main():
    args = parse_args()
    args.method = canonical_method(args.method)
    if args.method not in METHOD_LABELS:
        raise ValueError(f"unsupported method {args.method!r}")
    if args.k_bits != 2.0 or args.v_bits != 2:
        raise ValueError("the fair NIAH suite is fixed at K=2.0 bit/d and V=2 bit")
    if (args.cache_block_size, args.recent_window, args.n_sink_token) != (128, 0, 0):
        raise ValueError("the fair NIAH suite requires block_size=128, recent_window=0, sink=0")
    if any(not 0 <= depth <= 1 for depth in args.depths):
        raise ValueError("needle depths must be in [0, 1]")
    torch.manual_seed(args.allocation_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.allocation_seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    manifest_path = Path(args.manifest)
    manifest = make_manifest(manifest_path, tokenizer, args.tasks, args.context_lengths,
                             args.depths, args.trial_seeds, args.overwrite_manifest)
    if args.make_manifest_only:
        print(f"Saved/validated manifest {manifest_path} ({len(manifest['records'])} samples)", flush=True)
        return
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    records_path = results_dir / f"{args.out_tag}.jsonl"
    summary_path = results_dir / f"{args.out_tag}.json"
    log_path = Path(args.log_file) if args.log_file else results_dir / f"{args.out_tag}.log"
    completed = load_completed(records_path)
    expected_ids = [sample["sample_id"] for sample in manifest["records"]]
    if set(completed) - set(expected_ids):
        raise ValueError("existing JSONL contains samples outside this manifest")
    def log(message: str) -> None:
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, trust_remote_code=True,
        local_files_only=True, attn_implementation="sdpa",
    ).to(args.device).eval()
    model_info = get_model_metadata(model, config)
    rope_pairs = rope_split_half_pairs(model_info["head_dim"])
    if rope_pairs != [(index, index + 64) for index in range(64)]:
        raise AssertionError("Llama RoPE is not the expected split-half (i, i+64) layout")
    patch, quantizer_metadata = None, {}
    if args.method in QUANTIZED_METHODS:
        patch, quantizer_metadata = build_blockgtq_cache_patch(args, model, model_info)
        validate_quantizer_metadata(quantizer_metadata, args.method)
    allocation_hash = config_hash({"method": args.method, "k_bits": args.k_bits,
                                   "v_bits": args.v_bits, "seed": args.allocation_seed,
                                   "allocations": quantizer_metadata.get("key_per_layer_head_allocation")})
    calibration_hash = config_hash({"cache": quantizer_metadata.get("calib_cache_sha256"),
                                   "seed": args.calib_seed})
    metadata = {
        "schema_version": 1, "method": args.method, "method_label": METHOD_LABELS[args.method],
        "model": args.model, "model_config": model_info,
        "tokenizer": {"class": tokenizer.__class__.__name__, "name_or_path": getattr(tokenizer, "name_or_path", None),
                      "chat_template_sha256": sha256_text(getattr(tokenizer, "chat_template", None))},
        "manifest": str(manifest_path), "manifest_sha256": sha256_file(manifest_path),
        "generation_params": {"do_sample": False, "use_cache": True, "max_new_tokens": args.max_new_tokens},
        "random_seeds": {"allocation_seed": args.allocation_seed, "calib_seed": args.calib_seed},
        "cache_block_size": args.cache_block_size, "recent_window": args.recent_window, "n_sink_token": args.n_sink_token,
        "K_target_bit_budget": args.k_bits if args.method in QUANTIZED_METHODS else None,
        "V_bit_width": args.v_bits if args.method in QUANTIZED_METHODS else None,
        "norm_dtype": "fp16", "fp_reconstruction_quality_path": args.method in QUANTIZED_METHODS,
        "actual_packed_cache": False, "rope_layout": "split_half", "rope_pairs": [list(pair) for pair in rope_pairs],
        "allocation_config_hash": allocation_hash, "calibration_config_hash": calibration_hash,
        "transformers_version": transformers.__version__, **quantizer_metadata,
    }
    log(f"[niah] method={args.method} samples={len(expected_ids)} completed={len(completed)}")
    try:
        for sample in manifest["records"]:
            if sample["sample_id"] in completed:
                continue
            result = run_sample(model, tokenizer, args.device, sample, patch, args.max_new_tokens)
            record = {"method": args.method, "task": sample["task"], "context_length": sample["context_length"],
                      "needle_depth": sample["needle_depth"], "trial_seed": sample["trial_seed"],
                      "sample_id": sample["sample_id"], "prompt_sha256": sample["prompt_sha256"],
                      "allocation_config_hash": allocation_hash, "calibration_config_hash": calibration_hash, **result}
            append_jsonl(records_path, record)
            completed[sample["sample_id"]] = record
            log(f"  [{args.method}] {sample['sample_id']} score={result['score']:.3f} t={result['runtime_seconds']:.1f}s")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        if patch is not None:
            stats = patch.stats()
            patch.remove()
            metadata["cache_patch_runtime_stats"] = stats
            if stats["flush_calls"] <= 0:
                raise RuntimeError("quantized run completed without a cache flush")
        metadata["cache_reset_per_sample"] = True
        write_summary(summary_path, metadata, records_path, completed, expected_ids)
    log(f"Saved {summary_path}")


if __name__ == "__main__":
    main()

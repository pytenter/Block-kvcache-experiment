from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

PROJECT_ROOT = Path("/data/zypan/kvarn-repro")
REPO = PROJECT_ROOT / "repos" / "KVarN"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(REPO))

from bench.aime_answer import extract_aime_answer, normalize_aime_reference
from vllm.model_executor.layers.quantization.kvarn.config import KVarNConfig

METHODS = {
    "fp16": {
        "cache_dtype": "auto",
        "metadata": "none",
        "dtype": "float16",
        "key_bits": 16,
        "value_bits": 16,
        "group_size": None,
        "block_size": None,
        "tile_bytes": None,
        "physical_bits_per_element": 16.0,
    },
    "k2v2_plain": {
        "cache_dtype": "kvarn_k2v2_g128_plain_fp16meta",
        "metadata": "FP16",
        "ablation": "K2V2 RTN baseline: no Hadamard, no VarN",
    },
    "k2v2_hadamard_only": {
        "cache_dtype": "kvarn_k2v2_g128_hadamard_only_fp16meta",
        "metadata": "FP16",
        "ablation": "K2V2 + Hadamard only",
    },
    "k2v2_varn_only": {
        "cache_dtype": "kvarn_k2v2_g128_varn_only_fp16meta",
        "metadata": "FP16",
        "ablation": "K2V2 + VarN only",
    },
    "k2v2_kvarn": {
        "cache_dtype": "kvarn_k2v2_g128_kvarn_fp16meta",
        "metadata": "FP16",
        "ablation": "K2V2 + Hadamard + VarN",
    },
}


def git_out(repo: Path, args: list[str]) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    except Exception:
        return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str | None) -> str | None:
    if text is None:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_rows(path: Path, max_samples: int | None) -> list[tuple[int, dict[str, Any]]]:
    rows: list[tuple[int, dict[str, Any]]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append((idx, row))
            if max_samples is not None and len(rows) >= max_samples:
                break
    return rows


def build_prompt(tokenizer, problem: str) -> str:
    messages = [{"role": "user", "content": problem}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def completed_records(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("success") is True:
            out[str(row["run_key"])] = row
    return out


def append_record(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_unique_records(path: Path, ordered: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for record in ordered:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(path)


def method_metadata(method: str) -> dict[str, Any]:
    spec = dict(METHODS[method])
    cache_dtype = spec["cache_dtype"]
    if cache_dtype.startswith("kvarn_"):
        cfg = KVarNConfig.from_cache_dtype(cache_dtype, head_dim=128)
        spec.update({
            "key_bits": cfg.key_bits,
            "value_bits": cfg.value_bits,
            "group_size": cfg.group,
            "block_size": cfg.group,
            "tile_bytes": cfg.tile_bytes_aligned,
            "logical_tile_bytes": cfg.logical_tile_bytes,
            "physical_bits_per_element": cfg.physical_bits_per_element,
            "logical_bits_per_element": cfg.logical_bits_per_element,
            "metadata_scale_dtype": cfg.metadata_scale_dtype,
            "metadata_zero_point_dtype": cfg.metadata_zero_point_dtype,
            "metadata_format": cfg.metadata_format,
            "hadamard_enabled": cfg.hadamard_enabled,
            "varn_enabled": cfg.varn_enabled,
            "sinkhorn_iters": cfg.sinkhorn_iters,
            "effective_sinkhorn_iters": cfg.effective_sinkhorn_iters,
            "method_family": cfg.method_family,
            "k_quant_granularity": cfg.k_quant_granularity,
            "v_quant_granularity": cfg.v_quant_granularity,
            "theoretical_body_bits_per_element": cfg.theoretical_body_bits_per_element,
            "metadata_bits_per_element": cfg.metadata_bits_per_element,
        })
    else:
        spec.update({
            "metadata_scale_dtype": None,
            "metadata_zero_point_dtype": None,
            "metadata_format": None,
            "logical_tile_bytes": None,
            "logical_bits_per_element": 16.0,
            "hadamard_enabled": False,
            "varn_enabled": False,
            "sinkhorn_iters": 0,
            "effective_sinkhorn_iters": 0,
            "method_family": "fp16",
            "k_quant_granularity": "fp16",
            "v_quant_granularity": "fp16",
            "theoretical_body_bits_per_element": 16.0,
            "metadata_bits_per_element": 0.0,
        })
    return spec


def make_record(
    benchmark: str,
    dataset_index: int,
    sample: dict[str, Any],
    method: str,
    seed: int,
    prompt: str,
) -> dict[str, Any]:
    sample_id = str(sample.get("sample_id", f"{benchmark}_{dataset_index:02d}"))
    return {
        "benchmark": benchmark,
        "sample_id": sample_id,
        "dataset_index": dataset_index,
        "run_key": f"{benchmark}:{method}:{seed}:{sample_id}",
        "problem": sample.get("problem"),
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest() if prompt else None,
        "reference_answer": sample.get("reference_answer") or sample.get("answer"),
        "method": method,
        "cache_dtype": METHODS[method]["cache_dtype"],
        "seed": seed,
        "raw_prediction": None,
        "extracted_answer": None,
        "is_correct": False,
        "correct": False,
        "parse_status": None,
        "parse_source": None,
        "terminal_status": None,
        "prompt_tokens": None,
        "generated_tokens": None,
        "total_tokens": None,
        "finish_reason": None,
        "stop_reason": None,
        "wall_time_seconds": None,
        "runtime_seconds": None,
        "tokens_per_second": None,
        "peak_gpu_memory_mb": None,
        "generation_parameters": None,
        "contains_think_open": False,
        "contains_think_close": False,
        "contains_boxed": False,
        "success": False,
        "error_type": None,
        "error": None,
        "traceback": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["aime24", "aime25"], required=True)
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models" / "Qwen3-4B")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", "--max-tokens", dest="max_tokens", type=int, default=32768)
    parser.add_argument("--max-model-len", type=int, default=33792)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.samples_output.parent.mkdir(parents=True, exist_ok=True)
    spec = method_metadata(args.method)
    rows = load_rows(args.dataset, args.max_samples)
    started = time.perf_counter()
    generation = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "do_sample": args.temperature > 0,
        "max_new_tokens": args.max_tokens,
        "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len,
        "seed": args.seed,
        "repetition_penalty": None,
        "stop": None,
    }
    summary: dict[str, Any] = {
        "benchmark": args.benchmark,
        "method": args.method,
        "cache_dtype": spec["cache_dtype"],
        "seed": args.seed,
        "model_path": str(args.model),
        "dataset_path": str(args.dataset),
        "dataset_sha256": sha256_file(args.dataset),
        "runner_path": str(Path(__file__).resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "outer_commit": git_out(PROJECT_ROOT, ["rev-parse", "HEAD"]),
        "inner_kvarn_commit": git_out(REPO, ["rev-parse", "HEAD"]),
        "inner_kvarn_branch": git_out(REPO, ["branch", "--show-current"]),
        "CUDA_DEVICE_ORDER": os.environ.get("CUDA_DEVICE_ORDER"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "visible_cuda_device": 0 if torch.cuda.is_available() else None,
        "torch_dtype": spec.get("dtype", "float16"),
        "attention_backend": "vllm default for fp16; KVarN backend for kvarn_* cache_dtype",
        "key_bits": spec.get("key_bits"),
        "value_bits": spec.get("value_bits"),
        "block_size": spec.get("block_size"),
        "group_size": spec.get("group_size"),
        "metadata": spec.get("metadata"),
        "metadata_scale_dtype": spec.get("metadata_scale_dtype"),
        "metadata_zero_point_dtype": spec.get("metadata_zero_point_dtype"),
        "metadata_format": spec.get("metadata_format"),
        "physical_bits_per_element": spec.get("physical_bits_per_element"),
        "logical_bits_per_element": spec.get("logical_bits_per_element"),
        "hadamard_enabled": spec.get("hadamard_enabled"),
        "varn_enabled": spec.get("varn_enabled"),
        "effective_sinkhorn_iters": spec.get("effective_sinkhorn_iters"),
        "method_family": spec.get("method_family"),
        "k_quant_granularity": spec.get("k_quant_granularity"),
        "v_quant_granularity": spec.get("v_quant_granularity"),
        "generation_parameters": generation,
        "tokenizer_chat_template_used": True,
        "chat_template_kwargs": {"add_generation_prompt": True, "enable_thinking": True},
        "max_input_tokens": None,
        "max_samples": args.max_samples,
        "sample_count": len(rows),
        "sample_ids": [row.get("sample_id", idx) for idx, row in rows],
        "start_time": iso_now(),
        "end_time": None,
        "elapsed_seconds": None,
        "success_count": 0,
        "failure_count": 0,
        "correct_count": 0,
        "accuracy": None,
        "finish_reason_counts": {},
        "terminal_status_counts": {},
        "samples_output": str(args.samples_output),
        "error": None,
    }

    done = completed_records(args.samples_output)
    records = dict(done)
    tokenizer = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=True)
        summary["tokenizer_path"] = str(args.model)
        summary["tokenizer_name_or_path"] = getattr(tokenizer, "name_or_path", None)
        summary["tokenizer_class"] = tokenizer.__class__.__name__
        summary["chat_template_sha256"] = sha256_text(getattr(tokenizer, "chat_template", None))
        prompt_info = []
        for idx, row in rows:
            sample_id = str(row.get("sample_id", f"{args.benchmark}_{idx:02d}"))
            key = f"{args.benchmark}:{args.method}:{args.seed}:{sample_id}"
            if key in done:
                continue
            problem = row.get("problem")
            if not problem:
                rec = make_record(args.benchmark, idx, row, args.method, args.seed, "")
                rec.update({"terminal_status": "error", "error": "sample has no problem field"})
                append_record(args.samples_output, rec)
                records[key] = rec
                continue
            prompt = build_prompt(tokenizer, problem)
            if str(row.get("reference_answer") or row.get("answer")) in prompt:
                raise ValueError(f"sample {idx} reference answer appears in prompt")
            prompt_tokens = len(tokenizer(prompt).input_ids)
            if prompt_tokens + args.max_tokens > args.max_model_len:
                raise ValueError(
                    f"sample {idx} needs prompt_tokens({prompt_tokens}) + "
                    f"max_new_tokens({args.max_tokens}) > max_model_len({args.max_model_len})"
                )
            prompt_info.append((idx, row, prompt, prompt_tokens))
        if prompt_info:
            summary["max_input_tokens"] = max(p for _, _, _, p in prompt_info)
        params = SamplingParams(
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            seed=args.seed,
        )
        llm_kwargs = {
            "model": str(args.model),
            "dtype": spec.get("dtype", "float16"),
            "kv_cache_dtype": spec["cache_dtype"],
            "trust_remote_code": True,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_model_len": args.max_model_len,
            "enforce_eager": True,
        }
        if spec["cache_dtype"].startswith("kvarn_"):
            llm_kwargs["block_size"] = 128
        llm = LLM(**llm_kwargs)
        for start_i in range(0, len(prompt_info), args.batch_size):
            chunk = prompt_info[start_i:start_i + args.batch_size]
            chunk_prompts = [p for _, _, p, _ in chunk]
            try:
                batch_started = time.perf_counter()
                outputs = llm.generate(chunk_prompts, params)
                batch_elapsed = time.perf_counter() - batch_started
                per_sample_runtime = batch_elapsed / len(outputs) if outputs else None
                for (idx, row, prompt, prompt_tokens), out_obj in zip(chunk, outputs):
                    out = out_obj.outputs[0]
                    raw = out.text or ""
                    parse = extract_aime_answer(raw)
                    ref = normalize_aime_reference(row.get("reference_answer") or row.get("answer"))
                    is_correct = parse.answer == ref
                    gen_tokens = len(out.token_ids)
                    rec = make_record(args.benchmark, idx, row, args.method, args.seed, prompt)
                    finish_reason = out.finish_reason
                    terminal = "parse_failure" if parse.status == "parse_failure" else (finish_reason or "stop")
                    rec.update({
                        "raw_prediction": raw,
                        "extracted_answer": parse.answer,
                        "is_correct": is_correct,
                        "correct": is_correct,
                        "parse_status": parse.status,
                        "parse_source": parse.source,
                        "terminal_status": terminal,
                        "prompt_tokens": prompt_tokens,
                        "generated_tokens": gen_tokens,
                        "total_tokens": prompt_tokens + gen_tokens,
                        "finish_reason": finish_reason,
                        "stop_reason": getattr(out, "stop_reason", None),
                        "wall_time_seconds": per_sample_runtime,
                        "runtime_seconds": per_sample_runtime,
                        "tokens_per_second": gen_tokens / per_sample_runtime if per_sample_runtime else None,
                        "peak_gpu_memory_mb": (
                            torch.cuda.max_memory_allocated() / (1024 * 1024)
                            if torch.cuda.is_available() else None
                        ),
                        "generation_parameters": generation,
                        "contains_think_open": "<think>" in raw,
                        "contains_think_close": "</think>" in raw,
                        "contains_boxed": "\\boxed{" in raw or "boxed{" in raw,
                        "success": True,
                    })
                    append_record(args.samples_output, rec)
                    records[rec["run_key"]] = rec
            except Exception as exc:
                chunk_trace = traceback.format_exc()
                for idx, row, prompt, prompt_tokens in chunk:
                    rec = make_record(args.benchmark, idx, row, args.method, args.seed, prompt)
                    rec.update({
                        "prompt_tokens": prompt_tokens,
                        "generation_parameters": generation,
                        "terminal_status": "error",
                        "error_type": type(exc).__name__,
                        "error": repr(exc),
                        "traceback": chunk_trace,
                    })
                    append_record(args.samples_output, rec)
                    records[rec["run_key"]] = rec
    except Exception as exc:
        summary["error"] = repr(exc)
        summary["traceback"] = traceback.format_exc()
        for idx, row in rows:
            sample_id = str(row.get("sample_id", f"{args.benchmark}_{idx:02d}"))
            key = f"{args.benchmark}:{args.method}:{args.seed}:{sample_id}"
            if key in records:
                continue
            prompt = ""
            try:
                prompt = build_prompt(tokenizer, row.get("problem") or "") if tokenizer else (row.get("problem") or "")
            except Exception:
                prompt = row.get("problem") or ""
            rec = make_record(args.benchmark, idx, row, args.method, args.seed, prompt)
            rec.update({
                "generation_parameters": generation,
                "terminal_status": "error",
                "error_type": type(exc).__name__,
                "error": repr(exc),
                "traceback": summary["traceback"],
            })
            append_record(args.samples_output, rec)
            records[key] = rec
    finally:
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        ordered = []
        for idx, row in rows:
            sample_id = str(row.get("sample_id", f"{args.benchmark}_{idx:02d}"))
            key = f"{args.benchmark}:{args.method}:{args.seed}:{sample_id}"
            if key in records:
                ordered.append(records[key])
        write_unique_records(args.samples_output, ordered)
        finish_counts: dict[str, int] = {}
        terminal_counts: dict[str, int] = {}
        for rec in ordered:
            finish_counts[str(rec.get("finish_reason"))] = finish_counts.get(str(rec.get("finish_reason")), 0) + 1
            terminal_counts[str(rec.get("terminal_status"))] = terminal_counts.get(str(rec.get("terminal_status")), 0) + 1
        summary["end_time"] = iso_now()
        summary["elapsed_seconds"] = time.perf_counter() - started
        summary["success_count"] = sum(1 for r in ordered if r.get("success"))
        summary["failure_count"] = len(rows) - summary["success_count"]
        summary["correct_count"] = sum(1 for r in ordered if r.get("success") and r.get("is_correct"))
        summary["accuracy"] = summary["correct_count"] / len(rows) if rows else None
        summary["finish_reason_counts"] = finish_counts
        summary["terminal_status_counts"] = terminal_counts
        summary["length_and_wrong"] = sum(1 for r in ordered if r.get("finish_reason") == "length" and not r.get("is_correct"))
        summary["length_and_correct"] = sum(1 for r in ordered if r.get("finish_reason") == "length" and r.get("is_correct"))
        summary["stop_and_wrong"] = sum(1 for r in ordered if r.get("finish_reason") == "stop" and not r.get("is_correct"))
        summary["stop_and_correct"] = sum(1 for r in ordered if r.get("finish_reason") == "stop" and r.get("is_correct"))
        summary["samples"] = ordered
        args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({
            "benchmark": args.benchmark,
            "method": args.method,
            "seed": args.seed,
            "rows": len(ordered),
            "success_count": summary["success_count"],
            "failure_count": summary["failure_count"],
            "correct_count": summary["correct_count"],
            "accuracy": summary["accuracy"],
            "output": str(args.output),
        }, indent=2, ensure_ascii=False))
        if summary["failure_count"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

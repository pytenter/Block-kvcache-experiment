from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import vllm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

PROJECT_ROOT = Path("/data/zypan/kvarn-repro")
REPO = PROJECT_ROOT / "repos" / "KVarN"
sys.path.insert(0, str(REPO))

from vllm.model_executor.layers.quantization.kvarn.config import KVarNConfig

METHODS = {
    "fp16": {
        "cache_dtype": "auto",
        "metadata": "none",
        "dtype": "float16",
        "key_bits": 16,
        "value_bits": 16,
        "group_size": None,
        "tile_bytes": None,
        "physical_bits_per_element": 16.0,
    },
    "k4v2": {"cache_dtype": "kvarn_k4v2_g128", "metadata": "original"},
    "k2v2_fp16meta": {"cache_dtype": "kvarn_k2v2_g128_fp16meta", "metadata": "FP16"},
    "k2v2_fp8meta": {"cache_dtype": "kvarn_k2v2_g128_fp8meta", "metadata": "FP8 candidate"},
}
BASELINE_COMMIT = "7586257f1c632e63187bfacbbe21ccb51540f7b3"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "Qwen3-4B"
DEFAULT_DATASET = PROJECT_ROOT / "datasets" / "math500" / "test.jsonl"
DEFAULT_RESULTS = PROJECT_ROOT / "results" / "math500_50"
DEFAULT_LOGS = PROJECT_ROOT / "logs" / "math500_50"


def git_out(args: list[str]) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()
    except Exception:
        return None


def git_out_root(args: list[str]) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(PROJECT_ROOT), *args], text=True).strip()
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


def load_rows(
    path: Path,
    max_samples: int | None,
    start_index: int = 0,
    end_index: int | None = None,
) -> list[tuple[int, dict[str, Any]]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if end_index is not None and idx >= end_index:
                break
            if idx < start_index or not line.strip():
                continue
            rows.append((idx, json.loads(line)))
            if end_index is None and max_samples is not None and len(rows) >= max_samples:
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


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def last_boxed(text: str) -> str | None:
    for marker in (r"\boxed", r"\fbox"):
        pos = text.rfind(marker)
        if pos < 0:
            continue
        brace = text.find("{", pos)
        if brace < 0:
            continue
        depth = 0
        for i in range(brace, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[brace + 1:i].strip()
    return None


def extract_answer(text: str) -> str:
    text = strip_think(text or "")
    boxed = last_boxed(text)
    if boxed:
        return boxed
    patterns = [
        r"(?:final answer|answer is|answer:)\s*([^\n]+)",
        r"therefore[,]?\s*([^\n]+)",
    ]
    for pat in patterns:
        matches = re.findall(pat, text, flags=re.I)
        if matches:
            return matches[-1].strip().rstrip(".$")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    return lines[-1].strip().rstrip(".$")


def normalize_answer(ans: str | None) -> str:
    s = ans or ""
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "")
    s = s.replace(" ", "").replace("\n", "")
    s = s.replace("$", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\pi", "pi")
    s = re.sub(r"[.。]+$", "", s)
    return s.lower()


def judge_correct(pred: str, reference: str | None) -> bool:
    p = normalize_answer(pred)
    r = normalize_answer(reference)
    return bool(p and r and (p == r or r in p or p in r))


def completed_records(path: Path) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("success") is True:
            out[int(row["dataset_index"])] = row
    return out


def write_unique_records(path: Path, ordered: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for record in ordered:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(path)


def load_debug_stats(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    configs = [e for e in events if e.get("event") == "config"]
    flushes = [e for e in events if e.get("event") == "flush"]
    stores = [e for e in events if e.get("event") == "store"]
    decodes = [e for e in events if e.get("event") == "decode"]
    source = (configs[:1] or flushes[:1] or [{}])[0]
    return {
        "path": str(path),
        "event_count": len(events),
        "config_event_count": len(configs),
        "flush_event_count": len(flushes),
        "store_event_count": len(stores),
        "decode_event_count": len(decodes),
        "quantized_tile_count": sum(int(e.get("quantized_tile_count_delta", 0)) for e in flushes),
        "packed_store_tile_count": sum(int(e.get("packed_store_tile_count_delta", 0)) for e in stores),
        "cache_dtype": source.get("cache_dtype"),
        "metadata_scale_dtype": source.get("metadata_scale_dtype"),
        "metadata_zero_point_dtype": source.get("metadata_zero_point_dtype"),
        "metadata_format": source.get("metadata_format"),
        "tile_bytes": source.get("tile_bytes"),
        "physical_bits_per_element": source.get("physical_bits_per_element"),
    }


def method_metadata(method: str) -> dict[str, Any]:
    spec = dict(METHODS[method])
    cache_dtype = spec["cache_dtype"]
    if cache_dtype.startswith("kvarn_"):
        cfg = KVarNConfig.from_cache_dtype(cache_dtype, head_dim=128)
        spec.update({
            "key_bits": cfg.key_bits,
            "value_bits": cfg.value_bits,
            "group_size": cfg.group,
            "tile_bytes": cfg.tile_bytes_aligned,
            "logical_tile_bytes": cfg.logical_tile_bytes,
            "physical_bits_per_element": cfg.physical_bits_per_element,
            "logical_bits_per_element": cfg.logical_bits_per_element,
            "metadata_scale_dtype": cfg.metadata_scale_dtype,
            "metadata_zero_point_dtype": cfg.metadata_zero_point_dtype,
            "metadata_format": cfg.metadata_format,
        })
    else:
        spec.setdefault("metadata_scale_dtype", None)
        spec.setdefault("metadata_zero_point_dtype", None)
        spec.setdefault("metadata_format", None)
        spec.setdefault("logical_tile_bytes", None)
        spec.setdefault("logical_bits_per_element", 16.0)
    return spec


def make_record(dataset_index: int, sample: dict[str, Any], method: str, prompt: str) -> dict[str, Any]:
    return {
        "sample_id": sample.get("sample_id", dataset_index),
        "dataset_index": dataset_index,
        "method": method,
        "cache_dtype": METHODS[method]["cache_dtype"],
        "problem": sample.get("problem") or sample.get("question"),
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "reference_answer": sample.get("answer"),
        "raw_prediction": None,
        "extracted_answer": None,
        "correct": False,
        "prompt_tokens": None,
        "generated_tokens": None,
        "finish_reason": None,
        "stop_reason": None,
        "seed": None,
        "generation_parameters": None,
        "contains_think_open": False,
        "contains_think_close": False,
        "contains_boxed": False,
        "runtime_seconds": None,
        "success": False,
        "error_type": None,
        "error": None,
        "traceback": None,
    }


def append_record(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--debug-stats-file", type=Path, default=None)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.samples_output.parent.mkdir(parents=True, exist_ok=True)
    spec = method_metadata(args.method)
    rows = load_rows(args.dataset, args.max_samples, args.start_index, args.end_index)
    branch = git_out(["branch", "--show-current"])
    inner_commit = git_out(["rev-parse", "HEAD"])
    outer_commit = git_out_root(["rev-parse", "HEAD"])
    start = iso_now()
    started = time.perf_counter()
    generation = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "do_sample": args.temperature > 0,
        "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len,
        "seed": args.seed,
    }
    summary: dict[str, Any] = {
        "method": args.method,
        "cache_dtype": spec["cache_dtype"],
        "model_path": str(args.model),
        "dataset_path": str(args.dataset),
        "dataset_sha256": sha256_file(args.dataset),
        "runner_path": str(Path(__file__).resolve()),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "outer_commit": outer_commit,
        "inner_kvarn_commit": inner_commit,
        "branch": branch,
        "commit": inner_commit,
        "baseline_commit": BASELINE_COMMIT,
        "CUDA_DEVICE_ORDER": os.environ.get("CUDA_DEVICE_ORDER"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "visible_cuda_device": 0 if torch.cuda.is_available() else None,
        "key_bits": spec.get("key_bits"),
        "value_bits": spec.get("value_bits"),
        "group_size": spec.get("group_size"),
        "tile_bytes": spec.get("tile_bytes"),
        "logical_tile_bytes": spec.get("logical_tile_bytes"),
        "metadata": spec.get("metadata"),
        "metadata_scale_dtype": spec.get("metadata_scale_dtype"),
        "metadata_zero_point_dtype": spec.get("metadata_zero_point_dtype"),
        "metadata_format": spec.get("metadata_format"),
        "physical_bits_per_element": spec.get("physical_bits_per_element"),
        "logical_bits_per_element": spec.get("logical_bits_per_element"),
        "dtype": spec.get("dtype", "float16"),
        "model_dtype": spec.get("dtype", "float16"),
        "metadata_status": spec.get("metadata_format") or spec.get("metadata"),
        "max_samples": args.max_samples,
        "start_index": args.start_index,
        "end_index": args.end_index,
        "sample_range": [rows[0][0], rows[-1][0]] if rows else [],
        "sample_selection": "dataset_index_range" if args.end_index is not None or args.start_index else "first_n_dataset_rows",
        "sample_ids": [row.get("sample_id", idx) for idx, row in rows],
        "generation_parameters": generation,
        "tokenizer_chat_template_used": True,
        "chat_template_kwargs": {"add_generation_prompt": True, "enable_thinking": True},
        "max_model_len": args.max_model_len,
        "tokenizer_name_or_path": None,
        "tokenizer_class": None,
        "chat_template_sha256": None,
        "start_time": start,
        "end_time": None,
        "elapsed_seconds": None,
        "success_count": 0,
        "failure_count": 0,
        "correct_count": 0,
        "accuracy": None,
        "samples_output": str(args.samples_output),
        "debug_stats": None,
        "error": None,
        "process_exit_code": None,
    }

    done = completed_records(args.samples_output)
    records = dict(done)
    pending = [(idx, row) for idx, row in rows if idx not in done]
    tokenizer = None
    llm = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=True)
        summary["tokenizer_name_or_path"] = getattr(tokenizer, "name_or_path", None)
        summary["tokenizer_class"] = tokenizer.__class__.__name__
        summary["chat_template_sha256"] = sha256_text(getattr(tokenizer, "chat_template", None))
        prompts = []
        prompt_info = []
        for idx, row in pending:
            problem = row.get("problem") or row.get("question")
            if not problem:
                rec = make_record(idx, row, args.method, "")
                rec["error"] = "sample has no problem/question field"
                append_record(args.samples_output, rec)
                records[idx] = rec
                continue
            prompt = build_prompt(tokenizer, problem)
            prompts.append(prompt)
            prompt_tokens = len(tokenizer(prompt).input_ids)
            if prompt_tokens + args.max_tokens > args.max_model_len:
                raise ValueError(
                    f"sample {idx} needs prompt_tokens({prompt_tokens}) + "
                    f"max_tokens({args.max_tokens}) > max_model_len({args.max_model_len})"
                )
            prompt_info.append((idx, row, prompt, prompt_tokens))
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
                    extracted = extract_answer(raw)
                    rec = make_record(idx, row, args.method, prompt)
                    rec.update({
                        "raw_prediction": raw,
                        "extracted_answer": extracted,
                        "correct": judge_correct(extracted, row.get("answer")),
                        "prompt_tokens": prompt_tokens,
                        "generated_tokens": len(out.token_ids),
                        "finish_reason": out.finish_reason,
                        "stop_reason": getattr(out, "stop_reason", None),
                        "seed": args.seed,
                        "generation_parameters": generation,
                        "contains_think_open": "<think>" in raw,
                        "contains_think_close": "</think>" in raw,
                        "contains_boxed": "\\boxed{" in raw,
                        "runtime_seconds": per_sample_runtime,
                        "success": True,
                    })
                    append_record(args.samples_output, rec)
                    records[idx] = rec
            except Exception as exc:
                chunk_error = repr(exc)
                chunk_traceback = traceback.format_exc()
                for idx, row, prompt, prompt_tokens in chunk:
                    rec = make_record(idx, row, args.method, prompt)
                    rec.update({
                        "prompt_tokens": prompt_tokens,
                        "seed": args.seed,
                        "generation_parameters": generation,
                        "error_type": type(exc).__name__,
                        "error": chunk_error,
                        "traceback": chunk_traceback,
                    })
                    append_record(args.samples_output, rec)
                    records[idx] = rec
    except Exception as exc:
        exc_traceback = traceback.format_exc()
        summary["error"] = repr(exc)
        summary["traceback"] = exc_traceback
        for idx, row in rows:
            if idx in records:
                continue
            problem = row.get("problem") or row.get("question") or ""
            prompt = build_prompt(tokenizer, problem) if tokenizer and problem else problem
            rec = make_record(idx, row, args.method, prompt)
            rec["seed"] = args.seed
            rec["generation_parameters"] = generation
            rec["error_type"] = type(exc).__name__
            rec["error"] = repr(exc)
            rec["traceback"] = exc_traceback
            append_record(args.samples_output, rec)
            records[idx] = rec
    finally:
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        summary["end_time"] = iso_now()
        summary["elapsed_seconds"] = time.perf_counter() - started
        ordered = [records[idx] for idx, _ in rows if idx in records]
        summary["success_count"] = sum(1 for r in ordered if r.get("success"))
        summary["failure_count"] = len(rows) - summary["success_count"]
        summary["correct_count"] = sum(1 for r in ordered if r.get("success") and r.get("correct"))
        summary["accuracy"] = (
            summary["correct_count"] / summary["success_count"]
            if summary["success_count"] else 0.0
        )
        summary["process_exit_code"] = 1 if summary["failure_count"] else 0
        write_unique_records(args.samples_output, ordered)
        summary["samples"] = ordered
        if args.debug_stats_file:
            summary["debug_stats"] = load_debug_stats(args.debug_stats_file)
        args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps({
            "method": args.method,
            "output": str(args.output),
            "samples_output": str(args.samples_output),
            "success_count": summary["success_count"],
            "failure_count": summary["failure_count"],
            "correct_count": summary["correct_count"],
            "accuracy": summary["accuracy"],
            "debug_stats": summary["debug_stats"],
        }, indent=2, ensure_ascii=False))
        if summary["failure_count"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

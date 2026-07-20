"""Unified LongBench-EN runner for Block-GTQ KV-cache quantization."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
BLOCKGTQ_ROOT = ROOT / "third_party" / "blockgtq"

sys.path.insert(0, str(BLOCKGTQ_ROOT))

from bench.longbench_config import LONGBENCH_PIN, MAX_NEW_TOKENS, PROMPT_TEMPLATES  # noqa: E402
from bench._longbench_scorer import _per_example_score, score_subtask  # noqa: E402
from blockgtq.unaccelerated import (  # noqa: E402
    build_unaccelerated_quantizers,
    patch_model_kv_buffered,
)


DEFAULT_MODEL = "/root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_DATA_DIR = ROOT / "data" / "LongBench" / "data"
DEFAULT_RESULTS_DIR = ROOT / "results" / "longbench" / "blockgtq"
DEFAULT_CALIB_CACHE = ROOT / "calib_caches" / "llama31_8b_instruct_wt2_test_2k.pt"
DEFAULT_SUBTASKS = (
    "qasper",
    "hotpotqa",
    "multifieldqa_en",
    "passage_retrieval_en",
)
DEFAULT_MAX_INPUT = 8192
_SKIP_CHAT = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}


class RunLogger:
    def __init__(self, log_file: Optional[Path]):
        self.log_file = log_file
        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            log_file.write_text("", encoding="utf-8")

    def __call__(self, message: str) -> None:
        print(message, flush=True)
        if self.log_file is not None:
            with self.log_file.open("a", encoding="utf-8") as handle:
                handle.write(message + "\n")


def load_subtask(data_dir: Path, subtask: str, max_samples: Optional[int] = None, offset: int = 0):
    fpath = Path(data_dir) / f"{subtask}.jsonl"
    if not fpath.exists():
        raise FileNotFoundError(
            f"Missing {fpath}. Set LONGBENCH_DATA_DIR or pass a data directory "
            "containing THUDM/LongBench <subtask>.jsonl files."
        )
    out = []
    with fpath.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index < offset:
                continue
            if max_samples is not None and len(out) >= max_samples:
                break
            out.append(json.loads(line))
    return out


def is_instruct_model(name) -> bool:
    lowered = str(name).lower()
    return ("instruct" in lowered) or ("r1-distill" in lowered) or ("-chat" in lowered)


def truncate_middle(prompt: str, tokenizer, max_tokens: int) -> str:
    toks = tokenizer.encode(prompt, add_special_tokens=False)
    if len(toks) <= max_tokens:
        return prompt
    half = max_tokens // 2
    return tokenizer.decode(toks[:half], skip_special_tokens=True) + tokenizer.decode(
        toks[-half:], skip_special_tokens=True
    )


def build_prompt(ex: dict, tokenizer, subtask: str, max_input: int, instruct_model: bool) -> str:
    raw = PROMPT_TEMPLATES[subtask].format(context=ex["context"], input=ex["input"])
    prompt = truncate_middle(raw, tokenizer, max_input)
    if instruct_model and subtask not in _SKIP_CHAT:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def get_git_commit(repo_path: Path) -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    return proc.stdout.strip()


def get_git_status(repo_path: Path) -> list[str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_path), "status", "--short"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return []
    return [line for line in proc.stdout.splitlines() if line]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_finite_tensor(name: str, tensor: torch.Tensor) -> None:
    if bool(torch.isfinite(tensor).all()):
        return
    nan_count = torch.isnan(tensor).sum().item()
    inf_count = torch.isinf(tensor).sum().item()
    raise ValueError(
        f"Non-finite tensor {name}: shape={tuple(tensor.shape)} dtype={tensor.dtype} "
        f"device={tensor.device} nan_count={nan_count} inf_count={inf_count}"
    )


def load_calibration_cache(path: Path, n_layers: int, n_kv_heads: int, head_dim: int) -> tuple[dict, dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing Block-GTQ calibration cache: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    calib_k = checkpoint["calib_k"]
    calib_q = checkpoint["calib_q"]
    if calib_k.shape[0] != n_layers or calib_q.shape[0] != n_layers:
        raise ValueError(
            f"calib cache layer count mismatch: k={tuple(calib_k.shape)} "
            f"q={tuple(calib_q.shape)} model_layers={n_layers}"
        )
    if calib_k.shape[1] != n_kv_heads or calib_k.shape[3] != head_dim:
        raise ValueError(
            f"calib cache n_kv/head_dim mismatch: k={tuple(calib_k.shape)} "
            f"model_nkv={n_kv_heads} model_head_dim={head_dim}"
        )
    if calib_q.shape[1] != n_kv_heads or calib_q.shape[3] != head_dim:
        raise ValueError(
            f"calib cache q shape mismatch: q={tuple(calib_q.shape)} "
            f"model_nkv={n_kv_heads} model_head_dim={head_dim}"
        )
    check_finite_tensor("calib_k", calib_k)
    check_finite_tensor("calib_q", calib_q)
    layer_data = {layer_idx: {"q": calib_q[layer_idx], "k": calib_k[layer_idx]} for layer_idx in range(n_layers)}
    metadata = {
        "calib_cache_path": str(path),
        "calib_cache_size_bytes": path.stat().st_size,
        "calib_cache_sha256": sha256_file(path),
        "calib_k_shape": list(calib_k.shape),
        "calib_q_shape": list(calib_q.shape),
    }
    return layer_data, metadata


def summarize_key_quantizers(k_quantizers) -> dict:
    aggregate = Counter()
    effective_bits = []
    first_head = None
    for layer_quantizers in k_quantizers:
        for quantizer in layer_quantizers:
            allocation = quantizer.bit_allocation
            check_finite_tensor("blockgtq.bit_allocation", allocation.float())
            aggregate.update(int(bit) for bit in allocation.tolist())
            effective_bits.append(float(quantizer.effective_bits_per_dim))
            if first_head is None:
                first_head = Counter(int(bit) for bit in allocation.tolist())
    return {
        "key_effective_bits_min": min(effective_bits),
        "key_effective_bits_max": max(effective_bits),
        "key_effective_bits_avg": sum(effective_bits) / len(effective_bits),
        "key_bit_allocation_histogram": dict(sorted(aggregate.items())),
        "key_first_layer_head0_histogram": dict(sorted((first_head or Counter()).items())),
    }


def build_blockgtq_cache_patch(args, model, model_metadata: dict) -> tuple[object, dict]:
    layer_data, calib_metadata = load_calibration_cache(
        Path(args.calib_cache),
        model_metadata["num_hidden_layers"],
        model_metadata["num_key_value_heads"],
        model_metadata["head_dim"],
    )
    k_quantizers, v_quantizers = build_unaccelerated_quantizers(
        layer_data,
        model_metadata["num_hidden_layers"],
        model_metadata["num_key_value_heads"],
        model_metadata["head_dim"],
        k_avg_bits=args.k_bits,
        v_bits=args.v_bits,
        rotation_threshold=args.rotation_threshold,
        min_bits=args.min_bits,
        max_bits=args.max_bits,
        device=args.device,
    )
    cache_patch = patch_model_kv_buffered(
        model,
        k_quantizers,
        v_quantizers,
        model_metadata["head_dim"],
        model_metadata["num_key_value_heads"],
        model_metadata["num_hidden_layers"],
        block_size=args.cache_block_size,
        recent_window=args.recent_window,
        n_sink_token=args.n_sink_token,
    )
    quantizer_metadata = summarize_key_quantizers(k_quantizers)
    quantizer_metadata.update(
        {
            **calib_metadata,
            "key_bits_requested": args.k_bits,
            "value_bits": args.v_bits,
            "value_quantizer": "TurboQuantMSE",
            "key_quantizer": "BlockGTQPipeline",
            "key_rope_block_dim": 2,
            "key_min_bits": args.min_bits,
            "key_max_bits": args.max_bits,
            "key_rotation_threshold": args.rotation_threshold,
            "calibration_post_rope": False,
            "cache_quantization_post_rope": True,
            "cache_patch": "patch_model_kv_buffered",
            "cache_creation": (
                "model.generate creates a fresh DynamicCache per sample; "
                "the Block-GTQ buffered hook is reset before every sample"
            ),
            "cache_rebuilt_per_sample": True,
            "past_key_values_reused_across_samples": False,
            "cache_block_size": args.cache_block_size,
            "recent_window": args.recent_window,
            "n_sink_token": args.n_sink_token,
        }
    )
    return cache_patch, quantizer_metadata


@torch.inference_mode()
def run_subtask(
    model,
    tokenizer,
    device,
    data_dir: Path,
    subtask: str,
    max_new: int,
    max_input: int,
    instruct_model: bool,
    logger: RunLogger,
    max_samples: Optional[int] = None,
    cache_patch: Optional[object] = None,
):
    dataset = load_subtask(data_dir, subtask, max_samples=max_samples)
    add_special = not (instruct_model and subtask not in _SKIP_CHAT)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    preds, refs = [], []
    samples = []
    all_classes = None
    t0 = time.time()
    for sample_idx, ex in enumerate(dataset):
        if cache_patch is not None:
            cache_patch.reset()
        prompt = build_prompt(ex, tokenizer, subtask, max_input, instruct_model)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=add_special).to(device)
        prompt_token_count = int(inputs.input_ids.shape[1])
        try:
            output = model.generate(
                **inputs,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=pad_id,
                use_cache=True,
            )
        except torch.cuda.OutOfMemoryError:
            logger(f"[oom] subtask={subtask} sample_idx={sample_idx}")
            torch.cuda.empty_cache()
            raise
        generated = tokenizer.decode(output[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)
        generated_token_count = int(output.shape[1] - inputs.input_ids.shape[1])
        preds.append(generated)
        answers = list(ex["answers"])
        refs.append(answers)
        if all_classes is None and ex.get("all_classes"):
            all_classes = list(ex["all_classes"])
        per_example_score = _per_example_score(subtask, generated, answers, all_classes)
        samples.append(
            {
                "sample_index": sample_idx,
                "sample_id": ex.get("_id"),
                "dataset": ex.get("dataset", subtask),
                "input": ex.get("input"),
                "answers": answers,
                "prompt_tokens": prompt_token_count,
                "generated_tokens": generated_token_count,
                "prediction": generated,
                "score": round(100.0 * per_example_score, 6),
            }
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    score = score_subtask(subtask, preds, refs, all_classes=all_classes)
    score["wall_time_s"] = round(time.time() - t0, 1)
    score["samples"] = samples
    return score


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("fp16", "block_gtq"), default="block_gtq")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--subtasks",
        nargs="+",
        default=list(DEFAULT_SUBTASKS),
        choices=sorted(PROMPT_TEMPLATES),
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-input", type=int, default=DEFAULT_MAX_INPUT)
    parser.add_argument("--calib-cache", default=str(DEFAULT_CALIB_CACHE))
    parser.add_argument("--k-bits", type=float, default=2.0)
    parser.add_argument("--v-bits", type=int, default=2)
    parser.add_argument("--rotation-threshold", type=int, default=1)
    parser.add_argument("--min-bits", type=int, default=1)
    parser.add_argument("--max-bits", type=int, default=8)
    parser.add_argument("--cache-block-size", type=int, default=128)
    parser.add_argument("--recent-window", type=int, default=128)
    parser.add_argument("--n-sink-token", type=int, default=4)
    parser.add_argument("--out-tag", default=None)
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    run_started_at = time.time()
    data_dir = Path(os.environ.get("LONGBENCH_DATA_DIR", str(DEFAULT_DATA_DIR)))
    results_dir = Path(args.results_dir)
    results_dir.mkdir(exist_ok=True, parents=True)
    logger = RunLogger(Path(args.log_file) if args.log_file else None)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        local_files_only=True,
        attn_implementation="sdpa",
    ).to(args.device).eval()
    model_dtype = str(next(model.parameters()).dtype)
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    num_key_value_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
    model_metadata = {
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "gqa_groups": config.num_attention_heads // num_key_value_heads,
        "torch_dtype": model_dtype,
        "transformers_version": transformers.__version__,
    }
    generation_metadata = {
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "max_new_tokens_by_subtask": {subtask: MAX_NEW_TOKENS[subtask] for subtask in args.subtasks},
    }
    tokenizer_metadata = {
        "tokenizer_class": tokenizer.__class__.__name__,
        "tokenizer_name_or_path": getattr(tokenizer, "name_or_path", None),
        "chat_template_sha256": sha256_text(getattr(tokenizer, "chat_template", None)),
        "uses_chat_template": is_instruct_model(args.model),
        "skip_chat_subtasks": sorted(_SKIP_CHAT),
        "pad_token": tokenizer.pad_token,
        "eos_token": tokenizer.eos_token,
    }

    if model_metadata["num_hidden_layers"] != len(model.model.layers):
        raise ValueError(
            f"config layers={model_metadata['num_hidden_layers']} but model has {len(model.model.layers)} layers"
        )
    if config.num_attention_heads % num_key_value_heads != 0:
        raise ValueError(
            f"num_attention_heads={config.num_attention_heads} is not divisible by "
            f"num_key_value_heads={num_key_value_heads}"
        )

    method_label = "fp16"
    cache_patch = None
    blockgtq_metadata = {
        "blockgtq_commit": get_git_commit(BLOCKGTQ_ROOT),
        "blockgtq_local_changes": get_git_status(BLOCKGTQ_ROOT),
        "model_weights_modified": False,
        "projection_modules_wrapped": False,
        "calib_cache_path": None,
        "calib_cache_size_bytes": None,
        "calib_cache_sha256": None,
        "key_bits_requested": None,
        "value_bits": None,
        "value_quantizer": None,
        "key_quantizer": None,
        "key_rope_block_dim": None,
        "key_min_bits": None,
        "key_max_bits": None,
        "key_rotation_threshold": None,
        "calibration_post_rope": None,
        "cache_quantization_post_rope": None,
        "cache_patch": None,
        "cache_creation": "model.generate creates a fresh native cache per sample",
        "cache_rebuilt_per_sample": True,
        "past_key_values_reused_across_samples": False,
        "cache_block_size": None,
        "recent_window": None,
        "n_sink_token": None,
        **model_metadata,
    }
    if args.method == "block_gtq":
        cache_patch, quantizer_metadata = build_blockgtq_cache_patch(args, model, model_metadata)
        method_label = f"Block-GTQ-K{args.k_bits:g}V{args.v_bits}"
        blockgtq_metadata.update(quantizer_metadata)

    logger(
        f"[longbench] model={args.model} method={method_label} subtasks={args.subtasks} "
        f"max_input={args.max_input} max_samples={args.max_samples} pin={LONGBENCH_PIN}"
    )
    logger(
        f"[model] layers={model_metadata['num_hidden_layers']} "
        f"heads={model_metadata['num_attention_heads']} "
        f"kv_heads={model_metadata['num_key_value_heads']} "
        f"head_dim={model_metadata['head_dim']} dtype={model_dtype}"
    )
    if args.validate_only:
        logger("[validate] configuration, dtype, GQA, and cache reset contract passed")
        if cache_patch is not None:
            cache_patch.remove()
        return

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(torch.device(args.device))

    try:
        subtask_scores = {}
        for subtask in args.subtasks:
            score = run_subtask(
                model,
                tokenizer,
                args.device,
                data_dir,
                subtask,
                MAX_NEW_TOKENS[subtask],
                args.max_input,
                is_instruct_model(args.model),
                logger,
                max_samples=args.max_samples,
                cache_patch=cache_patch,
            )
            logger(f"  [{subtask}] {score['score']} ({score['metric']}, n={score['n']}) {score['wall_time_s']}s")
            subtask_scores[subtask] = score
        scores = [
            score["score"]
            for score in subtask_scores.values()
            if score["n"] > 0 and score["score"] == score["score"]
        ]
        avg = round(sum(scores) / max(len(scores), 1), 2) if scores else float("nan")
        logger(f"  -> avg_normalized = {avg}")
    finally:
        if cache_patch is not None:
            cache_patch.remove()

    timestamp = args.out_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = results_dir / f"longbench_{timestamp}.json"
    total_wall_time_s = round(time.time() - run_started_at, 1)
    cuda_peak_memory_allocated_bytes = None
    cuda_peak_memory_reserved_bytes = None
    if torch.cuda.is_available():
        cuda_device = torch.device(args.device)
        cuda_peak_memory_allocated_bytes = torch.cuda.max_memory_allocated(cuda_device)
        cuda_peak_memory_reserved_bytes = torch.cuda.max_memory_reserved(cuda_device)
    with out_json.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "model": args.model,
                "method": args.method,
                "method_label": method_label,
                "runner_sha256": sha256_file(Path(__file__).resolve()),
                "max_input": args.max_input,
                "max_samples": args.max_samples,
                "longbench_pin": LONGBENCH_PIN,
                "generation_params": generation_metadata,
                "tokenizer": tokenizer_metadata,
                "total_wall_time_s": total_wall_time_s,
                "cuda_peak_memory_allocated_bytes": cuda_peak_memory_allocated_bytes,
                "cuda_peak_memory_reserved_bytes": cuda_peak_memory_reserved_bytes,
                **blockgtq_metadata,
                "subtasks": subtask_scores,
                "avg_normalized": avg,
            },
            handle,
            indent=2,
            default=str,
        )
    logger(f"Saved {out_json}")


if __name__ == "__main__":
    main()

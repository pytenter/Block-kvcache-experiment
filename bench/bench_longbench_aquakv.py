"""LongBench-EN evaluation entry for AQUA-KV KV-cache compression.

This runner mirrors the vendored Block-GTQ LongBench protocol while swapping
only the KV cache implementation for AQUA-KV. It uses the same local data,
prompt templates, chat-template handling, middle truncation, generation
settings, scorer, and normalized averaging as the existing unified runners.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
BLOCKGTQ_ROOT = ROOT / "third_party" / "blockgtq"
AQUAKV_ROOT = ROOT / "third_party" / "aquakv"

sys.path.insert(0, str(BLOCKGTQ_ROOT))
sys.path.insert(0, str(AQUAKV_ROOT))

from bench.longbench_config import (  # noqa: E402
    LONGBENCH_PIN,
    MAX_NEW_TOKENS,
    PROMPT_TEMPLATES,
)
from bench._longbench_scorer import score_subtask  # noqa: E402
from LongBench.custom_cache import get_aqua_cache  # noqa: E402


DEFAULT_MODEL = "/root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_DATA_DIR = ROOT / "data" / "LongBench" / "data"
DEFAULT_RESULTS_DIR = ROOT / "results" / "longbench" / "aquakv"
DEFAULT_PREDICTORS_PATH = (
    ROOT
    / "results"
    / "aquakv"
    / "predictors"
    / "llama31_8b_wikitext2_n8_s2048_higgs2bit_smoke_fixed.pt"
)
DEFAULT_SUBTASKS = (
    "qasper",
    "multifieldqa_en",
    "hotpotqa",
    "2wikimqa",
    "gov_report",
    "trec",
    "passage_retrieval_en",
    "lcc",
)
DEFAULT_MAX_INPUT = 8192
PREFIX_SIZE = 4
RECENT_BUFFER_SIZE = 128
_SKIP_CHAT = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}


def load_subtask(data_dir: Path, subtask: str, max_samples: Optional[int] = None, offset: int = 0):
    fpath = Path(data_dir) / f"{subtask}.jsonl"
    if not fpath.exists():
        raise FileNotFoundError(
            f"Missing {fpath}. Set LONGBENCH_DATA_DIR or pass a data directory "
            "containing THUDM/LongBench <subtask>.jsonl files."
        )
    out = []
    with fpath.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < offset:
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
    except Exception as exc:
        print(f"[warn] failed to read git commit for {repo_path}: {exc}", file=sys.stderr)
        return None
    return proc.stdout.strip()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_finite_tensor(name: str, tensor: torch.Tensor) -> None:
    if bool(torch.isfinite(tensor).all()):
        return
    nan_count = torch.isnan(tensor).sum().item()
    inf_count = torch.isinf(tensor).sum().item()
    raise ValueError(
        f"Non-finite predictor tensor {name}: shape={tuple(tensor.shape)} "
        f"dtype={tensor.dtype} device={tensor.device} nan_count={nan_count} inf_count={inf_count}"
    )


def validate_predictor_module(name: str, module: torch.nn.Module) -> dict:
    if not hasattr(module, "weight") or not hasattr(module, "bias"):
        raise ValueError(f"{name} must be an nn.Linear-like module with weight and bias")
    check_finite_tensor(f"{name}.weight", module.weight.detach())
    check_finite_tensor(f"{name}.bias", module.bias.detach())
    return {
        "weight_shape": list(module.weight.shape),
        "bias_shape": list(module.bias.shape),
        "weight_dtype": str(module.weight.dtype),
        "bias_dtype": str(module.bias.dtype),
    }


def load_and_validate_predictors(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing AQUA-KV predictors checkpoint: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Predictor checkpoint must be a dict, got {type(checkpoint)}")
    if "key_predictors" not in checkpoint or "value_predictors" not in checkpoint:
        raise ValueError("Predictor checkpoint must contain key_predictors and value_predictors")
    key_predictors = checkpoint["key_predictors"]
    value_predictors = checkpoint["value_predictors"]
    expected_layers = list(range(1, 32))
    if sorted(key_predictors) != expected_layers:
        raise ValueError(f"Expected key predictor layers 1..31, got {sorted(key_predictors)}")
    if sorted(value_predictors) != expected_layers:
        raise ValueError(f"Expected value predictor layers 1..31, got {sorted(value_predictors)}")

    first_key = validate_predictor_module("key_predictors[1]", key_predictors[1])
    first_value = validate_predictor_module("value_predictors[1]", value_predictors[1])
    for layer_idx in expected_layers[1:]:
        validate_predictor_module(f"key_predictors[{layer_idx}]", key_predictors[layer_idx])
        validate_predictor_module(f"value_predictors[{layer_idx}]", value_predictors[layer_idx])

    size_bytes = path.stat().st_size
    digest = sha256_file(path)
    print("[aquakv] predictors")
    print(f"  path={path}")
    print(f"  size_bytes={size_bytes}")
    print(f"  sha256={digest}")
    print(f"  key_predictors={len(key_predictors)} layers={expected_layers[0]}..{expected_layers[-1]}")
    print(f"  value_predictors={len(value_predictors)} layers={expected_layers[0]}..{expected_layers[-1]}")
    print(
        f"  key[1] weight={first_key['weight_shape']} dtype={first_key['weight_dtype']} "
        f"bias={first_key['bias_shape']} dtype={first_key['bias_dtype']}"
    )
    print(
        f"  value[1] weight={first_value['weight_shape']} dtype={first_value['weight_dtype']} "
        f"bias={first_value['bias_shape']} dtype={first_value['bias_dtype']}"
    )
    return key_predictors, value_predictors, {
        "predictors_path": str(path),
        "predictors_sha256": digest,
        "predictors_size_bytes": size_bytes,
        "predictor_key_count": len(key_predictors),
        "predictor_value_count": len(value_predictors),
        "predictor_key_layers": expected_layers,
        "predictor_value_layers": expected_layers,
        "predictor_key_1": first_key,
        "predictor_value_1": first_value,
    }


def nominal_higgs_bits(edenn_d: int, edenn_n: int) -> float:
    return math.log2(edenn_n) / edenn_d


def build_aquakv_cache_factory(args, config, key_predictors, value_predictors) -> Callable[[], transformers.cache_utils.Cache]:
    def make_cache():
        return get_aqua_cache(
            torch.device(args.device),
            hadamard_groupsize=args.hadamard_groupsize,
            edenn_n=args.edenn_n,
            edenn_d=args.edenn_d,
            recent_buffer_size=RECENT_BUFFER_SIZE,
            prefix_size=PREFIX_SIZE,
            config=config,
            key_predictors=key_predictors,
            value_predictors=value_predictors,
            quantizer_type="higgs",
            not_quantize_first_layer=False,
        )

    return make_cache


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
    max_samples: Optional[int] = None,
    cache_factory: Optional[Callable[[], transformers.cache_utils.Cache]] = None,
):
    ds = load_subtask(data_dir, subtask, max_samples=max_samples)
    add_special = not (instruct_model and subtask not in _SKIP_CHAT)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    preds, refs = [], []
    all_classes = None
    t0 = time.time()
    for sample_idx, ex in enumerate(ds):
        prompt = build_prompt(ex, tokenizer, subtask, max_input, instruct_model)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=add_special).to(device)
        generate_kwargs = {
            "max_new_tokens": max_new,
            "do_sample": False,
            "pad_token_id": pad_id,
        }
        if cache_factory is not None:
            generate_kwargs["past_key_values"] = cache_factory()
            generate_kwargs["use_cache"] = True
        try:
            out = model.generate(**inputs, **generate_kwargs)
        except torch.cuda.OutOfMemoryError:
            print(f"[oom] subtask={subtask} sample_idx={sample_idx}", file=sys.stderr)
            torch.cuda.empty_cache()
            raise
        gen = tokenizer.decode(out[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)
        preds.append(gen)
        refs.append(list(ex["answers"]))
        if all_classes is None and ex.get("all_classes"):
            all_classes = list(ex["all_classes"])
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    sc = score_subtask(subtask, preds, refs, all_classes=all_classes)
    sc["wall_time_s"] = round(time.time() - t0, 1)
    return sc


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("fp16", "aquakv"), default="fp16")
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
    parser.add_argument("--predictors-path", default=str(DEFAULT_PREDICTORS_PATH))
    parser.add_argument("--edenn-d", type=int, default=2)
    parser.add_argument("--edenn-n", type=int, default=16)
    parser.add_argument("--hadamard-groupsize", type=int, default=1024)
    parser.add_argument("--out-tag", default=None)
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = Path(os.environ.get("LONGBENCH_DATA_DIR", str(DEFAULT_DATA_DIR)))
    results_dir = Path(args.results_dir)
    results_dir.mkdir(exist_ok=True, parents=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )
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
    instruct_model = is_instruct_model(args.model)

    aquakv_metadata = {
        "aquakv_commit": get_git_commit(AQUAKV_ROOT),
        "predictors_path": None,
        "predictors_sha256": None,
        "predictors_size_bytes": None,
        "predictor_key_count": None,
        "predictor_value_count": None,
        "edenn_d": None,
        "edenn_n": None,
        "hadamard_groupsize": None,
        "torch_dtype": "torch.float16",
        "compute_dtype": "torch.float16",
        "first_layer_quantization": None,
        "nominal_bits": None,
        "average_bits": None,
        "average_bits_note": None,
        "prefix_size": None,
        "recent_buffer_size": None,
    }
    cache_factory = None
    method_label = "fp16"
    if args.method == "aquakv":
        key_predictors, value_predictors, predictor_metadata = load_and_validate_predictors(
            Path(args.predictors_path)
        )
        cache_factory = build_aquakv_cache_factory(args, config, key_predictors, value_predictors)
        nominal_bits = nominal_higgs_bits(args.edenn_d, args.edenn_n)
        first_layer_bits = nominal_higgs_bits(2, 256)
        method_label = f"AQUA-KV-HIGGS-d{args.edenn_d}n{args.edenn_n}"
        aquakv_metadata.update(
            {
                **predictor_metadata,
                "edenn_d": args.edenn_d,
                "edenn_n": args.edenn_n,
                "hadamard_groupsize": args.hadamard_groupsize,
                "first_layer_quantization": (
                    "enabled: official get_aqua_cache uses HIGGS d=2,n=256 "
                    f"({first_layer_bits:.1f} bits/vector-dim) for layer 0; "
                    f"first {PREFIX_SIZE} prefix tokens remain unquantized"
                ),
                "nominal_bits": nominal_bits,
                "average_bits": None,
                "average_bits_note": (
                    "Nominal suffix residual quantization is log2(edenn_n)/edenn_d = "
                    f"{nominal_bits:.1f} bits per scalar for layers 1..31. Exact average bits "
                    "cannot be derived from this runner alone because AQUA-KV keeps prefix tokens and "
                    "the recent buffer unquantized, and layer 0 uses the official d=2,n=256 "
                    "first-layer quantizer."
                ),
                "prefix_size": PREFIX_SIZE,
                "recent_buffer_size": RECENT_BUFFER_SIZE,
            }
        )
        print("[aquakv] first_layer_quantization=HIGGS d=2,n=256; prefix tokens are unquantized")

    print(
        f"[longbench] model={args.model} method={method_label} subtasks={args.subtasks} "
        f"max_input={args.max_input} max_samples={args.max_samples} pin={LONGBENCH_PIN}"
    )

    subtask_scores = {}
    for subtask in args.subtasks:
        sc = run_subtask(
            model,
            tokenizer,
            args.device,
            data_dir,
            subtask,
            MAX_NEW_TOKENS[subtask],
            args.max_input,
            instruct_model,
            max_samples=args.max_samples,
            cache_factory=cache_factory,
        )
        print(f"  [{subtask}] {sc['score']} ({sc['metric']}, n={sc['n']}) {sc['wall_time_s']}s")
        subtask_scores[subtask] = sc

    scores = [
        score["score"]
        for score in subtask_scores.values()
        if score["n"] > 0 and score["score"] == score["score"]
    ]
    avg = round(sum(scores) / max(len(scores), 1), 2) if scores else float("nan")
    print(f"  -> avg_normalized = {avg}")

    ts = args.out_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = results_dir / f"longbench_{ts}.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "model": args.model,
                "method": args.method,
                "method_label": method_label,
                "max_input": args.max_input,
                "max_samples": args.max_samples,
                "longbench_pin": LONGBENCH_PIN,
                "transformers_version": transformers.__version__,
                **aquakv_metadata,
                "subtasks": subtask_scores,
                "avg_normalized": avg,
            },
            f,
            indent=2,
            default=str,
        )
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()

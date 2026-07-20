"""LongBench-EN evaluation entry for KVTuner KV-cache compression.

This runner intentionally mirrors the vendored Block-GTQ LongBench protocol in
``third_party/blockgtq/bench/bench_longbench.py`` while swapping only the KV
cache implementation. It reuses the same LongBench prompt/maxlen config and
scorer pinned to THUDM/LongBench @ 2e00731.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch
import transformers
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
BLOCKGTQ_ROOT = ROOT / "third_party" / "blockgtq"
KVTUNER_ROOT = ROOT / "third_party" / "kvtuner"
KVTUNER_FLEX_ROOT = KVTUNER_ROOT / "flexible_quant"

# Allow `python bench/bench_longbench_kvtuner.py ...` without installing either
# vendored project. The LongBench protocol modules are reused from Block-GTQ.
sys.path.insert(0, str(BLOCKGTQ_ROOT))
sys.path.insert(0, str(KVTUNER_FLEX_ROOT))

from bench.longbench_config import (  # noqa: E402
    LONGBENCH_PIN,
    MAX_NEW_TOKENS,
    PROMPT_TEMPLATES,
    SUBTASKS,
)
from bench._longbench_scorer import score_subtask  # noqa: E402
from flexible_quant.flexible_quantized_cache import (  # noqa: E402
    FlexibleQuantizedCacheConfig,
    FlexibleVanillaQuantizedCache,
)


DEFAULT_MODEL = "/root/autodl-tmp/models/meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_DATA_DIR = ROOT / "data" / "LongBench" / "data"
DEFAULT_RESULTS_DIR = ROOT / "results" / "longbench" / "kvtuner"
DEFAULT_KVTUNER_CONFIG = (
    KVTUNER_ROOT
    / "calibration_presets"
    / "Meta-Llama-3.1-8B-Instruct_kivi_KVTuner4_0.yaml"
)
DEFAULT_MAX_INPUT = 8192

# Subtasks where upstream pred.py skips the chat-template wrapper.
_SKIP_CHAT = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}


def load_subtask(data_dir, subtask, max_samples=None, offset=0):
    fpath = Path(data_dir) / f"{subtask}.jsonl"
    if not fpath.exists():
        raise FileNotFoundError(
            f"Missing {fpath}. Set $LONGBENCH_DATA_DIR or pass a data "
            "directory containing THUDM/LongBench <subtask>.jsonl files."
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


def is_instruct_model(name):
    n = str(name).lower()
    return ("instruct" in n) or ("r1-distill" in n) or ("-chat" in n)


def truncate_middle(prompt, tokenizer, max_tokens):
    """Keep first half + last half of tokens when too long (LongBench rule)."""
    toks = tokenizer.encode(prompt, add_special_tokens=False)
    if len(toks) <= max_tokens:
        return prompt
    half = max_tokens // 2
    return (
        tokenizer.decode(toks[:half], skip_special_tokens=True)
        + tokenizer.decode(toks[-half:], skip_special_tokens=True)
    )


def build_prompt(ex, tokenizer, subtask, max_input, instruct_model):
    raw = PROMPT_TEMPLATES[subtask].format(context=ex["context"], input=ex["input"])
    prompt = truncate_middle(raw, tokenizer, max_input)
    if instruct_model and subtask not in _SKIP_CHAT:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def validate_kvtuner_budget(config_path):
    with Path(config_path).open(encoding="utf-8") as f:
        per_layer_config = yaml.safe_load(f)
    if not isinstance(per_layer_config, dict):
        raise ValueError(f"KVTuner config must be a layer mapping: {config_path}")

    layer_ids = sorted(per_layer_config)
    expected = list(range(32))
    if layer_ids != expected:
        raise ValueError(
            f"KVTuner config must contain exactly layers 0..31, got {layer_ids}"
        )

    k_bits = []
    v_bits = []
    distribution = Counter()
    for layer_id in expected:
        layer_cfg = per_layer_config[layer_id]
        if not isinstance(layer_cfg, dict):
            raise ValueError(f"Layer {layer_id} config must be a mapping")
        if "nbits_key" not in layer_cfg or "nbits_value" not in layer_cfg:
            raise ValueError(
                f"Layer {layer_id} must contain nbits_key and nbits_value"
            )
        k_bit = layer_cfg["nbits_key"]
        v_bit = layer_cfg["nbits_value"]
        if not isinstance(k_bit, int) or not isinstance(v_bit, int):
            raise ValueError(f"Layer {layer_id} nbits_key/nbits_value must be ints")
        k_bits.append(k_bit)
        v_bits.append(v_bit)
        distribution[(k_bit, v_bit)] += 1

    average_k_bits = sum(k_bits) / len(k_bits)
    average_v_bits = sum(v_bits) / len(v_bits)
    average_kv_bits = (sum(k_bits) + sum(v_bits)) / (len(k_bits) + len(v_bits))
    distribution_json = {
        f"K{k}_V{v}": count for (k, v), count in sorted(distribution.items())
    }

    print("[kvtuner] budget")
    print(f"  layers={len(layer_ids)}")
    print(f"  average_k_bits={average_k_bits:.4f}")
    print(f"  average_v_bits={average_v_bits:.4f}")
    print(f"  average_kv_bits={average_kv_bits:.4f}")
    print(f"  distribution={distribution_json}")

    return {
        "layer_count": len(layer_ids),
        "average_k_bits": average_k_bits,
        "average_v_bits": average_v_bits,
        "average_kv_bits": average_kv_bits,
        "quantization_distribution": distribution_json,
    }


def get_git_commit(repo_path):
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


def build_kvtuner_cache_config(config_path, device):
    return FlexibleQuantizedCacheConfig(
        backend="vanilla",
        nbits_key=-1,
        nbits_value=-1,
        per_layer_quant=True,
        per_layer_config_path=str(config_path),
        residual_length=128,
        q_group_size=64,
        asym=True,
        axis_key=0,
        axis_value=1,
        device=device,
        compute_dtype=torch.float16,
    )


def build_kivi_cache_config(args):
    return FlexibleQuantizedCacheConfig(
        nbits_key=args.k_bits,
        nbits_value=args.v_bits,
        residual_length=args.residual_length,
        q_group_size=args.group_size,
        asym=True,
        axis_key=0,
        axis_value=1,
        device="cuda",
        per_layer_quant=False,
    )


def print_kivi_config(cache_config):
    average_kv_bits = (cache_config.nbits_key + cache_config.nbits_value) / 2
    print("[kivi] uniform KV cache")
    print(f"  K bits={cache_config.nbits_key}")
    print(f"  V bits={cache_config.nbits_value}")
    print(f"  average KV bits={average_kv_bits:.4f}")
    print(f"  residual length={cache_config.residual_length}")
    print(f"  group size={cache_config.q_group_size}")
    print(f"  axis key={cache_config.axis_key}")
    print(f"  axis value={cache_config.axis_value}")
    return average_kv_bits


def new_kvtuner_cache(cache_config):
    return FlexibleVanillaQuantizedCache(cache_config=cache_config)


@torch.inference_mode()
def run_subtask(
    model,
    tokenizer,
    device,
    data_dir,
    subtask,
    max_new,
    max_input,
    instruct_model,
    max_samples=None,
    cache_factory=None,
):
    ds = load_subtask(data_dir, subtask, max_samples=max_samples)
    add_special = not (instruct_model and subtask not in _SKIP_CHAT)
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    preds, refs = [], []
    all_classes = None
    t0 = time.time()
    for sample_idx, ex in enumerate(ds):
        prompt = build_prompt(ex, tokenizer, subtask, max_input, instruct_model)
        inputs = tokenizer(
            prompt, return_tensors="pt", add_special_tokens=add_special
        ).to(device)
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
        gen = tokenizer.decode(
            out[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
        preds.append(gen)
        refs.append(list(ex["answers"]))
        if all_classes is None and ex.get("all_classes"):
            all_classes = list(ex["all_classes"])

    sc = score_subtask(subtask, preds, refs, all_classes=all_classes)
    sc["wall_time_s"] = round(time.time() - t0, 1)
    return sc


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=("fp16", "kvtuner", "kivi"), default="fp16")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--subtasks",
        nargs="+",
        default=list(SUBTASKS),
        choices=sorted(PROMPT_TEMPLATES),
    )
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--max-input", type=int, default=DEFAULT_MAX_INPUT)
    ap.add_argument("--kvtuner-config", default=str(DEFAULT_KVTUNER_CONFIG))
    ap.add_argument("--k-bits", type=int, default=2)
    ap.add_argument("--v-bits", type=int, default=2)
    ap.add_argument("--residual-length", type=int, default=128)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--out-tag", default=None)
    ap.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    return ap.parse_args()


def main():
    args = parse_args()
    data_dir = Path(os.environ.get("LONGBENCH_DATA_DIR", str(DEFAULT_DATA_DIR)))
    results_dir = Path(args.results_dir)
    results_dir.mkdir(exist_ok=True, parents=True)

    kvtuner_metadata = {
        "kvtuner_commit": get_git_commit(KVTUNER_ROOT),
        "kvtuner_config_path": None,
        "k_bits": None,
        "v_bits": None,
        "average_k_bits": None,
        "average_v_bits": None,
        "average_kv_bits": None,
        "quantization_distribution": None,
        "residual_length": None,
        "q_group_size": None,
        "axis_key": None,
        "axis_value": None,
    }
    cache_factory = None
    if args.method == "kvtuner":
        config_path = Path(args.kvtuner_config)
        budget = validate_kvtuner_budget(config_path)
        cache_config = build_kvtuner_cache_config(config_path, args.device)
        cache_factory = lambda: new_kvtuner_cache(cache_config)
        kvtuner_metadata.update(
            {
                "kvtuner_config_path": str(config_path),
                "average_k_bits": budget["average_k_bits"],
                "average_v_bits": budget["average_v_bits"],
                "average_kv_bits": budget["average_kv_bits"],
                "quantization_distribution": budget["quantization_distribution"],
                "residual_length": cache_config.residual_length,
                "q_group_size": cache_config.q_group_size,
                "axis_key": cache_config.axis_key,
                "axis_value": cache_config.axis_value,
            }
        )
    elif args.method == "kivi":
        cache_config = build_kivi_cache_config(args)
        average_kv_bits = print_kivi_config(cache_config)
        cache_factory = lambda: new_kvtuner_cache(cache_config)
        kvtuner_metadata.update(
            {
                "k_bits": cache_config.nbits_key,
                "v_bits": cache_config.nbits_value,
                "average_kv_bits": average_kv_bits,
                "residual_length": cache_config.residual_length,
                "q_group_size": cache_config.q_group_size,
                "axis_key": cache_config.axis_key,
                "axis_value": cache_config.axis_value,
            }
        )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        local_files_only=True,
        attn_implementation="sdpa",
    ).to(args.device).eval()
    instruct_model = is_instruct_model(args.model)

    print(
        f"[longbench] model={args.model} method={args.method} "
        f"subtasks={args.subtasks} max_input={args.max_input} "
        f"max_samples={args.max_samples} pin={LONGBENCH_PIN}"
    )

    subtask_scores = {}
    for st in args.subtasks:
        sc = run_subtask(
            model,
            tokenizer,
            args.device,
            data_dir,
            st,
            MAX_NEW_TOKENS[st],
            args.max_input,
            instruct_model,
            max_samples=args.max_samples,
            cache_factory=cache_factory,
        )
        print(
            f"  [{st}] {sc['score']} ({sc['metric']}, n={sc['n']}) "
            f"{sc['wall_time_s']}s"
        )
        subtask_scores[st] = sc

    scores = [
        s["score"]
        for s in subtask_scores.values()
        if s["n"] > 0 and s["score"] == s["score"]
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
                "max_input": args.max_input,
                "max_samples": args.max_samples,
                "longbench_pin": LONGBENCH_PIN,
                "transformers_version": transformers.__version__,
                **kvtuner_metadata,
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

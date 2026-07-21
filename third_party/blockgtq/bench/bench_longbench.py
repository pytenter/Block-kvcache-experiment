"""LongBench-EN evaluation with selectable KV-cache quantization.

Public port of the research LongBench runner: uses
``blockgtq.unaccelerated.patch_model_kv`` (pure-torch Block-GTQ on K +
TurboQuant-MSE on V, applied as quantize-dequantize on the pre-RoPE
projections) plus the vendored LongBench config + scorer
(``bench/longbench_config``, ``bench/_longbench_scorer``, both from
THUDM/LongBench @ 2e00731, MIT).

The LongBench **data** is not bundled. Download ``data.zip`` from
huggingface.co/datasets/THUDM/LongBench, extract the per-subtask ``.jsonl``
files, and point ``$LONGBENCH_DATA_DIR`` at the directory.

Usage::

    LONGBENCH_DATA_DIR=/path/to/longbench/data CC=gcc \\
    python bench/bench_longbench.py \\
        --model meta-llama/Llama-3.1-8B-Instruct \\
        --calib-cache calib_caches/calib_Llama-3.1-8B.pt \\
        --k-bits 3 --v-bits 3 \\
        --subtasks qasper hotpotqa multifieldqa_en passage_retrieval_en

Calibration uses the pre-RoPE Q/K activations saved by
``examples/build_calib_cache.py`` (the patch quantizes the pre-RoPE k_proj
output, so the calibrate point matches the apply point). Pass ``--fp16`` to
score the uncompressed baseline.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Allow `python bench/bench_longbench.py ...` without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.longbench_config import (
    SUBTASKS, MAX_NEW_TOKENS, PROMPT_TEMPLATES, METRIC_NAMES,
    DEFAULT_INPUT_CAP, LONGBENCH_PIN,
)
from bench._longbench_scorer import score_subtask
from blockgtq.tq import (
    OutlierAwareTurboQuantMSE, TurboQuantFull, TurboQuantMSE,
)
from blockgtq.unaccelerated import (
    build_unaccelerated_quantizers, patch_model_kv,
    patch_model_kv_outlier_aware, unpatch_model_kv,
)

_LB_DATA_DIR = Path(os.environ.get(
    "LONGBENCH_DATA_DIR",
    str(Path(__file__).resolve().parent.parent / "longbench_data")))
RESULTS_DIR = Path(os.environ.get(
    "BLOCKGTQ_RESULTS_DIR",
    str(Path(__file__).resolve().parent.parent / "longbench_results")))
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

# Subtasks where upstream pred.py skips the chat-template wrapper.
_SKIP_CHAT = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}


class IdentityQuantizer:
    @torch.no_grad()
    def compress_decompress(self, x):
        return x


def load_subtask(subtask, max_samples=None, offset=0):
    fpath = _LB_DATA_DIR / f"{subtask}.jsonl"
    if not fpath.exists():
        raise FileNotFoundError(
            f"Missing {fpath}. Set $LONGBENCH_DATA_DIR to the directory of "
            f"<subtask>.jsonl files extracted from THUDM/LongBench data.zip.")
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
    n = name.lower()
    return ("instruct" in n) or ("r1-distill" in n) or ("-chat" in n)


def truncate_middle(prompt, tokenizer, max_tokens):
    """Keep first half + last half of tokens when too long (LongBench rule)."""
    toks = tokenizer.encode(prompt, add_special_tokens=False)
    if len(toks) <= max_tokens:
        return prompt
    half = max_tokens // 2
    return (tokenizer.decode(toks[:half], skip_special_tokens=True)
            + tokenizer.decode(toks[-half:], skip_special_tokens=True))


def build_prompt(ex, tokenizer, subtask, max_input, instruct_model):
    raw = PROMPT_TEMPLATES[subtask].format(context=ex["context"], input=ex["input"])
    prompt = truncate_middle(raw, tokenizer, max_input)
    if instruct_model and subtask not in _SKIP_CHAT:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True)
    return prompt


@torch.no_grad()
def run_subtask(model, tokenizer, device, subtask, max_new, max_input,
                instruct_model, max_samples=None):
    ds = load_subtask(subtask, max_samples=max_samples)
    add_special = not (instruct_model and subtask not in _SKIP_CHAT)
    pad_id = (tokenizer.pad_token_id if tokenizer.pad_token_id is not None
              else tokenizer.eos_token_id)
    preds, refs = [], []
    all_classes = None
    t0 = time.time()
    for ex in ds:
        prompt = build_prompt(ex, tokenizer, subtask, max_input, instruct_model)
        inputs = tokenizer(prompt, return_tensors="pt",
                           add_special_tokens=add_special).to(device)
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=pad_id)
        gen = tokenizer.decode(out[0][inputs.input_ids.shape[1]:],
                               skip_special_tokens=True)
        preds.append(gen)
        refs.append(list(ex["answers"]))
        if all_classes is None and ex.get("all_classes"):
            all_classes = list(ex["all_classes"])
    sc = score_subtask(subtask, preds, refs, all_classes=all_classes)
    sc["wall_time_s"] = round(time.time() - t0, 1)
    return sc


def build_uniform_tq_k_quantizers(n_layers, nkv, hd, k_bits, device):
    """Build the existing full-head uniform TQ-MSE quantizers for K."""
    dev = torch.device(device)
    return [
        [TurboQuantMSE(d=hd, bit_width=k_bits, seed=42 + hi, device=dev)
         for hi in range(nkv)]
        for _ in range(n_layers)
    ]


def build_uniform_tq_v_quantizers(n_layers, nkv, hd, v_bits, device):
    """Build the existing full-head uniform TQ-MSE quantizers for V."""
    dev = torch.device(device)
    return [
        [TurboQuantMSE(d=hd, bit_width=v_bits, seed=1000 + hi, device=dev)
         for hi in range(nkv)]
        for _ in range(n_layers)
    ]


def build_uniform_tq_quantizers(n_layers, nkv, hd, k_bits, v_bits, device):
    """Build the existing full-head uniform TQ-MSE quantizers for K and V."""
    return (
        build_uniform_tq_k_quantizers(n_layers, nkv, hd, k_bits, device),
        build_uniform_tq_v_quantizers(n_layers, nkv, hd, v_bits, device),
    )


def build_tq_prod_k_quantizers(n_layers, nkv, hd, k_bits, tq_seed, qjl_seed, device):
    """Build full-head TurboQuant-Prod quantizers for K only."""
    dev = torch.device(device)
    return [
        [TurboQuantFull(
            d=hd, bit_width=k_bits, seed=tq_seed + li * nkv + hi,
            qjl_seed=qjl_seed + li * nkv + hi, device=dev)
         for hi in range(nkv)]
        for li in range(n_layers)
    ]


def build_tq_prod_quantizers(n_layers, nkv, hd, k_bits, v_bits,
                             tq_seed, qjl_seed, device):
    """Build K=TurboQuant-Prod and V=TurboQuant-MSE quantizers."""
    return (
        build_tq_prod_k_quantizers(
            n_layers, nkv, hd, k_bits, tq_seed, qjl_seed, device),
        build_uniform_tq_v_quantizers(n_layers, nkv, hd, v_bits, device),
    )


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_outlier_indices(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data


def build_oa_tq_quantizers(n_layers, nkv, hd, outlier_indices,
                           outlier_bits, normal_bits, k_base_seed,
                           v_bits, device):
    """Build OA K layer quantizers and uniform TQ-MSE V quantizers."""
    dev = torch.device(device)
    kq = [
        OutlierAwareTurboQuantMSE(
            layer_idx=li, num_kv_heads=nkv, head_dim=hd,
            outlier_indices=outlier_indices, outlier_bits=outlier_bits,
            normal_bits=normal_bits, base_seed=k_base_seed, device=dev)
        for li in range(n_layers)
    ]
    vq = build_uniform_tq_v_quantizers(n_layers, nkv, hd, v_bits, device)
    return kq, vq


def build_identity_quantizers(n_layers, nkv):
    return [[IdentityQuantizer() for _ in range(nkv)] for _ in range(n_layers)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--method", choices=("fp16", "tq_mse", "tq_prod", "tq_oa_mse", "block_gtq"),
                    default="block_gtq",
                    help="KV-cache method (default: block_gtq).")
    ap.add_argument("--calib-cache", default=None,
                    help="Path to the .pt from examples/build_calib_cache.py "
                         "(required only for --method block_gtq).")
    ap.add_argument("--k-bits", type=float, default=3.0,
                    help="K bits/dim (uniform for tq_mse; average for block_gtq).")
    ap.add_argument("--v-bits", type=int, default=3)
    ap.add_argument("--outlier-indices-path", default=str(
        Path(__file__).resolve().parents[3]
        / "results/experiment_records/turboquant_oa_stage_a_20260721/outlier_indices.json"),
        help="Stage A outlier indices JSON; used only with --method tq_oa_mse.")
    ap.add_argument("--outlier-bits", type=int, default=4,
                    help="Outlier channel bit width; used only with --method tq_oa_mse.")
    ap.add_argument("--normal-bits", type=int, default=3,
                    help="Normal channel bit width; used only with --method tq_oa_mse.")
    ap.add_argument("--k-base-seed", type=int, default=42,
                    help="Base seed for OA K rotations; used only with --method tq_oa_mse.")
    ap.add_argument("--tq-target", choices=("kv", "k_only", "v_only"),
                    default="kv",
                    help="TQ-MSE quantization target; only valid with --method tq_mse.")
    ap.add_argument("--tq-seed", type=int, default=42,
                    help="Base seed for TurboQuant rotations in tq_prod.")
    ap.add_argument("--qjl-seed", type=int, default=1042,
                    help="Base seed for QJL projections in tq_prod.")
    ap.add_argument("--subtasks", nargs="+", default=list(SUBTASKS),
                    choices=sorted(PROMPT_TEMPLATES))
    ap.add_argument("--max-samples", type=int, default=None,
                    help="Cap samples per subtask (smoke / quick validation).")
    ap.add_argument("--max-input", type=int, default=DEFAULT_INPUT_CAP)
    ap.add_argument("--fp16", action="store_true",
                    help="Legacy alias for --method fp16.")
    ap.add_argument("--out-tag", default=None)
    args = ap.parse_args()

    selected_method = "fp16" if args.fp16 else args.method
    if selected_method == "block_gtq" and not args.calib_cache:
        ap.error("--calib-cache is required for --method block_gtq")
    if selected_method != "tq_mse" and args.tq_target != "kv":
        ap.error("--tq-target is only valid with --method tq_mse")
    if (selected_method == "tq_mse" and args.tq_target in ("kv", "k_only")
            and int(args.k_bits) != args.k_bits):
        ap.error("--method tq_mse requires integer --k-bits when quantizing K")
    if selected_method == "tq_prod" and int(args.k_bits) != args.k_bits:
        ap.error("--method tq_prod requires integer --k-bits")
    if selected_method == "tq_prod" and int(args.k_bits) < 2:
        ap.error("--method tq_prod requires --k-bits >= 2")

    if selected_method == "tq_oa_mse" and not args.outlier_indices_path:
        ap.error("--outlier-indices-path is required for --method tq_oa_mse")
    if selected_method == "tq_oa_mse" and (args.outlier_bits, args.normal_bits, args.v_bits) != (4, 3, 2):
        print("[warning] tq_oa_mse requested with non-Stage-B default bits; metadata will record the explicit values.")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, trust_remote_code=True,
        attn_implementation="sdpa").to(args.device).eval()
    cfg = model.config
    hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    nkv = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    n_layers = cfg.num_hidden_layers
    instruct_model = is_instruct_model(args.model)

    method = "fp16"
    hooks = None
    quantization_metadata = {}
    if selected_method == "tq_mse":
        k_bits = int(args.k_bits) if args.tq_target in ("kv", "k_only") else None
        kq = vq = None
        if args.tq_target in ("kv", "k_only"):
            kq = build_uniform_tq_k_quantizers(
                n_layers, nkv, hd, k_bits, args.device)
        if args.tq_target in ("kv", "v_only"):
            vq = build_uniform_tq_v_quantizers(
                n_layers, nkv, hd, args.v_bits, args.device)
        if args.tq_target == "k_only":
            vq = build_identity_quantizers(n_layers, nkv)
            method = f"TQ-MSE-K{k_bits}VFP16"
        elif args.tq_target == "v_only":
            kq = build_identity_quantizers(n_layers, nkv)
            method = f"TQ-MSE-KFP16V{args.v_bits}"
        else:
            method = f"TQ-MSE-K{k_bits}V{args.v_bits}"
        hooks = patch_model_kv(model, kq, vq, hd, nkv)
    elif selected_method == "tq_prod":
        k_bits = int(args.k_bits)
        kq, vq = build_tq_prod_quantizers(
            n_layers, nkv, hd, k_bits, args.v_bits,
            args.tq_seed, args.qjl_seed, args.device)
        hooks = patch_model_kv(model, kq, vq, hd, nkv)
        method = f"TurboQuant-Prod-K{k_bits}/MSE-V{args.v_bits}"
        quantization_metadata = {
            "key_quantizer": "TurboQuant-Prod",
            "key_total_bits": k_bits,
            "key_mse_bits": k_bits - 1,
            "key_qjl_bits": 1,
            "value_quantizer": "TurboQuant-MSE",
            "value_bits": args.v_bits,
            "simulation_mode": "FP reconstruct, not packed cache",
            "key_quantization_position": "pre-RoPE k_proj output",
            "value_quantization_position": "pre-RoPE v_proj output",
            "tq_seed_base": args.tq_seed,
            "qjl_seed_base": args.qjl_seed,
            "qjl_projection_dim": hd,
        }
        print("Key quantizer: TurboQuant-Prod")
        print(f"Key total bits: {k_bits}")
        print(f"Key MSE bits: {k_bits - 1}")
        print("Key QJL bits: 1")
        print("Value quantizer: TurboQuant-MSE")
        print(f"Value bits: {args.v_bits}")
        print("Simulation mode: FP reconstruct, not packed cache")
    elif selected_method == "tq_oa_mse":
        outlier_path = Path(args.outlier_indices_path)
        outlier_indices = load_outlier_indices(outlier_path)
        kq, vq = build_oa_tq_quantizers(
            n_layers, nkv, hd, outlier_indices,
            args.outlier_bits, args.normal_bits, args.k_base_seed,
            args.v_bits, args.device)
        hooks = patch_model_kv_outlier_aware(model, kq, vq, hd, nkv)
        method = OutlierAwareTurboQuantMSE.method_name
        key_nominal_bits = 3.5
        key_sim_bits = 3.5
        value_nominal_bits = float(args.v_bits)
        value_sim_bits = value_nominal_bits + 16 / 128
        quantization_metadata = {
            "method_name": method,
            "specification_provenance": "based on recovered/reported artifact specification",
            "official_reproduction": False,
            "official_reproduction_note": "not an unambiguous official reproduction",
            "outlier_indices_path": str(outlier_path),
            "outlier_indices_sha256": file_sha256(outlier_path),
            "outlier_bits": args.outlier_bits,
            "normal_bits": args.normal_bits,
            "value_bits": args.v_bits,
            "number_of_layers": n_layers,
            "number_of_kv_heads": nkv,
            "head_dim": hd,
            "indices_scope": "per-layer/per-KV-head static",
            "calibration_position": "pre-RoPE",
            "evaluation_position": "pre-RoPE",
            "base_seeds": {"k_base_seed": args.k_base_seed, "v_seed_base": 1000},
            "nominal_k_bits": key_nominal_bits,
            "simulated_k_bits_including_norms": key_sim_bits,
            "nominal_v_bits": value_nominal_bits,
            "simulated_v_bits_including_norm": value_sim_bits,
            "combined_bit_conventions": {
                "recovered_nominal_convention": (key_nominal_bits + value_nominal_bits) / 2,
                "including_value_fp16_norm": (key_nominal_bits + value_sim_bits) / 2,
                "including_key_and_value_fp16_norms": (key_sim_bits + value_sim_bits) / 2,
            },
            "simulation_only": True,
            "simulation_mode": "pre-RoPE FP reconstruction simulation",
            "packed_kv_cache": False,
            "fused_kernel": False,
            "speedup_or_memory_reduction_claim": False,
        }
        print("Method:")
        print("Artifact-recovered Outlier-Aware TurboQuant-MSE K3.5 / V2")
        print("Key:")
        print(f"32 channels x {args.outlier_bits} bit")
        print(f"96 channels x {args.normal_bits} bit")
        print("2 FP16 norms")
        print(f"{key_nominal_bits:g} nominal bits/channel")
        print("Value:")
        print(f"128 channels x {args.v_bits} bit")
        print("1 FP16 norm in simulation")
        print(f"{value_sim_bits:g} bits/channel including norm")
        print("Mode:")
        print("pre-RoPE FP reconstruction simulation")
        print("not packed cache")
    elif selected_method == "block_gtq":
        # Build Block-GTQ (K) + TurboQuant-MSE (V) per (layer, head) from the
        # calib cache, then patch. calib_q holds all GQA query heads as samples;
        # calib_k is pre-RoPE — exactly what the unaccelerated patch expects.
        ck = torch.load(args.calib_cache, map_location="cpu", weights_only=False)
        ck_k, ck_q = ck["calib_k"], ck["calib_q"]
        if ck_k.shape[1] != nkv or ck_k.shape[3] != hd:
            raise ValueError(
                f"calib cache n_kv/hd {tuple(ck_k.shape)} != model nkv={nkv} hd={hd}")
        layer_data = {li: {"q": ck_q[li], "k": ck_k[li]} for li in range(n_layers)}
        kq, vq = build_unaccelerated_quantizers(
            layer_data, n_layers, nkv, hd,
            k_avg_bits=args.k_bits, v_bits=args.v_bits, device=args.device)
        hooks = patch_model_kv(model, kq, vq, hd, nkv)
        method = f"Block-GTQ-K{int(args.k_bits)}V{args.v_bits}"

    print(f"[longbench] model={args.model} method={method} "
          f"subtasks={args.subtasks} max_input={args.max_input} "
          f"max_samples={args.max_samples} pin={LONGBENCH_PIN}")
    try:
        subtask_scores = {}
        for st in args.subtasks:
            sc = run_subtask(model, tokenizer, args.device, st,
                             MAX_NEW_TOKENS[st], args.max_input,
                             instruct_model, max_samples=args.max_samples)
            print(f"  [{st}] {sc['score']} ({sc['metric']}, n={sc['n']}) "
                  f"{sc['wall_time_s']}s")
            subtask_scores[st] = sc
        scores = [s["score"] for s in subtask_scores.values()
                  if s["n"] > 0 and s["score"] == s["score"]]
        avg = round(sum(scores) / max(len(scores), 1), 2) if scores else float("nan")
        print(f"  -> avg_normalized = {avg}")
    finally:
        if hooks is not None:
            unpatch_model_kv(hooks)

    ts = args.out_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = RESULTS_DIR / f"longbench_{ts}.json"
    with open(out_json, "w") as f:
        json.dump({
            "model": args.model, "method": method,
            "k_bits": (3.5 if selected_method == "tq_oa_mse" else args.k_bits), "v_bits": args.v_bits,
            "max_input": args.max_input, "max_samples": args.max_samples,
            "longbench_pin": LONGBENCH_PIN,
            "quantization_metadata": quantization_metadata,
            "subtasks": subtask_scores, "avg_normalized": avg,
        }, f, indent=2, default=str)
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()

"""Single-layer KV-cache quantization sensitivity on WikiText-2.

This script uses the pure-PyTorch quantize-dequantize path. It does not use
packed cache storage, Hopper kernels, hidden-state hooks, or attention-output
hooks. Quantizers are calibrated once, then each selected layer is tested by
patching only that layer's K/V projections while all other layers use identity
quantizers.
"""
import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from blockgtq import collect_qk_activations
from blockgtq.unaccelerated import (
    build_unaccelerated_quantizers,
    patch_model_kv,
    unpatch_model_kv,
)


class IdentityQuantizer:
    @torch.no_grad()
    def compress_decompress(self, x):
        return x


@torch.no_grad()
def wikitext_ppl(model, ids, device, chunk_tokens=2048, n_chunks=4):
    """Teacher-forced WikiText-2 perplexity over contiguous windows."""
    total_nll, total_tok = 0.0, 0
    for i in range(n_chunks):
        start = i * chunk_tokens
        end = start + chunk_tokens + 1
        if end > ids.numel():
            break
        chunk = ids[start:end].unsqueeze(0).to(device)
        out = model(input_ids=chunk, labels=chunk)
        n_tok = chunk.numel() - 1
        total_nll += out.loss.item() * n_tok
        total_tok += n_tok
    if total_tok == 0:
        raise ValueError(
            "No evaluation tokens were scored; reduce --chunk-tokens/--chunks "
            "or provide a longer eval stream."
        )
    mean_nll = total_nll / total_tok
    ppl = math.exp(mean_nll)
    return mean_nll, ppl, total_tok


@torch.no_grad()
def diagnostic_logits(model, diagnostic_ids, device):
    ids = diagnostic_ids.unsqueeze(0).to(device)
    out = model(input_ids=ids)
    return out.logits.detach().float().cpu()


@torch.no_grad()
def logits_metrics(reference_logits, quantized_logits, block_size=1_000_000):
    ref_flat = reference_logits.reshape(-1)
    quant_flat = quantized_logits.reshape(-1)
    if ref_flat.numel() != quant_flat.numel():
        raise ValueError(
            f"Logit shapes differ: {tuple(reference_logits.shape)} vs "
            f"{tuple(quantized_logits.shape)}")

    squared_error = 0.0
    dot_product = 0.0
    reference_squared_norm = 0.0
    quantized_squared_norm = 0.0
    num_elements = ref_flat.numel()

    for start in range(0, num_elements, block_size):
        end = min(start + block_size, num_elements)
        ref = ref_flat[start:end].to(torch.float64)
        quant = quant_flat[start:end].to(torch.float64)
        diff = quant - ref
        squared_error += diff.square().sum().item()
        dot_product += (ref * quant).sum().item()
        reference_squared_norm += ref.square().sum().item()
        quantized_squared_norm += quant.square().sum().item()

    mse = squared_error / max(1, num_elements)
    relative_mse = squared_error / max(reference_squared_norm, 1e-300)
    denom = math.sqrt(reference_squared_norm * quantized_squared_norm)
    cosine = dot_product / denom if denom > 0 else 0.0
    cosine = max(-1.0, min(1.0, cosine))
    return mse, relative_mse, cosine


def parse_layers(layers_arg, n_layers):
    if layers_arg == "all":
        return list(range(n_layers))
    layers = []
    for item in layers_arg.split(","):
        item = item.strip()
        if not item:
            continue
        layer = int(item)
        if layer < 0 or layer >= n_layers:
            raise ValueError(
                f"Layer id {layer} out of range [0, {n_layers - 1}].")
        layers.append(layer)
    if not layers:
        raise ValueError("--layers must be 'all' or a comma-separated list.")
    return layers


def clone_identity_quantizers(n_layers, nkv):
    return [[IdentityQuantizer() for _ in range(nkv)] for _ in range(n_layers)]


@torch.no_grad()
def score_patched_quantizers(model, eval_ids, diagnostic_ids, device,
                             chunk_tokens, chunks, k_quantizers, v_quantizers,
                             hd, nkv, label=None):
    if label is not None:
        print(f"[layer-sensitivity] {label} patch")
    patch_handles = patch_model_kv(model, k_quantizers, v_quantizers, hd, nkv)
    try:
        mean_nll, ppl, ntok = wikitext_ppl(
            model, eval_ids, device, chunk_tokens, chunks)
        logits = diagnostic_logits(model, diagnostic_ids, device)
        return mean_nll, ppl, ntok, logits
    finally:
        unpatch_model_kv(patch_handles)
        if label is not None:
            print(f"[layer-sensitivity] {label} unpatch")


@torch.no_grad()
def score_single_layer(model, eval_ids, diagnostic_ids, device, chunk_tokens,
                       chunks, layer_id, identity_k, identity_v,
                       blockgtq_k_quantizers, v_quantizers, hd, nkv,
                       quant_target):
    k_quantizers = [list(row) for row in identity_k]
    v_layer_quantizers = [list(row) for row in identity_v]
    if quant_target in ("kv", "k"):
        k_quantizers[layer_id] = blockgtq_k_quantizers[layer_id]
    if quant_target in ("kv", "v"):
        v_layer_quantizers[layer_id] = v_quantizers[layer_id]

    print(f"[layer-sensitivity] layer={layer_id} target={quant_target} patch")
    patch_handles = patch_model_kv(model, k_quantizers, v_layer_quantizers, hd, nkv)
    try:
        mean_nll, ppl, ntok = wikitext_ppl(
            model, eval_ids, device, chunk_tokens, chunks)
        logits = diagnostic_logits(model, diagnostic_ids, device)
        return mean_nll, ppl, ntok, logits
    finally:
        unpatch_model_kv(patch_handles)
        print(f"[layer-sensitivity] layer={layer_id} target={quant_target} unpatch")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--k-bits", type=float, default=3.0,
                        help="Average K bits/dim for Block-GTQ.")
    parser.add_argument("--v-bits", type=int, default=3)
    parser.add_argument("--n-calib", type=int, default=2048,
                        help="Calibration tokens (2048 = paper canonical).")
    parser.add_argument("--chunk-tokens", type=int, default=2048)
    parser.add_argument("--chunks", type=int, default=4,
                        help="WikiText-2 test chunks scored for PPL.")
    parser.add_argument("--diagnostic-tokens", type=int, default=512,
                        help="Fixed token count for diagnostic logits metrics.")
    parser.add_argument("--eval-offset", type=int, default=0,
                        help="Token offset into WikiText-2 test for PPL and diagnostics.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--layers", default="0,18,35",
                        help="Comma-separated layer ids, e.g. 0,18,35, or all.")
    parser.add_argument("--quant-target", choices=["kv", "k", "v"], default="kv",
                        help="Per-layer quantization target: K+V, K-only, or V-only.")
    parser.add_argument("--identity-control", action="store_true",
                        help="Patch all layers with IdentityQuantizer once and exit.")
    parser.add_argument("--output-csv", required=True,
                        help="CSV path for layer sensitivity results.")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"[load] {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, trust_remote_code=True,
    ).to(device).eval()

    cfg = model.config
    hd = cfg.hidden_size // cfg.num_attention_heads
    nkv = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    n_layers = len(model.model.layers)
    selected_layers = parse_layers(args.layers, n_layers)
    print(f"[load] {n_layers}L hd={hd} nkv={nkv}")
    print(f"[layer-sensitivity] selected_layers={selected_layers}")
    print(f"[layer-sensitivity] quant_target={args.quant_target}")

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    calib_path = os.path.join(
        repo_root, "calib_data", "wikitext2_train_calib_2k.txt")
    calib_ids = tok(open(calib_path).read(), return_tensors="pt").input_ids
    print(f"[calib] n_calib={args.n_calib} from {os.path.basename(calib_path)} "
          f"(post_rope=False)")

    t0 = time.time()
    calib_qk = collect_qk_activations(
        model, calib_ids, args.device,
        n_calib_tokens=min(args.n_calib, calib_ids.shape[1]),
        post_rope=False,
    )
    blockgtq_k_quantizers, v_quantizers = build_unaccelerated_quantizers(
        calib_qk, n_layers, nkv, hd,
        k_avg_bits=args.k_bits, v_bits=args.v_bits, device=args.device,
    )
    print(f"[calib] built all-layer Block-GTQ K and V quantizers "
          f"({time.time() - t0:.1f}s)")

    identity_k = clone_identity_quantizers(n_layers, nkv)
    identity_v = clone_identity_quantizers(n_layers, nkv)
    print("[calib] built all-layer identity K/V quantizers")

    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    eval_ids = tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]
    if args.eval_offset < 0:
        raise ValueError(f"--eval-offset must be >= 0, got {args.eval_offset}.")
    if eval_ids.numel() <= args.eval_offset:
        raise ValueError(
            f"--eval-offset {args.eval_offset} is beyond eval token stream "
            f"length {eval_ids.numel()}.")

    eval_window_ids = eval_ids[args.eval_offset:].contiguous()
    required_ppl_tokens = args.chunk_tokens * args.chunks + 1
    diag_len = args.diagnostic_tokens + 1
    required_tokens = max(required_ppl_tokens, diag_len)
    if eval_window_ids.numel() < required_tokens:
        raise ValueError(
            f"Need at least {required_tokens} tokens after --eval-offset "
            f"{args.eval_offset}; got {eval_window_ids.numel()} "
            f"(ppl requires {required_ppl_tokens}, diagnostics require {diag_len}).")
    diagnostic_ids = eval_window_ids[:diag_len].contiguous()
    print(f"[layer-sensitivity] eval_offset={args.eval_offset} "
          f"remaining_tokens={eval_window_ids.numel()}")
    print(f"[layer-sensitivity] diagnostic_tokens={args.diagnostic_tokens} "
          "(logits metrics only)")

    print("[layer-sensitivity] scoring FP16 baseline")
    baseline_nll, baseline_ppl, ntok = wikitext_ppl(
        model, eval_window_ids, device, args.chunk_tokens, args.chunks)
    baseline_logits = diagnostic_logits(model, diagnostic_ids, device)
    print(f"[layer-sensitivity] fp16_nll={baseline_nll:.6f} "
          f"fp16_ppl={baseline_ppl:.6f} tokens={ntok}")

    if args.identity_control:
        print("[layer-sensitivity] identity-control start")
        identity_nll, identity_ppl, _, identity_logits = score_patched_quantizers(
            model, eval_window_ids, diagnostic_ids, device,
            args.chunk_tokens, args.chunks, identity_k, identity_v, hd, nkv,
            label="identity-control",
        )
        logits_mse, relative_logits_mse, logits_cos = logits_metrics(
            baseline_logits, identity_logits)
        delta_nll = identity_nll - baseline_nll
        delta_ppl = identity_ppl - baseline_ppl
        print(
            "[layer-sensitivity] identity-control done "
            "quant_target=identity "
            f"delta_nll={delta_nll:+.12e} delta_ppl={delta_ppl:+.12e} "
            f"logits_mse={logits_mse:.12e} "
            f"relative_logits_mse={relative_logits_mse:.12e} "
            f"logits_cos={logits_cos:.12f}"
        )
        return

    rows = []
    for layer_id in selected_layers:
        print(f"[layer-sensitivity] layer={layer_id} start")
        quant_nll, quant_ppl, _, quant_logits = score_single_layer(
            model, eval_window_ids, diagnostic_ids, device, args.chunk_tokens,
            args.chunks, layer_id, identity_k, identity_v,
            blockgtq_k_quantizers, v_quantizers, hd, nkv,
            args.quant_target,
        )
        logits_mse, relative_logits_mse, logits_cos = logits_metrics(baseline_logits, quant_logits)
        delta_nll = quant_nll - baseline_nll
        rel_delta_nll = 100.0 * delta_nll / baseline_nll
        delta_ppl = quant_ppl - baseline_ppl
        rel_delta = 100.0 * delta_ppl / baseline_ppl
        row = {
            "layer_id": layer_id,
            "fp16_nll": baseline_nll,
            "fp16_ppl": baseline_ppl,
            "quantized_nll": quant_nll,
            "quantized_ppl": quant_ppl,
            "delta_nll": delta_nll,
            "relative_delta_nll_percent": rel_delta_nll,
            "delta_ppl": delta_ppl,
            "relative_delta_ppl_percent": rel_delta,
            "quant_target": args.quant_target,
            "eval_offset": args.eval_offset,
            "diagnostic_tokens": args.diagnostic_tokens,
            "logits_mse": logits_mse,
            "relative_logits_mse": relative_logits_mse,
            "logits_cosine_similarity": logits_cos,
        }
        rows.append(row)
        print(
            f"[layer-sensitivity] layer={layer_id} target={args.quant_target} done "
            f"nll={quant_nll:.6f} delta_nll={delta_nll:+.6f} "
            f"rel_nll={rel_delta_nll:+.4f}% ppl={quant_ppl:.6f} "
            f"delta_ppl={delta_ppl:+.6f} rel_ppl={rel_delta:+.4f}% "
            f"logits_mse={logits_mse:.6e} "
            f"relative_logits_mse={relative_logits_mse:.6e} "
            f"logits_cos={logits_cos:.6f}"
        )

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "layer_id",
        "fp16_nll",
        "fp16_ppl",
        "quantized_nll",
        "quantized_ppl",
        "delta_nll",
        "relative_delta_nll_percent",
        "delta_ppl",
        "relative_delta_ppl_percent",
        "quant_target",
        "eval_offset",
        "diagnostic_tokens",
        "logits_mse",
        "relative_logits_mse",
        "logits_cosine_similarity",
    ]
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[layer-sensitivity] wrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()

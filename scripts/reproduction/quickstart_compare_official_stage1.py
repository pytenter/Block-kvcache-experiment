"""Compare FP16, official TQ-MSE, and Block-GTQ on WikiText-2 PPL.

This script keeps the pure-PyTorch quantize-dequantize path and imports the
TQ-MSE quantizer construction directly from ``bench.bench_aime``. It does not
use the packed cache or Hopper fused kernels.
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench.bench_aime import build_kv_quantizers as official_build_kv_quantizers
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
    return math.exp(total_nll / total_tok), total_tok


@torch.no_grad()
def reconstruction_stats(x, x_hat):
    x_f = x.float()
    xh_f = x_hat.float()
    denom = x_f.pow(2).mean().clamp_min(1e-12)
    rel_mse = (xh_f - x_f).pow(2).mean() / denom
    cos = F.cosine_similarity(x_f, xh_f, dim=-1, eps=1e-8).mean()
    norm_ratio = xh_f.norm(dim=-1).mean() / x_f.norm(dim=-1).mean().clamp_min(1e-12)
    finite = torch.isfinite(x_f).all() and torch.isfinite(xh_f).all()
    return {
        "rel_mse": rel_mse.item(),
        "mean_cos": cos.item(),
        "mean_norm_ratio": norm_ratio.item(),
        "finite": bool(finite.item()),
        "x_max_abs": x_f.abs().max().item(),
        "xhat_max_abs": xh_f.abs().max().item(),
    }


@torch.no_grad()
def run_reconstruction_diagnostics(layer_data, tq_k_quantizers,
                                   blockgtq_k_quantizers, n_layers, nkv,
                                   device):
    layers = [0, n_layers // 2, n_layers - 1]
    print("\n[diag] K reconstruction on calibration activations")
    print("[diag] layers:", layers)
    for li in layers:
        for hi in range(nkv):
            x = layer_data[li]["k"][hi][:512].to(device).float().contiguous()
            x_tq = tq_k_quantizers[li][hi].compress_decompress(x)
            x_bgt = blockgtq_k_quantizers[li][hi].compress_decompress(x)
            tq = reconstruction_stats(x, x_tq)
            bgt = reconstruction_stats(x, x_bgt)
            print(
                f"[diag] L{li:02d} H{hi:02d} TQ-MSE  "
                f"rel_mse={tq['rel_mse']:.6e} "
                f"cos={tq['mean_cos']:.6f} "
                f"norm_ratio={tq['mean_norm_ratio']:.6f} "
                f"finite={tq['finite']} "
                f"max_abs={tq['x_max_abs']:.6e}->{tq['xhat_max_abs']:.6e}"
            )
            print(
                f"[diag] L{li:02d} H{hi:02d} BlockGTQ "
                f"rel_mse={bgt['rel_mse']:.6e} "
                f"cos={bgt['mean_cos']:.6f} "
                f"norm_ratio={bgt['mean_norm_ratio']:.6f} "
                f"finite={bgt['finite']} "
                f"max_abs={bgt['x_max_abs']:.6e}->{bgt['xhat_max_abs']:.6e}"
            )


@torch.no_grad()
def score_patched(model, eval_ids, device, chunk_tokens, chunks,
                  k_quantizers, v_quantizers, hd, nkv):
    patch_handles = patch_model_kv(model, k_quantizers, v_quantizers, hd, nkv)
    try:
        return wikitext_ppl(model, eval_ids, device, chunk_tokens, chunks)
    finally:
        unpatch_model_kv(patch_handles)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--k-bits", type=float, default=3.0,
                        help="K bits/dim. TQ-MSE requires an integer value.")
    parser.add_argument("--v-bits", type=int, default=3)
    parser.add_argument("--n-calib", type=int, default=2048,
                        help="Calibration tokens (2048 = paper canonical).")
    parser.add_argument("--calib-file", default=None,
                        help="Calibration text; defaults to bundled "
                             "calib_data/wikitext2_train_calib_2k.txt.")
    parser.add_argument("--chunk-tokens", type=int, default=2048)
    parser.add_argument("--chunks", type=int, default=4,
                        help="WikiText-2 test chunks scored for PPL.")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    k_bits_int = int(args.k_bits)
    if k_bits_int != args.k_bits:
        raise ValueError(
            f"TQ-MSE uniform baseline requires integer --k-bits; "
            f"got {args.k_bits}."
        )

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
    print(f"[load] {n_layers}L hd={hd} nkv={nkv}")

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    calib_path = args.calib_file or os.path.join(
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
    blockgtq_k_quantizers, blockgtq_v_quantizers = build_unaccelerated_quantizers(
        calib_qk, n_layers, nkv, hd,
        k_avg_bits=args.k_bits, v_bits=args.v_bits, device=args.device,
    )
    print(f"[calib] built Block-GTQ K quantizers and V quantizers "
          f"({time.time() - t0:.1f}s)")

    tq_k_quantizers, tq_v_quantizers = official_build_kv_quantizers(
        "TQ-MSE",
        calib_qk,
        n_layers,
        nkv,
        hd,
        int(args.k_bits),
        int(args.v_bits),
        args.device,
    )
    print(type(tq_k_quantizers[0][0]))
    print(type(tq_v_quantizers[0][0]))

    identity_quantizers = [
        [IdentityQuantizer() for _ in range(nkv)]
        for _ in range(n_layers)
    ]
    print("[calib] built identity quantizers")

    run_reconstruction_diagnostics(
        calib_qk, tq_k_quantizers, blockgtq_k_quantizers,
        n_layers, nkv, device,
    )

    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    eval_ids = tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]

    print("\n[ppl] scoring FP16 baseline ...")
    ppl_fp16, ntok = wikitext_ppl(
        model, eval_ids, device, args.chunk_tokens, args.chunks)

    print(f"[ppl] scoring V-only TQ-MSE V{args.v_bits} ...")
    ppl_v_only, _ = score_patched(
        model, eval_ids, device, args.chunk_tokens, args.chunks,
        identity_quantizers, tq_v_quantizers, hd, nkv,
    )

    print(f"[ppl] scoring K-only TQ-MSE K{k_bits_int} ...")
    ppl_k_only_tq, _ = score_patched(
        model, eval_ids, device, args.chunk_tokens, args.chunks,
        tq_k_quantizers, identity_quantizers, hd, nkv,
    )

    print(f"[ppl] scoring Full TQ-MSE K{k_bits_int}V{args.v_bits} ...")
    ppl_tq, _ = score_patched(
        model, eval_ids, device, args.chunk_tokens, args.chunks,
        tq_k_quantizers, tq_v_quantizers, hd, nkv,
    )

    print(f"[ppl] scoring Block-GTQ K{args.k_bits:g}V{args.v_bits} ...")
    ppl_bgt, _ = score_patched(
        model, eval_ids, device, args.chunk_tokens, args.chunks,
        blockgtq_k_quantizers, blockgtq_v_quantizers, hd, nkv,
    )

    tq_delta_pct = 100.0 * (ppl_tq - ppl_fp16) / ppl_fp16
    bgt_delta_pct = 100.0 * (ppl_bgt - ppl_fp16) / ppl_fp16
    bgt_vs_tq_improve_pct = 100.0 * (ppl_tq - ppl_bgt) / ppl_tq

    print(f"\n[result] WikiText-2 PPL over {ntok} tokens "
          f"({args.chunks} x {args.chunk_tokens}):")
    print(f"  FP16                         : {ppl_fp16:.3f}")
    print(f"  V-only TQ-MSE V{args.v_bits}          : {ppl_v_only:.3f}")
    print(f"  K-only TQ-MSE K{k_bits_int}          : {ppl_k_only_tq:.3f}")
    print(f"  Full TQ-MSE K{k_bits_int}V{args.v_bits} uniform : {ppl_tq:.3f}  "
          f"({tq_delta_pct:+.2f}% vs FP16)")
    print(f"  Block-GTQ K{args.k_bits:g}V{args.v_bits}          : {ppl_bgt:.3f}  "
          f"({bgt_delta_pct:+.2f}% vs FP16)")
    print(f"  Block-GTQ improvement vs TQ-MSE: "
          f"{bgt_vs_tq_improve_pct:+.2f}%")


if __name__ == "__main__":
    main()

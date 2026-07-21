#!/usr/bin/env python
"""Small forward-loss PPL smoke for Stage B OA TurboQuant-MSE."""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "blockgtq"))
sys.path.insert(0, str(ROOT / "third_party" / "blockgtq" / "bench"))

from bench_longbench import (
    build_oa_tq_quantizers,
    build_uniform_tq_k_quantizers,
    build_uniform_tq_v_quantizers,
)
from blockgtq.tq import OutlierAwareTurboQuantMSE
from blockgtq.unaccelerated import patch_model_kv, patch_model_kv_outlier_aware, unpatch_model_kv

TEXT = (
    "LongBench evaluates language models on long-context understanding tasks. "
    "This smoke test is intentionally small and only checks finite forward loss "
    "under the same Llama-3.1-8B short-text protocol used by the prior correctness run."
)


def load_indices(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def eval_loss(model, tokenizer, device, max_tokens):
    ids = tokenizer(TEXT, return_tensors="pt").input_ids[:, :max_tokens].to(device)
    with torch.no_grad():
        out = model(input_ids=ids, labels=ids)
    loss = float(out.loss.item())
    ppl = float(math.exp(loss)) if math.isfinite(loss) and loss < 50 else float("inf")
    return loss, ppl, int(ids.numel() - 1), bool(torch.isfinite(out.logits).all())


def run_method(model, tokenizer, device, name, kq=None, vq=None, oa=False, hd=None, nkv=None):
    hooks = None
    t0 = time.time()
    try:
        if kq is not None and vq is not None:
            hooks = patch_model_kv_outlier_aware(model, kq, vq, hd, nkv) if oa else patch_model_kv(model, kq, vq, hd, nkv)
        loss, ppl, tokens, finite = eval_loss(model, tokenizer, device, args.max_tokens)
    finally:
        if hooks is not None:
            unpatch_model_kv(hooks)
    return {
        "method": name,
        "loss": f"{loss:.8f}",
        "ppl": f"{ppl:.8f}",
        "tokens": tokens,
        "runtime_s": f"{time.time() - t0:.2f}",
        "logits_finite": finite,
    }


def main():
    global args
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--outlier-indices", default=str(ROOT / "results/experiment_records/turboquant_oa_stage_a_20260721/outlier_indices.json"))
    ap.add_argument("--output", default=str(ROOT / "results/experiment_records/turboquant_oa_stage_b_20260721/ppl_smoke.csv"))
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--k-base-seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, trust_remote_code=True,
        attn_implementation="sdpa").to(device).eval()
    cfg = model.config
    hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    nkv = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    n_layers = cfg.num_hidden_layers
    print(f"model_metadata layers={n_layers} nkv={nkv} hd={hd}")

    indices = load_indices(args.outlier_indices)
    rows = []
    rows.append(run_method(model, tokenizer, device, "FP16", hd=hd, nkv=nkv))
    k2 = build_uniform_tq_k_quantizers(n_layers, nkv, hd, 2, device)
    v2 = build_uniform_tq_v_quantizers(n_layers, nkv, hd, 2, device)
    rows.append(run_method(model, tokenizer, device, "Uniform TurboQuant-MSE K2V2", k2, v2, False, hd, nkv))
    k3 = build_uniform_tq_k_quantizers(n_layers, nkv, hd, 3, device)
    v3 = build_uniform_tq_v_quantizers(n_layers, nkv, hd, 3, device)
    rows.append(run_method(model, tokenizer, device, "Uniform TurboQuant-MSE K3V3", k3, v3, False, hd, nkv))
    rows.append(run_method(model, tokenizer, device, "Uniform TurboQuant-MSE K3V2", k3, v2, False, hd, nkv))
    koa, voa = build_oa_tq_quantizers(n_layers, nkv, hd, indices, 4, 3, args.k_base_seed, 2, device)
    rows.append(run_method(model, tokenizer, device, OutlierAwareTurboQuantMSE.method_name, koa, voa, True, hd, nkv))

    fp16_ppl = float(rows[0]["ppl"])
    for row in rows:
        ppl = float(row["ppl"])
        row["delta_ppl"] = f"{ppl - fp16_ppl:.8f}"
        row["relative_ppl_degradation"] = f"{(ppl - fp16_ppl) / fp16_ppl:.8f}" if fp16_ppl else "nan"
        row["method_config"] = {
            "FP16": "K/V FP16",
            "Uniform TurboQuant-MSE K2V2": "K=uniform MSE2, V=uniform MSE2",
            "Uniform TurboQuant-MSE K3V3": "K=uniform MSE3, V=uniform MSE3",
            "Uniform TurboQuant-MSE K3V2": "K=uniform MSE3, V=uniform MSE2",
            OutlierAwareTurboQuantMSE.method_name: "K=top32 MSE4 + remaining96 MSE3, V=uniform MSE2",
        }[row["method"]]
        row["nan_or_inf"] = not (math.isfinite(float(row["loss"])) and math.isfinite(float(row["ppl"])))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

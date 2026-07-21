#!/usr/bin/env python
"""Calibration reconstruction diagnostics for Stage B OA TurboQuant-MSE.

This evaluates the artifact-recovered outlier-aware split on pre-RoPE K
calibration activations only. It is a floating-point reconstruction simulation:
no packed KV cache, no fused kernel, and no speedup or memory-reduction claim.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "blockgtq"))

from blockgtq.tq import OutlierAwareTurboQuantMSE, TurboQuantMSE

METHOD_NAME = "Artifact-recovered Outlier-Aware TurboQuant-MSE K3.5 / V2"


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_summary_csv(path):
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                key = (int(row["layer"]), int(row["kv_head"]))
            except ValueError:
                continue
            out[key] = row
    return out


def top_indices_for(indices, layer, head):
    for entry in indices["per_layer_head"]:
        if int(entry["layer"]) == layer and int(entry["kv_head"]) == head:
            return [int(i) for i in entry["top_indices"]]
    raise KeyError((layer, head))


def validate_indices(indices, n_layers, nkv, hd):
    details = []
    ok = True
    for layer in range(n_layers):
        for head in range(nkv):
            top = top_indices_for(indices, layer, head)
            remaining = [i for i in range(hd) if i not in set(top)]
            item_ok = (
                len(top) == 32 and len(set(top)) == 32 and
                all(0 <= i < hd for i in top) and len(remaining) == hd - 32 and
                not (set(top) & set(remaining)) and
                (set(top) | set(remaining)) == set(range(hd))
            )
            ok = ok and item_ok
            details.append({
                "layer": layer,
                "kv_head": head,
                "ok": item_ok,
                "outlier_count": len(top),
                "unique_outlier_count": len(set(top)),
                "remaining_count": len(remaining),
            })
    return {"ok": ok, "num_groups": len(details), "details": details}


def metrics(x, rec, top, normal):
    xf = x.float()
    rf = rec.float()
    diff = rf - xf
    sq = diff.square()
    denom = xf.square().sum().clamp_min(1e-30)
    x_flat = xf.reshape(-1)
    r_flat = rf.reshape(-1)
    cos = torch.dot(x_flat, r_flat) / (
        torch.linalg.vector_norm(x_flat) * torch.linalg.vector_norm(r_flat)
    ).clamp_min(1e-30)
    x_norm = torch.linalg.vector_norm(xf, dim=-1)
    r_norm = torch.linalg.vector_norm(rf, dim=-1)
    return {
        "reconstruction_mse": sq.mean().item(),
        "relative_reconstruction_mse": (sq.sum() / denom).item(),
        "cosine_similarity": cos.item(),
        "max_absolute_error": diff.abs().max().item(),
        "outlier_subvector_mse": sq.index_select(-1, top).mean().item(),
        "normal_subvector_mse": sq.index_select(-1, normal).mean().item(),
        "full_vector_norm_error": (r_norm - x_norm).abs().mean().item(),
        "finite": bool(torch.isfinite(rf).all()),
    }


def split_roundtrip(x, top, out_q, normal_q):
    normal = torch.tensor([i for i in range(x.shape[-1]) if i not in set(top.tolist())],
                          dtype=torch.long, device=x.device)
    rec = torch.empty_like(x.float())
    rec.index_copy_(-1, top, out_q.compress_decompress(x.index_select(-1, top)))
    rec.index_copy_(-1, normal, normal_q.compress_decompress(x.index_select(-1, normal)))
    return rec, normal


def aggregate(rows, method):
    selected = [r for r in rows if r["method"] == method]
    return sum(float(r["reconstruction_mse"]) for r in selected) / max(len(selected), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-cache", default=str(ROOT / "calib_caches/llama31_8b_instruct_wt2_test_2k.pt"))
    ap.add_argument("--outlier-indices", default=str(ROOT / "results/experiment_records/turboquant_oa_stage_a_20260721/outlier_indices.json"))
    ap.add_argument("--layer-head-summary", default=str(ROOT / "results/experiment_records/turboquant_oa_stage_a_20260721/layer_head_summary.csv"))
    ap.add_argument("--output-dir", default=str(ROOT / "results/experiment_records/turboquant_oa_stage_b_20260721"))
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--base-seed", type=int, default=42)
    ap.add_argument("--random-seeds", nargs="+", type=int, default=[101, 202, 303, 404, 505])
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    indices = load_json(args.outlier_indices)
    summary = load_summary_csv(args.layer_head_summary)
    ck = torch.load(args.calib_cache, map_location="cpu", weights_only=False)
    calib_k = ck["calib_k"]
    n_layers, nkv, tokens, hd = calib_k.shape
    device = torch.device(args.device)

    integrity = validate_indices(indices, n_layers, nkv, hd)
    with (out_dir / "indices_integrity.json").open("w", encoding="utf-8") as f:
        json.dump(integrity, f, indent=2)
    if not integrity["ok"]:
        raise SystemExit("indices integrity failed")

    uniform = {
        bits: [TurboQuantMSE(d=hd, bit_width=bits, seed=42 + hi, device=device)
               for hi in range(nkv)]
        for bits in (2, 3, 4)
    }
    rows = []
    random_rows = []
    for layer in range(n_layers):
        oa = OutlierAwareTurboQuantMSE(layer, nkv, hd, indices, 4, 3,
                                       base_seed=args.base_seed, device=device)
        layer_x = calib_k[layer].permute(1, 0, 2).unsqueeze(0).to(device).float().contiguous()
        layer_oa_rec = oa.compress_decompress(layer_x)[0]
        for head in range(nkv):
            x = layer_x[0, :, head, :].contiguous()
            top = torch.tensor(top_indices_for(indices, layer, head), dtype=torch.long, device=device)
            normal = torch.tensor([i for i in range(hd) if i not in set(top.tolist())],
                                  dtype=torch.long, device=device)
            meta = summary.get((layer, head), {})
            common = {
                "layer": layer,
                "kv_head": head,
                "tokens": tokens,
                "head_dim": hd,
                "top32_calibration_stability": meta.get("median_jaccard", ""),
                "min_jaccard": meta.get("min_jaccard", ""),
                "top32_energy_share": meta.get("combined_top_k_energy_share", ""),
                "low_stability_head": str(float(meta.get("min_jaccard", 1.0)) <= 0.6) if meta else "",
                "low_energy_head": str(float(meta.get("combined_top_k_energy_share", 1.0)) <= 0.65) if meta else "",
            }
            for bits in (2, 3, 4):
                rec = uniform[bits][head].compress_decompress(x)
                row = dict(common)
                row.update({"method": f"Uniform MSE{bits}", "random_seed": ""})
                row.update(metrics(x, rec, top, normal))
                rows.append(row)
            rec = layer_oa_rec[:, head, :].contiguous()
            row = dict(common)
            row.update({"method": "Outlier-Aware K3.5", "random_seed": ""})
            row.update(metrics(x, rec, top, normal))
            rows.append(row)
            for random_seed in args.random_seeds:
                rng = np.random.default_rng(random_seed + layer * 1000 + head)
                rand_top_list = sorted(rng.choice(hd, size=32, replace=False).tolist())
                rand_top = torch.tensor(rand_top_list, dtype=torch.long, device=device)
                out_q = TurboQuantMSE(
                    d=32, bit_width=4,
                    seed=args.base_seed + random_seed * 100000 + layer * 10000 + head * 10 + 1,
                    device=device)
                norm_q = TurboQuantMSE(
                    d=96, bit_width=3,
                    seed=args.base_seed + random_seed * 100000 + layer * 10000 + head * 10 + 2,
                    device=device)
                rand_rec, rand_normal = split_roundtrip(x, rand_top, out_q, norm_q)
                row = dict(common)
                row.update({"method": "Random-32 K3.5", "random_seed": random_seed})
                row.update(metrics(x, rand_rec, rand_top, rand_normal))
                rows.append(row)
                random_rows.append(row)
        print(f"completed layer {layer + 1}/{n_layers}", flush=True)

    fieldnames = list(rows[0].keys())
    with (out_dir / "calibration_reconstruction.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "random32_control.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(random_rows)

    uniform3 = aggregate(rows, "Uniform MSE3")
    uniform4 = aggregate(rows, "Uniform MSE4")
    oa_mse = aggregate(rows, "Outlier-Aware K3.5")
    rand_mse = aggregate(rows, "Random-32 K3.5")
    finite = all(r["finite"] for r in rows)
    summary_json = {
        "method_name": METHOD_NAME,
        "specification_provenance": "based on recovered/reported artifact specification",
        "official_reproduction_note": "not an unambiguous official reproduction",
        "simulation_mode": "pre-RoPE FP reconstruction simulation",
        "packed_kv_cache": False,
        "fused_kernel": False,
        "speedup_or_memory_reduction_claim": False,
        "global_mean_mse": {
            "uniform_mse3": uniform3,
            "uniform_mse4": uniform4,
            "outlier_aware_k3_5": oa_mse,
            "random32_k3_5_mean": rand_mse,
        },
        "oa_vs_uniform_mse3_reduction": (uniform3 - oa_mse) / uniform3 if uniform3 else math.nan,
        "oa_vs_uniform_mse4_reduction": (uniform4 - oa_mse) / uniform4 if uniform4 else math.nan,
        "oa_vs_random32_reduction": (rand_mse - oa_mse) / rand_mse if rand_mse else math.nan,
        "gate_passed": bool(oa_mse < uniform3 and oa_mse < rand_mse and finite and integrity["ok"]),
        "gate_criteria": {
            "oa_lower_mse_than_uniform_mse3": bool(oa_mse < uniform3),
            "oa_lower_mse_than_random32_mean": bool(oa_mse < rand_mse),
            "finite": finite,
            "indices_integrity": integrity["ok"],
        },
        "best_oa_improvements_vs_uniform_mse3": sorted(
            [
                {
                    "layer": r["layer"], "kv_head": r["kv_head"],
                    "uniform_mse3_minus_oa": next(u for u in rows if u["method"] == "Uniform MSE3" and u["layer"] == r["layer"] and u["kv_head"] == r["kv_head"])["reconstruction_mse"] - r["reconstruction_mse"],
                    "oa_mse": r["reconstruction_mse"],
                    "top32_energy_share": r["top32_energy_share"],
                    "min_jaccard": r["min_jaccard"],
                }
                for r in rows if r["method"] == "Outlier-Aware K3.5"
            ], key=lambda x: x["uniform_mse3_minus_oa"], reverse=True)[:10],
        "worst_low_stability_heads_by_oa_mse": sorted(
            [
                {
                    "layer": r["layer"], "kv_head": r["kv_head"],
                    "oa_mse": r["reconstruction_mse"],
                    "top32_energy_share": r["top32_energy_share"],
                    "min_jaccard": r["min_jaccard"],
                }
                for r in rows if r["method"] == "Outlier-Aware K3.5" and r["low_stability_head"] == "True"
            ], key=lambda x: x["oa_mse"], reverse=True)[:10],
    }
    with (out_dir / "calibration_reconstruction_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)
    print(json.dumps(summary_json["gate_criteria"], indent=2))
    print(f"gate_passed={summary_json['gate_passed']}")


if __name__ == "__main__":
    main()

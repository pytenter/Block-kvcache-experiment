"""Resumable AIME quality runner using the verified LongBench KV cache patch."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
BLOCKGTQ_ROOT = ROOT / "third_party" / "blockgtq"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BLOCKGTQ_ROOT))
from bench.bench_longbench_blockgtq import (DEFAULT_CALIB_CACHE, DEFAULT_MODEL, build_blockgtq_cache_patch,
                                             sha256_file, sha256_text)
from blockgtq.allocation_ablation import rope_split_half_pairs
sys.path.insert(0, str(BLOCKGTQ_ROOT / "bench"))
from bench_aime import build_aime_prompt, extract_aime_answer, is_correct, load_aime_dataset

METHODS = {"fp16", "channel_gtq", "blockgtq", "block_gtq"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def canonical_method(method):
    return "blockgtq" if method == "block_gtq" else method


def build_manifest(path, model, dataset, subset_seed, count, max_new, temperature, top_p, overwrite=False):
    if path.exists() and not overwrite:
        return json.loads(path.read_text())
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    rows = load_aime_dataset(dataset)
    order = list(range(len(rows)))
    random.Random(subset_seed).shuffle(order)
    generation = {"do_sample": True, "temperature": temperature, "top_p": top_p, "max_new_tokens": max_new,
                  "batch_size": 1, "num_responses": 1}
    selected = []
    for selection_order, index in enumerate(order[:count]):
        item = rows[index]
        prompt = build_aime_prompt(item["problem"], tokenizer, str(model).lower())
        selected.append({"dataset": dataset, "problem_index": index, "problem_id": item["id"], "problem": item["problem"],
                         "reference_answer": item["answer"], "subset_seed": subset_seed, "selection_order": selection_order,
                         "prompt": prompt, "prompt_sha256": sha256_text(prompt),
                         "prompt_tokens": len(tokenizer(prompt, add_special_tokens=False).input_ids),
                         "generation_config": generation, "generation_config_hash": digest(generation)})
    payload = {"schema_version": 1, "dataset": dataset, "model": model, "subset_seed": subset_seed,
               "generation_config": generation, "generation_config_hash": digest(generation), "problems": selected}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n")
    return payload


def load_done(path):
    if not path.exists(): return {}
    out = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        out[row["sample_id"]] = row
    return out


def append(path, row):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=True, default=str) + "\n")
        handle.flush(); os.fsync(handle.fileno())


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="/root/autodl-tmp/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    p.add_argument("--dataset", default="aime24", choices=["aime24", "aime25"])
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--manifest", required=True); p.add_argument("--make-manifest-only", action="store_true")
    p.add_argument("--subset-seed", type=int, default=20260728); p.add_argument("--subset-count", type=int, default=5)
    p.add_argument("--output", required=True); p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="cuda:0"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k-bits-budget", type=float, default=3.0); p.add_argument("--v-bits", type=int, default=2)
    p.add_argument("--setting", choices=["nobuffer"], default="nobuffer")
    p.add_argument("--cache-block-size", type=int, default=128); p.add_argument("--recent-window", type=int, default=0); p.add_argument("--n-sink-token", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=32768); p.add_argument("--temperature", type=float, default=0.6); p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--calib-cache", default=str(DEFAULT_CALIB_CACHE)); p.add_argument("--allocation-seed", type=int, default=42); p.add_argument("--calib-seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args(); args.method = canonical_method(args.method)
    # Keep the LongBench shared patch API intact.
    args.k_bits = args.k_bits_budget
    args.rotation_threshold = 1
    args.min_bits = 1
    args.max_bits = 8
    if args.k_bits_budget != 3.0 or args.v_bits != 2 or (args.cache_block_size, args.recent_window, args.n_sink_token) != (128, 0, 0):
        raise ValueError("AIME validation is fixed at K3V2, nobuffer, block=128, recent=sink=0")
    if not Path(args.model).exists(): raise FileNotFoundError(f"model is unavailable locally: {args.model}")
    manifest = build_manifest(Path(args.manifest), args.model, args.dataset, args.subset_seed, args.subset_count,
                              args.max_new_tokens, args.temperature, args.top_p)
    if args.make_manifest_only: return
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, trust_remote_code=True, local_files_only=True, attn_implementation="sdpa").to(args.device).eval()
    nkv = getattr(config, "num_key_value_heads", config.num_attention_heads); hd = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    info = {"num_hidden_layers": config.num_hidden_layers, "num_attention_heads": config.num_attention_heads, "num_key_value_heads": nkv, "head_dim": hd, "gqa_groups": config.num_attention_heads // nkv, "torch_dtype": str(next(model.parameters()).dtype)}
    if rope_split_half_pairs(hd) != [(i, i + hd // 2) for i in range(hd // 2)]: raise AssertionError("unexpected RoPE layout")
    patch = None; qmeta = {}
    if args.method != "fp16":
        patch, qmeta = build_blockgtq_cache_patch(args, model, info)
        for e in qmeta["key_per_layer_head_allocation"]:
            if abs(e["effective_bits"] - 3.0) > 1e-6: raise AssertionError("K budget mismatch")
    alloc_hash = digest({"method": args.method, "alloc": qmeta.get("key_per_layer_head_allocation")})
    calib_hash = digest({"cache": qmeta.get("calib_cache_sha256"), "seed": args.calib_seed})
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True); done = load_done(output) if args.resume else {}
    try:
        for item in manifest["problems"]:
            sid = f"{item['problem_id']}_seed{args.seed}"
            if sid in done: continue
            if patch is not None: patch.reset()
            generation_seed = args.seed + item["problem_index"]
            torch.manual_seed(generation_seed)
            inputs = tokenizer(item["prompt"], return_tensors="pt").to(args.device); plen = int(inputs.input_ids.shape[1]); t0 = time.time()
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=args.temperature, top_p=args.top_p, use_cache=True, pad_token_id=tokenizer.eos_token_id)
            ids = out[0, plen:]; generated = int(ids.shape[0]); raw = tokenizer.decode(ids, skip_special_tokens=True); answer = extract_aime_answer(raw)
            hit = generated >= args.max_new_tokens; eos = bool((ids == tokenizer.eos_token_id).any()); elapsed = time.time() - t0
            row = {"method": args.method, "dataset": args.dataset, "problem_id": item["problem_id"], "problem_index": item["problem_index"], "sample_id": sid, "response_index": 0, "generation_seed": generation_seed, "prompt_sha256": item["prompt_sha256"], "prompt_tokens": plen, "generated_tokens": generated, "total_tokens": plen + generated, "max_new_tokens": args.max_new_tokens, "hit_max_new_tokens": hit, "finish_reason": "length" if hit else ("eos" if eos else "stopping_criteria"), "raw_output": raw, "extracted_answer": answer, "reference_answer": item["reference_answer"], "answer_extraction_success": answer is not None, "correct": is_correct(answer, item["reference_answer"]), "runtime_seconds": elapsed, "tokens_per_second": generated / elapsed if elapsed else None, "allocation_config_hash": alloc_hash, "calibration_config_hash": calib_hash, "generation_config_hash": item["generation_config_hash"], "fp_reconstruction_quality_path": args.method != "fp16", "actual_packed_cache": False}
            append(output, row); done[sid] = row
    finally:
        if patch is not None:
            qmeta["cache_patch_runtime_stats"] = patch.stats(); patch.remove()
            if qmeta["cache_patch_runtime_stats"]["flush_calls"] <= 0: raise RuntimeError("no cache flush")
        meta = {"method": args.method, "model": args.model, "manifest": args.manifest, "manifest_sha256": sha256_file(Path(args.manifest)), "generation_config": manifest["generation_config"], "cache_block_size": 128, "recent_window": 0, "n_sink_token": 0, "K_target_bit_budget": 3.0 if args.method != "fp16" else None, "V_bit_width": 2 if args.method != "fp16" else None, "norm_dtype": "fp16", "fp_reconstruction_quality_path": args.method != "fp16", "actual_packed_cache": False, "cache_reset_per_problem": True, "allocation_config_hash": alloc_hash, "calibration_config_hash": calib_hash, **qmeta}
        output.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")

if __name__ == "__main__": main()

#!/usr/bin/env python3
"""Build a W4A16 checkpoint of Qwen/Qwen4-35B-A3B that fits 2x 24 GB GPUs.

What it does
  * Routed experts (40 layers + the MTP layer, 256 experts each, gate/up/down):
    INT4, symmetric, group size 32, written in the compressed-tensors
    "pack-quantized" layout (per-expert tensors, as vLLM's MoE loader expects).
    Scales are chosen per group by a small MSE search over clip ratios
    (data-free round-to-nearest; no calibration set).
  * N-gram (PLE / Engram) table (20.5B params): NOT re-quantized. The FP8 E4M3
    shards and their global scale are taken byte-for-byte from Qwen's own
    Qwen/Qwen4-35B-A3B-FP8 release (hard-linked when a source file holds only
    table shards).
  * Everything else (embeddings, lm_head, attention, linear attention, shared
    experts, routers, hyper-connections, PLE projections, vision tower, MTP
    non-expert weights) is copied unchanged in BF16.

It streams one source shard at a time (peak RAM ~ a few GB) and can start while
the download is still running (--wait).

Usage (inside the vllm/vllm-openai:qwen4 image, one GPU):
  python3 quantize_w4a16.py --bf16 /work/bf16-src --fp8 /work/fp8-src \
      --out /work/Qwen4-35B-A3B-W4A16-FP8PLE --sizes /work/tools/sizes_Qwen4-35B-A3B.json --wait
"""
import argparse
import json
import os
import re
import shutil
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

GROUP = 32
SHRINK = [1.0, 0.975, 0.95, 0.925, 0.9, 0.875, 0.85, 0.825, 0.8, 0.775, 0.75]
EXPERT_RE = re.compile(r"^(.*\.mlp\.experts)\.(gate_up_proj|down_proj)$")
PLE_TABLE = ".ple.ple_embedding.ngram_embedding."


def quantize(w: torch.Tensor, group: int = GROUP):
    """w [..., N, K] -> (q int8 in [-8, 7], scale bf16 [..., N, K/group], rel_rmse)."""
    *lead, n, k = w.shape
    wg = w.float().reshape(*lead, n, k // group, group)
    pos = wg.amax(-1, keepdim=True).clamp(min=0) / 7.0
    neg = (-wg.amin(-1, keepdim=True)).clamp(min=0) / 8.0
    base = torch.maximum(pos, neg).clamp(min=1e-12)
    best_err = best_s = None
    for p in SHRINK:
        # Round the candidate scale to BF16 first: that is what gets stored and used.
        s = (base * p).to(torch.bfloat16).float().clamp(min=1e-30)
        err = ((torch.clamp(torch.round(wg / s), -8, 7) * s - wg) ** 2).sum(-1, keepdim=True)
        if best_err is None:
            best_err, best_s = err, s
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s, best_s)
            del better
        del err, s
    q = torch.clamp(torch.round(wg / best_s), -8, 7).to(torch.int8).reshape(*lead, n, k)
    rel = (best_err.sum() / (wg ** 2).sum().clamp(min=1e-30)).sqrt().item()
    return q, best_s.squeeze(-1).to(torch.bfloat16), rel


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """int8 [..., N, K] in [-8, 7] -> int32 [..., N, K/8]; compressed-tensors pack_to_int32 layout."""
    *lead, n, k = q.shape
    u = (q.to(torch.int32) + 8).reshape(*lead, n, k // 8, 8)
    shifts = torch.arange(8, device=q.device, dtype=torch.int32) * 4
    return (u << shifts).sum(-1, dtype=torch.int32)


def self_test(dev):
    try:
        from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
    except Exception as exc:  # pragma: no cover
        print(f"[self-test] compressed_tensors pack_to_int32 not importable ({exc}); skipping")
        return
    q = torch.randint(-8, 8, (64, 256), dtype=torch.int8, device=dev)
    ref = pack_to_int32(q.cpu(), 4)
    mine = pack_int4(q).cpu()
    assert torch.equal(ref, mine), "pack layout mismatch vs compressed_tensors"
    w = torch.randn(4, 64, 256, device=dev, dtype=torch.bfloat16)
    qq, s, rel = quantize(w)
    deq = qq.float().reshape(4, 64, 8, 32) * s.float().unsqueeze(-1)
    err = ((deq.reshape(4, 64, 256) - w.float()).norm() / w.float().norm()).item()
    assert abs(err - rel) < 1e-3 and rel < 0.12, (err, rel)
    print(f"[self-test] pack layout matches compressed_tensors; gaussian rel_rmse={rel:.4f}")


def wait_for(path, size, wait):
    while True:
        if os.path.exists(path) and (size is None or os.path.getsize(path) == size):
            return
        if not wait:
            raise FileNotFoundError(f"{path} missing or incomplete")
        time.sleep(15)


def quant_config():
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "config_groups": {
            "group_0": {
                "targets": ["re:.*\\.experts\\..*"],
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": GROUP,
                    "dynamic": False,
                    "actorder": None,
                    "observer": "mse",
                },
                "input_activations": None,
                "output_activations": None,
                "format": "pack-quantized",
            }
        },
        # Everything below stays BF16. Unmatched layers are unquantized anyway;
        # the list documents intent. The PLE table is FP8 via ple_embedding_dtype.
        "ignore": [
            "lm_head",
            "re:.*embed_tokens.*",
            "re:.*visual.*",
            "re:.*linear_attn.*",
            "re:.*self_attn.*",
            "re:.*shared_expert.*",
            "re:.*mlp\\.gate$",
            "re:.*hyper_connection.*",
            "re:.*\\.ple\\..*",
        ],
        "kv_cache_scheme": None,
        "sparsity_config": {},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16", required=True)
    ap.add_argument("--fp8", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", help="json {filename: bytes} of the BF16 repo, to detect complete files")
    ap.add_argument("--sizes-fp8", help="json {filename: bytes} of the FP8 repo")
    ap.add_argument("--wait", action="store_true", help="wait for files still downloading")
    ap.add_argument("--delete-src", action="store_true", help="delete each BF16 source shard after use")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    dev = torch.device(args.device)
    self_test(dev)
    os.makedirs(args.out, exist_ok=True)
    sizes = json.load(open(args.sizes)) if args.sizes else {}
    sizes8 = json.load(open(args.sizes_fp8)) if args.sizes_fp8 else {}
    log = open(os.path.join(args.out, "quant_log.jsonl"), "a")

    wait_for(os.path.join(args.bf16, "model.safetensors.index.json"), None, args.wait)
    src_map = json.load(open(os.path.join(args.bf16, "model.safetensors.index.json")))["weight_map"]
    files = sorted(set(src_map.values()))
    weight_map = {}
    t0 = time.time()

    # ---- 1. BF16 shards: quantize experts, copy the rest, skip the BF16 PLE table
    n_out = 0
    for fname in files:
        keys = [k for k, v in src_map.items() if v == fname]
        if all(PLE_TABLE in k for k in keys):
            print(f"[skip] {fname}: BF16 n-gram table only (FP8 copy used instead)")
            continue
        src = os.path.join(args.bf16, fname)
        wait_for(src, sizes.get(fname), args.wait)
        n_out += 1
        out_name = f"model-w4a16-{n_out:05d}.safetensors"
        out_path = os.path.join(args.out, out_name)
        if os.path.exists(out_path + ".done"):
            for k in json.load(open(out_path + ".done")):
                weight_map[k] = out_name
            print(f"[done-before] {fname} -> {out_name}")
            continue
        tf = time.time()
        out = {}
        with safe_open(src, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if PLE_TABLE in k and ".shard_" in k:
                    continue
                m = EXPERT_RE.match(k)
                if not m:
                    out[k] = sf.get_tensor(k).contiguous()
                    continue
                w = sf.get_tensor(k).to(dev)
                e_cnt = w.shape[0]
                if m.group(2) == "gate_up_proj":
                    half = w.shape[1] // 2  # vLLM loader: chunk(2, dim=1) -> [gate, up]
                    parts = [("gate_proj", w[:, :half]), ("up_proj", w[:, half:])]
                else:
                    parts = [("down_proj", w)]
                for proj, wp in parts:
                    wp = wp.contiguous()
                    q, s, rel = quantize(wp)
                    packed = pack_int4(q).cpu()
                    s = s.cpu()
                    n, kk = wp.shape[1], wp.shape[2]
                    shape = torch.tensor([n, kk], dtype=torch.int64)
                    for e in range(e_cnt):
                        base = f"{m.group(1)}.{e}.{proj}"
                        out[base + ".weight_packed"] = packed[e].clone()
                        out[base + ".weight_scale"] = s[e].clone()
                        out[base + ".weight_shape"] = shape.clone()
                    log.write(json.dumps({"tensor": f"{m.group(1)}.{proj}", "shape": list(wp.shape),
                                          "rel_rmse": round(rel, 5)}) + "\n")
                    log.flush()
                    del q, packed, s, wp
                del w, parts
                torch.cuda.empty_cache()
        save_file(out, out_path + ".tmp", metadata={"format": "pt"})
        os.replace(out_path + ".tmp", out_path)
        json.dump(list(out.keys()), open(out_path + ".done", "w"))
        for k in out:
            weight_map[k] = out_name
        print(f"[w4a16] {fname} -> {out_name}: {len(out)} tensors in {time.time() - tf:.1f}s "
              f"(total {time.time() - t0:.0f}s)", flush=True)
        del out
        if args.delete_src:
            os.remove(src)

    # ---- 2. FP8 n-gram table from Qwen/Qwen4-35B-A3B-FP8
    wait_for(os.path.join(args.fp8, "model.safetensors.index.json"), None, args.wait)
    fp8_map = json.load(open(os.path.join(args.fp8, "model.safetensors.index.json")))["weight_map"]
    ple_keys = {k: v for k, v in fp8_map.items() if PLE_TABLE in k}
    n_shards = sum(1 for k in ple_keys if ".shard_" in k)
    assert n_shards == 128 and any(k.endswith("ngram_embedding.weight_scale") for k in ple_keys), \
        f"unexpected FP8 table layout: {n_shards} shards"
    for i, fname in enumerate(sorted(set(ple_keys.values())), 1):
        src = os.path.join(args.fp8, fname)
        wait_for(src, sizes8.get(fname), args.wait)
        out_name = f"model-fp8-ple-{i:05d}.safetensors"
        out_path = os.path.join(args.out, out_name)
        file_keys = [k for k, v in fp8_map.items() if v == fname]
        mine = [k for k in file_keys if k in ple_keys]
        if not os.path.exists(out_path):
            if len(mine) == len(file_keys):
                os.link(src, out_path)  # byte-identical, no extra disk
            else:
                with safe_open(src, framework="pt", device="cpu") as sf:
                    save_file({k: sf.get_tensor(k).contiguous() for k in mine}, out_path + ".tmp",
                              metadata={"format": "pt"})
                os.replace(out_path + ".tmp", out_path)
        with safe_open(out_path, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                weight_map[k] = out_name
        print(f"[fp8-ple] {fname} -> {out_name} ({len(mine)} tensors)", flush=True)

    # ---- 3. index, config, tokenizer/processor files
    total = 0
    for f in set(weight_map.values()):
        total += os.path.getsize(os.path.join(args.out, f))
    json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))},
              open(os.path.join(args.out, "model.safetensors.index.json"), "w"), indent=2)
    cfg = json.load(open(os.path.join(args.bf16, "config.json")))
    cfg["text_config"]["ple_embedding_dtype"] = "float8_e4m3fn"
    cfg["quantization_config"] = quant_config()
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=2)
    for root, _dirs, fnames in os.walk(args.bf16):
        if "/.cache" in root or root.endswith(".cache"):
            continue
        for f in fnames:
            if f.endswith(".safetensors") or f in ("config.json", "model.safetensors.index.json",
                                                  "README.md", ".gitattributes"):
                continue
            rel = os.path.relpath(os.path.join(root, f), args.bf16)
            dst = os.path.join(args.out, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(os.path.join(root, f), dst)
    print(f"[done] {len(weight_map)} tensors, {total / 1e9:.2f} GB, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())

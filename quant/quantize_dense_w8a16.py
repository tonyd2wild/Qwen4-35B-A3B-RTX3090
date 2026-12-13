#!/usr/bin/env python3
"""Quantize Qwen4-35B-A3B dense layers (lm_head, linear_attn, self_attn, shared_expert)
to compressed-tensors Marlin W8A16 (or W4A16) on top of W4A16-FP8PLE.

Untouched shards (experts + FP8 PLE table) are hard-linked when --src and --out share
a filesystem (falling back to copy if cross-device) so no extra disk is used for them.
"""
import argparse
import errno
import json
import os
import re
import shutil
import time
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32, unpack_from_int32

SHRINK_4 = [1.0, 0.975, 0.95, 0.925, 0.9, 0.875, 0.85, 0.825, 0.8, 0.775, 0.75]
SHRINK_8 = [1.0, 0.99, 0.975, 0.95]

DENSE_RE = re.compile(
    r"^model\.language_model\.layers\.\d+\.("
    r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|"
    r"self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.shared_expert\.(gate_proj|up_proj|down_proj)"
    r")\.weight$"
)


def quantize_2d(w: torch.Tensor, num_bits: int, group_size: int, dev: torch.device):
    n, k = w.shape
    assert k % group_size == 0, f"k={k} not divisible by group={group_size}"
    qmax = (1 << (num_bits - 1)) - 1
    qmin = -(1 << (num_bits - 1))
    wf = w.to(dev).float().reshape(n, k // group_size, group_size)
    pos = wf.amax(-1, keepdim=True).clamp(min=0) / float(qmax)
    neg = (-wf.amin(-1, keepdim=True)).clamp(min=0) / float(-qmin)
    base = torch.maximum(pos, neg).clamp(min=1e-12)
    shrinks = SHRINK_4 if num_bits <= 4 else SHRINK_8
    best_err = best_s = None
    for p in shrinks:
        s = (base * p).to(torch.bfloat16).float().clamp(min=1e-30)
        err = ((torch.clamp(torch.round(wf / s), qmin, qmax) * s - wf) ** 2).sum(-1, keepdim=True)
        if best_err is None:
            best_err, best_s = err, s
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s, best_s)
    q = torch.clamp(torch.round(wf / best_s), qmin, qmax).to(torch.int8).reshape(n, k)
    rel = (best_err.sum() / (wf ** 2).sum().clamp(min=1e-30)).sqrt().item()
    packed = pack_to_int32(q, num_bits).cpu()
    # sanity check first tensor only or caller handles
    return q.cpu(), packed, best_s.squeeze(-1).to(torch.bfloat16).cpu(), rel


def target_bits(name: str, mode: str):
    if name == "lm_head.weight":
        return 8, 128
    if mode == "lmhead":
        return None
    if DENSE_RE.match(name):
        if mode == "dense-w8a16":
            return 8, 128
        elif mode == "attn-w4a16":
            return 4, 32
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Source Qwen4-35B-A3B-W4A16-FP8PLE directory")
    ap.add_argument("--out", required=True, help="Output quantized checkpoint directory")
    ap.add_argument("--mode", choices=["lmhead", "dense-w8a16", "attn-w4a16"], default="dense-w8a16")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    dev = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    idx = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))
    wmap = idx["weight_map"]
    by_file = {}
    for k, f in wmap.items():
        by_file.setdefault(f, []).append(k)

    new_map = {}
    stats = []
    t0 = time.time()
    checked_roundtrip = set()

    for fname in sorted(by_file):
        keys = by_file[fname]
        touched = [k for k in keys if target_bits(k, args.mode) is not None]
        src_path = os.path.join(args.src, fname)
        dst_path = os.path.join(args.out, fname)
        if os.path.lexists(dst_path):
            os.remove(dst_path)
        if not touched:
            try:
                os.link(src_path, dst_path)
            except OSError as exc:
                if exc.errno == errno.EXDEV:
                    shutil.copy2(src_path, dst_path)
                else:
                    raise
            for k in keys:
                new_map[k] = fname
            continue

        out_t = {}
        with safe_open(src_path, framework="pt", device="cpu") as sf:
            for k in keys:
                t = sf.get_tensor(k)
                spec = target_bits(k, args.mode)
                if spec is None:
                    out_t[k] = t.contiguous()
                    new_map[k] = fname
                else:
                    bits, gs = spec
                    q, packed, scale, rel = quantize_2d(t, bits, gs, dev)
                    if bits not in checked_roundtrip:
                        unp = unpack_from_int32(packed, bits, torch.Size(t.shape))
                        assert torch.equal(unp, q), f"roundtrip fail on {k}"
                        checked_roundtrip.add(bits)
                    base = k[:-len(".weight")]
                    out_t[base + ".weight_packed"] = packed.contiguous()
                    out_t[base + ".weight_scale"] = scale.contiguous()
                    out_t[base + ".weight_shape"] = torch.tensor(list(t.shape), dtype=torch.int64)
                    for suf in (".weight_packed", ".weight_scale", ".weight_shape"):
                        new_map[base + suf] = fname
                    stats.append((k, bits, list(t.shape), round(rel, 5)))
        save_file(out_t, dst_path + ".tmp", metadata={"format": "pt"})
        os.replace(dst_path + ".tmp", dst_path)
        print(f"[{args.mode}] rewrote {fname}: quantized {len(touched)}/{len(keys)} tensors ({time.time()-t0:.1f}s)", flush=True)

    # compute total_size (following symlinks for untouched shards)
    total_size = sum(os.path.getsize(os.path.join(args.out, f)) for f in set(new_map.values()))
    json.dump({"metadata": {"total_size": total_size}, "weight_map": dict(sorted(new_map.items()))},
              open(os.path.join(args.out, "model.safetensors.index.json"), "w"), indent=2)

    cfg = json.load(open(os.path.join(args.src, "config.json")))
    qc = cfg["quantization_config"]
    qc["ignore"] = [
        "re:.*embed_tokens.*",
        "re:.*visual.*",
        "re:.*linear_attn\\.in_proj_ba.*",
        "re:.*linear_attn\\.in_proj_[ab]$",
        "re:.*linear_attn\\.conv1d.*",
        "re:.*self_attn\\.indexer.*",
        "re:.*mlp\\.gate$",
        "re:.*shared_expert_gate.*",
        "re:.*hyper_connection.*",
        "re:.*\\.ple\\..*",
        "re:.*mtp\\..*",
    ]
    if args.mode == "lmhead":
        qc["ignore"].extend([
            "re:.*linear_attn.*",
            "re:.*self_attn.*",
            "re:.*shared_expert.*",
        ])
    qc["config_groups"]["group_1"] = {
        "targets": ["re:.*lm_head$"],
        "weights": {
            "num_bits": 8,
            "type": "int",
            "symmetric": True,
            "strategy": "group",
            "group_size": 128,
            "dynamic": False,
            "actorder": None,
            "observer": "mse",
        },
        "input_activations": None,
        "output_activations": None,
        "format": "pack-quantized",
    }
    if args.mode in ("dense-w8a16", "attn-w4a16"):
        bits = 8 if args.mode == "dense-w8a16" else 4
        gs = 128 if bits == 8 else 32
        qc["config_groups"]["group_2"] = {
            "targets": [
                "re:^language_model\\.model\\.layers\\.\\d+\\.linear_attn\\.(in_proj_qkv|in_proj_z|in_proj_qkvz|out_proj)$",
                "re:^language_model\\.model\\.layers\\.\\d+\\.self_attn\\.(q_proj|k_proj|v_proj|qkv_proj|o_proj)$",
                "re:^language_model\\.model\\.layers\\.\\d+\\.mlp\\.shared_expert\\.(gate_proj|up_proj|gate_up_proj|down_proj)$",
            ],
            "weights": {
                "num_bits": bits,
                "type": "int",
                "symmetric": True,
                "strategy": "group",
                "group_size": gs,
                "dynamic": False,
                "actorder": None,
                "observer": "mse",
            },
            "input_activations": None,
            "output_activations": None,
            "format": "pack-quantized",
        }
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=2)

    for fn in os.listdir(args.src):
        if fn.endswith(".safetensors") or fn in ("config.json", "model.safetensors.index.json") or fn.startswith("."):
            continue
        sp = os.path.join(args.src, fn)
        dp = os.path.join(args.out, fn)
        if os.path.isfile(sp) and not os.path.exists(dp):
            shutil.copy2(sp, dp)

    max_r = max(r for _, _, _, r in stats)
    mean_r = sum(r for _, _, _, r in stats) / len(stats)
    print(f"[DONE {args.mode}] {len(stats)} dense tensors quantized | mean_rel={mean_r:.5f} max_rel={max_r:.5f} | {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

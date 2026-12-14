#!/usr/bin/env python3
"""Cross-check the fused BF16 expert layout against Qwen's FP8 per-expert weights.

BF16 repo:  layers.L.mlp.experts.gate_up_proj [E, 2*I, H], down_proj [E, H, I]
FP8 repo:   layers.L.mlp.experts.e.{gate,up,down}_proj.weight (+ weight_scale_inv, 128x128 blocks)
Prints the cosine similarity of BF16 slices vs dequantized FP8 for a few experts.
Expect ~0.999+ for gate=rows[:I], up=rows[I:], and low values for the swapped pairing.
"""
import json
import os
import sys

import torch
from safetensors import safe_open


def load(root, name):
    wm = json.load(open(os.path.join(root, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(root, wm[name]), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def dequant_fp8(w, s):
    rows, cols = w.shape
    s = s.float().repeat_interleave(128, 0)[:rows].repeat_interleave(128, 1)[:, :cols]
    return w.float() * s


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0).item()


def main(bf16, fp8, layer=0, experts=(0, 1, 2, 100, 255)):
    p = f"model.language_model.layers.{layer}.mlp.experts"
    gu = load(bf16, f"{p}.gate_up_proj")
    dn = load(bf16, f"{p}.down_proj")
    half = gu.shape[1] // 2
    ok = True
    checked = 0
    for e in experts:
        try:
            load(fp8, f"{p}.{e}.gate_proj.weight")
        except (FileNotFoundError, KeyError):
            print(f"expert {e}: FP8 shard not downloaded, skipped")
            continue
        checked += 1
        g8 = dequant_fp8(load(fp8, f"{p}.{e}.gate_proj.weight"), load(fp8, f"{p}.{e}.gate_proj.weight_scale_inv"))
        u8 = dequant_fp8(load(fp8, f"{p}.{e}.up_proj.weight"), load(fp8, f"{p}.{e}.up_proj.weight_scale_inv"))
        try:
            d8 = dequant_fp8(load(fp8, f"{p}.{e}.down_proj.weight"), load(fp8, f"{p}.{e}.down_proj.weight_scale_inv"))
        except (FileNotFoundError, KeyError):
            d8 = None  # down_proj has no ordering ambiguity; only checked if present
        r = {
            "gate=rows[:I]": cos(gu[e, :half], g8),
            "up=rows[I:]": cos(gu[e, half:], u8),
            "swapped gate": cos(gu[e, half:], g8),
        }
        if d8 is not None:
            r["down"] = cos(dn[e], d8)
        print(f"layer {layer} expert {e}: " + ", ".join(f"{k} {v:.5f}" for k, v in r.items()))
        ok &= r["gate=rows[:I]"] > 0.99 and r["up=rows[I:]"] > 0.99 and r.get("down", 1.0) > 0.99
    ok &= checked > 0
    print("LAYOUT OK" if ok else "LAYOUT MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))

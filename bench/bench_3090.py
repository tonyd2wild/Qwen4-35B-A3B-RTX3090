#!/usr/bin/env python3
"""3090 Qwen4+DFlash2 benchmark matching Dec 5 protocol."""
import concurrent.futures as cf
import json
import random
import re
import sys
import time
import urllib.request

import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from texts import PASSAGES

ROOT = sys.argv[1].rstrip("/")
MODEL = sys.argv[2]
LABEL = sys.argv[3]
OUT = sys.argv[4]

PROSE_PROMPTS = [
    "Explain how a refrigerator works to a 12-year-old in clear detail, covering the compressor, condenser, expansion valve, and evaporator.",
    "Write a detailed overview of how the steam engine transformed 19th-century manufacturing, shipping, and urban life.",
    "Describe the history of mechanical timekeeping from pendulum clocks to quartz oscillators and atomic clocks.",
    "Explain how ocean tides work, including spring tides, neap tides, and why coastlines experience different tidal ranges.",
]

CODE_PROMPTS = [
    "Write a complete Python implementation of an LRU cache using a doubly linked list and hash map, including thread safety, TTL expiration, and full unit tests.",
    "Implement a production-ready async HTTP rate limiter in Python supporting token bucket and sliding window algorithms, plus pytest unit tests.",
    "Write a single-file Python B+ tree implementation with insert, delete, range query, node splitting/merging, and randomized property tests.",
    "Write a clean Python parser and evaluator for arithmetic expressions with variables, unary operators, functions, and detailed syntax errors, plus unit tests.",
]


def get_text(path):
    with urllib.request.urlopen(ROOT + path, timeout=30) as r:
        return r.read().decode("utf-8", errors="replace")


def read_spec_metrics():
    txt = get_text("/metrics")
    m = {}
    for k in (
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
    ):
        mm = re.search(rf"^{re.escape(k)}\{{[^}}]*\}}\s+([0-9.eE+-]+)", txt, re.M)
        m[k] = float(mm.group(1)) if mm else 0.0
    kv_tok = None
    mm = re.search(r'kv_cache_size_tokens="(\d+)"', txt)
    if mm:
        kv_tok = int(mm.group(1))
    return m, kv_tok


def spec_delta(a, b):
    dd = b["vllm:spec_decode_num_drafts_total"] - a["vllm:spec_decode_num_drafts_total"]
    dt = b["vllm:spec_decode_num_draft_tokens_total"] - a["vllm:spec_decode_num_draft_tokens_total"]
    da = b["vllm:spec_decode_num_accepted_tokens_total"] - a["vllm:spec_decode_num_accepted_tokens_total"]
    al = (1.0 + da / dd) if dd > 0 else None
    ar = (da / dt) if dt > 0 else None
    return (round(al, 3) if al is not None else None), (round(ar, 3) if ar is not None else None)


def stream_one(prompt, max_tokens=512, temperature=0.7, ignore_eos=True):
    prompt = f"[run {random.getrandbits(32):08x}] " + prompt
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": temperature,
        "max_tokens": max_tokens,
        "ignore_eos": ignore_eos,
        "reasoning_effort": "none",
    }
    if temperature > 0:
        body.update({"top_p": 0.8, "top_k": 20, "presence_penalty": 1.5})
    req = urllib.request.Request(
        ROOT + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = t_last = None
    usage = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
    n = (usage or {}).get("completion_tokens", 0)
    pt = (usage or {}).get("prompt_tokens", 0)
    ttft = round((t_first or time.perf_counter()) - t0, 3)
    tps = round((n - 1) / (t_last - t_first), 1) if (n > 1 and t_first and t_last and t_last > t_first) else 0.0
    return {"prompt_tokens": pt, "tokens": n, "ttft_s": ttft, "decode_tok_s": tps}


def run_seq(prompts, temperature):
    m0, _ = read_spec_metrics()
    runs = [stream_one(p, 512, temperature, True) for p in prompts]
    m1, _ = read_spec_metrics()
    al, ar = spec_delta(m0, m1)
    mean_tps = round(sum(r["decode_tok_s"] for r in runs) / len(runs), 2)
    return {
        "decode_tok_s": mean_tps,
        "runs": [r["decode_tok_s"] for r in runs],
        "tokens": [r["tokens"] for r in runs],
        "al": al,
        "accept_rate": ar,
    }


def run_conc(prompts, temperature):
    m0, _ = read_spec_metrics()
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(len(prompts)) as ex:
        runs = list(ex.map(lambda p: stream_one(p, 512, temperature, True), prompts))
    wall = time.perf_counter() - t0
    m1, _ = read_spec_metrics()
    al, ar = spec_delta(m0, m1)
    toks = sum(r["tokens"] for r in runs)
    return {
        "aggregate_tok_s": round(toks / wall, 1),
        "tokens": toks,
        "per_stream": [r["decode_tok_s"] for r in runs],
        "al": al,
        "accept_rate": ar,
    }


def main():
    stream_one("Say hello in five words.", max_tokens=16, temperature=0.0, ignore_eos=False)
    _, kv_tok = read_spec_metrics()
    res = {
        "label": LABEL,
        "root": ROOT,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "kv_cache_size_tokens": kv_tok,
    }
    print(f"[{LABEL}] kv_tokens={kv_tok}", flush=True)
    res["prose_c1"] = run_seq(PROSE_PROMPTS[:3], 0.7)
    print("prose_c1:", res["prose_c1"], flush=True)
    res["code_c1"] = run_seq(CODE_PROMPTS[:3], 0.7)
    print("code_c1:", res["code_c1"], flush=True)
    res["prose_c1_greedy"] = run_seq(PROSE_PROMPTS[:2], 0.0)
    print("prose_c1_greedy:", res["prose_c1_greedy"], flush=True)
    res["code_c1_greedy"] = run_seq(CODE_PROMPTS[:2], 0.0)
    print("code_c1_greedy:", res["code_c1_greedy"], flush=True)
    res["prose_c4"] = run_conc(PROSE_PROMPTS[:4], 0.7)
    print("prose_c4:", res["prose_c4"], flush=True)
    res["code_c4"] = run_conc(CODE_PROMPTS[:4], 0.7)
    print("code_c4:", res["code_c4"], flush=True)

    s_short = stream_one("What is 2 + 2?", max_tokens=8, temperature=0.0, ignore_eos=False)
    res["ttft_short"] = {"prompt_tokens": s_short["prompt_tokens"], "ttft_s": s_short["ttft_s"]}
    base = PASSAGES["prose"] + "\n\n" + PASSAGES["code"] + "\n\n" + PASSAGES["math"] + "\n\n"
    s_2k = stream_one((base * 4) + "Summarize the text above in two sentences.", max_tokens=16, temperature=0.0, ignore_eos=False)
    res["ttft_2k"] = {"prompt_tokens": s_2k["prompt_tokens"], "ttft_s": s_2k["ttft_s"]}
    res["ttft_9k"] = []
    for _ in range(2):
        s_9k = stream_one((base * 16) + "Summarize the text above in two sentences.", max_tokens=16, temperature=0.0, ignore_eos=False)
        res["ttft_9k"].append({"prompt_tokens": s_9k["prompt_tokens"], "ttft_s": s_9k["ttft_s"]})
    print("ttft:", res["ttft_short"], res["ttft_2k"], res["ttft_9k"], flush=True)

    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(f"Saved {OUT}", flush=True)


if __name__ == "__main__":
    main()

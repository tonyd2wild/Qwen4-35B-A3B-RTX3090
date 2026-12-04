#!/usr/bin/env python3
"""Quality gate + speed bench for an OpenAI-compatible Qwen4 endpoint (stdlib only).

usage: bench_qwen4.py BASE_URL MODEL OUT.json [--skip-speed | --speed-only] [--natural]
  BASE_URL like http://127.0.0.1:8017/v1

Checks (temperature 0, reasoning off unless noted):
  chat       short factual + arithmetic answer
  image      synthetic PNG (red circle, blue square, the number 43) -> describe
  tool       one function tool; the model must call it with the right argument
  ppl        mean NLL / perplexity of fixed passages via prompt_logprobs
Speed (every request starts with a random run id, so the prefix cache never helps):
  single     C1 x3: 3 prompts one at a time, 512 tokens each (ignore_eos),
             decode tok/s = (tokens-1)/(t_last-t_first), TTFT
  conc4      C4 x1: 4 prompts at once, 512 tokens each, aggregate tok/s
  ttft_long  TTFT of a ~2k and ~9k token prompt (prefill)
"""
import base64
import concurrent.futures as cf
import io
import json
import math
import random
import struct
import sys
import time
import urllib.request
import zlib

sys.path.insert(0, __file__.rsplit("/", 1)[0])

BASE = sys.argv[1].rstrip("/")
MODEL = sys.argv[2]
OUT = sys.argv[3]
SKIP_SPEED = "--skip-speed" in sys.argv
SPEED_ONLY = "--speed-only" in sys.argv
NATURAL = "--natural" in sys.argv  # stop at EOS (use for speculative decoding A/B), max 1024 tokens
NO_THINK = {"reasoning_effort": "none"}

PROMPTS = [
    "Write a Python function that parses an ISO-8601 date string and returns the weekday name, with a docstring and three unit tests.",
    "Explain how a refrigerator works to a 12-year-old, in about 300 words.",
    "List 15 practical tips for keeping a small retail store organized, one sentence each.",
    "A train leaves at 3:40 PM going 72 mph; a second leaves the same station at 4:10 PM going 90 mph on the same track. When does the second catch the first? Show the steps.",
    "Write a short product description (about 200 words) for a waterproof hiking boot, then give 5 bullet-point specs.",
    "Translate into Spanish and French: 'The store opens at ten tomorrow, and the new shoes arrive on Friday morning.' Then explain two grammar differences between the translations.",
]

from texts import PASSAGES  # noqa: E402



def post(path, payload, timeout=900):
    req = urllib.request.Request(BASE + path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat(messages, max_tokens=300, **extra):
    p = {"model": MODEL, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens}
    p.update(NO_THINK)
    p.update(extra)
    return post("/chat/completions", p)


# ---------- synthetic test image (no PIL needed) ----------
FONT = {  # 5x7 digits
    "4": ["10010", "10010", "10010", "11111", "00010", "00010", "00010"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
}


def make_png(w=448, h=448):
    px = [[(255, 255, 255)] * w for _ in range(h)]
    cx, cy, r = 120, 130, 80  # red circle
    for y in range(h):
        for x in range(w):
            if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                px[y][x] = (220, 30, 30)
    for y in range(60, 200):  # blue square
        for x in range(260, 400):
            px[y][x] = (30, 60, 220)
    s, ox, oy = 16, 140, 250  # the number 43, black, 16 px per font cell
    for d, ch in enumerate("43"):
        for ry, row in enumerate(FONT[ch]):
            for rx, bit in enumerate(row):
                if bit == "1":
                    for y in range(oy + ry * s, oy + (ry + 1) * s):
                        for x in range(ox + d * 6 * s + rx * s, ox + d * 6 * s + (rx + 1) * s):
                            px[y][x] = (0, 0, 0)
    raw = b"".join(b"\x00" + bytes(c for p in row for c in p) for row in px)

    def chunk(t, data):
        return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def check_chat():
    r = chat([{"role": "user", "content": "In one short paragraph: what is the capital of Australia, and what is 17 * 23?"}])
    txt = r["choices"][0]["message"].get("content") or ""
    ok = "canberra" in txt.lower() and "391" in txt
    return {"ok": ok, "text": txt[:600]}


def check_image():
    b64 = base64.b64encode(make_png()).decode()
    r = chat([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
        {"type": "text", "text": "Describe this image: list each shape with its color, and any number you see."}]}])
    txt = (r["choices"][0]["message"].get("content") or "").lower()
    ok = "circle" in txt and "red" in txt and ("square" in txt or "rectangle" in txt) and "blue" in txt and "43" in txt
    return {"ok": ok, "text": txt[:600], "prompt_tokens": r["usage"]["prompt_tokens"]}


def check_tool():
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"]}}}]
    r = chat([{"role": "user", "content": "What's the weather in Tokyo right now, in celsius?"}], tools=tools,
             tool_choice="auto")
    msg = r["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    ok = False
    args = None
    if calls:
        fn = calls[0]["function"]
        try:
            args = json.loads(fn["arguments"])
        except Exception:
            args = fn.get("arguments")
        ok = fn["name"] == "get_weather" and isinstance(args, dict) and "tokyo" in str(args.get("city", "")).lower()
    return {"ok": ok, "tool_calls": calls, "content": (msg.get("content") or "")[:300],
            "finish_reason": r["choices"][0]["finish_reason"]}


def check_ppl():
    out = {}
    for name, text in PASSAGES.items():
        r = post("/completions", {"model": MODEL, "prompt": text, "max_tokens": 1, "temperature": 0.0,
                                  "prompt_logprobs": 0})
        lps = []
        for tok in r["choices"][0].get("prompt_logprobs") or []:
            if not tok:
                continue
            best = next(iter(tok.values()))
            lps.append(best["logprob"])
        nll = -sum(lps) / max(1, len(lps))
        out[name] = {"tokens": len(lps), "nll": round(nll, 4), "ppl": round(math.exp(nll), 3)}
    return out


def stream(prompt, max_tokens=512, ignore_eos=True):
    if NATURAL and max_tokens >= 512:
        max_tokens, ignore_eos = 1024, False
    prompt = "[run %08x] " % random.getrandbits(32) + prompt  # defeat prefix caching
    p = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "stream": True,
         "stream_options": {"include_usage": True}, "temperature": 0.0, "max_tokens": max_tokens,
         "ignore_eos": ignore_eos}
    p.update(NO_THINK)
    req = urllib.request.Request(BASE + "/chat/completions", json.dumps(p).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    t_first = t_last = None
    usage = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            j = json.loads(data)
            if j.get("usage"):
                usage = j["usage"]
            for ch in j.get("choices", []):
                d = ch.get("delta", {})
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    now = time.time()
                    t_first = t_first or now
                    t_last = now
    n = usage["completion_tokens"] if usage else 0
    return {"ttft": round((t_first or time.time()) - t0, 3),
            "tokens": n, "decode_tps": round((n - 1) / (t_last - t_first), 2) if n > 1 and t_last > t_first else None,
            "wall": round(time.time() - t0, 2), "prompt_tokens": usage["prompt_tokens"] if usage else None}


def speed():
    res = {}
    stream("Say hi.", 16)  # warm-up
    stream("Say hi again.", 16)
    single = [stream(p) for p in PROMPTS[:3]]
    tps = [s["decode_tps"] for s in single if s["decode_tps"]]
    res["single"] = {"runs": single, "decode_tps_mean": round(sum(tps) / len(tps), 2),
                     "ttft_median": sorted(s["ttft"] for s in single)[len(single) // 2]}
    for conc in (4,):
        jobs = PROMPTS[:conc]
        t0 = time.time()
        with cf.ThreadPoolExecutor(conc) as ex:
            runs = list(ex.map(stream, jobs))
        wall = time.time() - t0
        toks = sum(r["tokens"] for r in runs)
        res[f"conc{conc}"] = {"requests": len(jobs), "tokens": toks, "wall": round(wall, 2),
                              "aggregate_tps": round(toks / wall, 2),
                              "per_stream_decode_tps_mean": round(sum(r["decode_tps"] or 0 for r in runs) / len(runs), 2),
                              "ttft_median": sorted(r["ttft"] for r in runs)[len(runs) // 2]}
    base = PASSAGES["prose"] + "\n\n" + PASSAGES["code"] + "\n\n" + PASSAGES["math"] + "\n\n"
    for label, reps in (("~2k", 4), ("~9k", 16)):
        prompt = (base * reps) + "Summarize the text above in two sentences."
        res[f"ttft_{label}"] = stream(prompt, 32)
    return res


def main():
    out = {"base": BASE, "model": MODEL, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    checks = () if SPEED_ONLY else (("chat", check_chat), ("image", check_image), ("tool", check_tool), ("ppl", check_ppl))
    for name, fn in checks:
        try:
            out[name] = fn()
        except Exception as exc:
            out[name] = {"ok": False, "error": repr(exc)[:500]}
        print(name, json.dumps(out[name])[:700], flush=True)
    if not SKIP_SPEED:
        out["speed"] = speed()
        print("speed", json.dumps({k: (v if k.startswith("ttft") else {kk: vv for kk, vv in v.items() if kk != "runs"})
                                   for k, v in out["speed"].items()}), flush=True)
    json.dump(out, open(OUT, "w"), indent=2)


if __name__ == "__main__":
    main()

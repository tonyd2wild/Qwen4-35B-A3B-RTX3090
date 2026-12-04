#!/usr/bin/env python3
"""Token-level comparison of two OpenAI-compatible endpoints serving the same model.

For each fixed text, asks both servers for the log-probability of every prompt token (plus the top-1) and
reports:
  nll_a / nll_b        mean negative log-likelihood of the text under each server
  mean_abs_dlogprob    mean |logprob_a - logprob_b| over the actual tokens
  top1_agree           share of positions where both servers' most likely next token is the same

usage: compare_logprobs.py URL_A MODEL_A URL_B MODEL_B OUT.json
  URL like http://host:port/v1. vLLM servers are read with `prompt_logprobs`; servers that do not return
  it (SGLang) are read with SGLang's native /generate (`return_logprob`, `logprob_start_len: 0`).
"""
import json
import sys
import urllib.request

if len(sys.argv) < 6:
    sys.exit(__doc__)
A, MA, B, MB, OUT = sys.argv[1:6]
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from texts import TEXTS  # noqa: E402


def _post(url, payload):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def plp(url, model, text):
    """-> list of (actual_token_id, actual_logprob, top1_token_id), one per prompt position after the first."""
    out = _post(url.rstrip("/") + "/completions", {
        "model": model, "prompt": text, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 1})
    rows = out["choices"][0].get("prompt_logprobs")
    if rows:  # vLLM: position 0 has no logprob
        res = []
        for pos in rows[1:]:
            items = [(int(t), v) for t, v in pos.items()]
            top1 = min(items, key=lambda kv: kv[1]["rank"])[0]
            # with prompt_logprobs=1 vLLM lists the actual token first, then the top-1 if it differs
            actual_id, actual = items[0]
            res.append((actual_id, actual["logprob"], top1))
        return res
    # SGLang native API
    root = url.rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    meta = _post(root + "/generate", {"text": text, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
                                      "return_logprob": True, "logprob_start_len": 0,
                                      "top_logprobs_num": 1})["meta_info"]
    toks, tops = meta["input_token_logprobs"], meta["input_top_logprobs"]
    return [(int(t[1]), t[0], int(tp[0][1])) for t, tp in zip(toks[1:], tops[1:])]


def main():
    report = {"a": [A, MA], "b": [B, MB], "texts": {}}
    tot_n = tot_abs = tot_agree = 0
    for name, text in TEXTS.items():
        ra, rb = plp(A, MA, text), plp(B, MB, text)
        assert [x[0] for x in ra] == [x[0] for x in rb], f"{name}: tokenization differs"
        n = len(ra)
        abs_d = sum(abs(x[1] - y[1]) for x, y in zip(ra, rb))
        agree = sum(1 for x, y in zip(ra, rb) if x[2] == y[2])
        report["texts"][name] = {
            "tokens": n,
            "nll_a": round(-sum(x[1] for x in ra) / n, 4),
            "nll_b": round(-sum(y[1] for y in rb) / n, 4),
            "mean_abs_dlogprob": round(abs_d / n, 4),
            "top1_agree": round(agree / n, 4),
        }
        tot_n += n
        tot_abs += abs_d
        tot_agree += agree
        print(name, report["texts"][name], flush=True)
    report["overall"] = {"tokens": tot_n, "mean_abs_dlogprob": round(tot_abs / tot_n, 4),
                         "top1_agree": round(tot_agree / tot_n, 4)}
    print("overall", report["overall"])
    json.dump(report, open(OUT, "w"), indent=2)


if __name__ == "__main__":
    main()

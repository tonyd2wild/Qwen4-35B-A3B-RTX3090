#!/usr/bin/env python3
"""Per-token prompt logprobs on the 6 fixed texts (same method as bench/compare_logprobs.py).

  nll_ref.py dump    V1_URL MODEL OUT.json            save a reference (e.g. the stock MTP=1 server)
  nll_ref.py compare V1_URL MODEL REF.json OUT.json   NLL + top-1 agreement + mean |dlogprob| vs the reference
Mean NLL is token-weighted over all texts. V1_URL includes /v1, e.g. http://127.0.0.1:8017/v1
results/nll_ref_mtp1_bf16kv.json is the reference the nll_*.json results were compared against.
"""
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from texts import TEXTS  # noqa: E402


def plp(url, model, text):
    req = urllib.request.Request(url.rstrip("/") + "/completions", json.dumps({
        "model": model, "prompt": text, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 1}).encode(),
        {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        rows = json.loads(r.read())["choices"][0]["prompt_logprobs"]
    res = []
    for pos in rows[1:]:
        items = [(int(t), v) for t, v in pos.items()]
        top1 = min(items, key=lambda kv: kv[1]["rank"])[0]
        res.append((items[0][0], items[0][1]["logprob"], top1))
    return res


def main():
    mode, url, model = sys.argv[1:4]
    cur = {name: plp(url, model, text) for name, text in TEXTS.items()}
    n = sum(len(v) for v in cur.values())
    nll = -sum(x[1] for v in cur.values() for x in v) / n
    report = {"url": url, "tokens": n, "mean_nll": round(nll, 4)}
    if mode == "dump":
        report["rows"] = cur
        json.dump(report, open(sys.argv[4], "w"))
    else:
        ref = json.load(open(sys.argv[4]))["rows"]
        agree = absd = m = 0
        for name, rows in cur.items():
            rr = ref[name]
            assert [x[0] for x in rows] == [x[0] for x in rr], f"{name}: tokenization differs"
            for x, y in zip(rows, rr):
                agree += x[2] == y[2]
                absd += abs(x[1] - y[1])
                m += 1
        report.update(top1_agree=round(agree / m, 4), mean_abs_dlogprob=round(absd / m, 4),
                      ref_mean_nll=json.load(open(sys.argv[4]))["mean_nll"])
        json.dump(report, open(sys.argv[5], "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}))


if __name__ == "__main__":
    main()

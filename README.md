# Qwen4-35B-A3B on 2x RTX 3090 (W8A16-Dense + DFlash2 + FP8 KV)

Run [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (vision + text, Apache-2.0) across two 24 GB RTX 3090s (`TP=2`, NVLink, **240 W**, **vision enabled**) at **`910,176` KV tokens (`3.47x @ 262K`)**, up to **`429 tok/s` greedy code** / **`875 tok/s` 4-stream code**, and **`2.3x` faster** real multi-agent batches using [Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE).

![Qwen4-35B-A3B 2x RTX 3090 Benchmark Comparison](assets/benchmark_comparison.png)

> **What's New (Dec 13–14, 2026):** Quantizing the target's 251 dense layers (`lm_head`, `linear_attn`, `self_attn`, `shared_expert`) to **W8A16 Marlin (`g=128`)** + **FP8 KV** turns real multi-agent prefix-cached batches from **220–242 s down to 95–101 s (`2.3x` faster, ~85% cache hits)** at `843K` KV — and setting `UTIL=0.97 MAX_SEQS=8` cuts CUDA graph VRAM by `0.50 GiB/GPU` to lift KV cache to **`910,176` tokens (`3.47x @ 262K`)** with zero quality loss.

Unofficial community recipe, not affiliated with Qwen / Alibaba, vLLM, or RadixArk. Historical writeups and older logs live in [`archive/`](archive/README.md).

---

## Choose Your Profile

All profiles keep vision enabled (`image <= 4`), use `vllm/vllm-openai@sha256:63a160da...`, serve `qwen4-35b-a3b-w4a16`, and run at **240 W**.

| Profile | Best For | 1u Code (Sampled / Greedy) | 4u (Prose / Code) | KV Pool (`@ 262K`) | Launch Command |
|---|---|---:|---:|---:|---|
| **Production / Agents ★ (`seqs=8`)** | **Max KV + cached agent workloads (<=8 concurrent)** | **354 / 369** | **505 / 796** | **910,176 (`3.47x`)** | `MODEL_DIR=~/models/Qwen4-35B-A3B-W8Dense P2P=1 KV=fp8 UTIL=0.97 MAX_SEQS=8 ./launch/launch_tp2_dflash2.sh` |
| **High-Concurrency Agents (`seqs=16`)** | **16 concurrent slots + fast C4 throughput** | 342 / 389 | **504 / 850** | 843,419 (`3.22x`) | `MODEL_DIR=~/models/Qwen4-35B-A3B-W8Dense P2P=1 KV=fp8 UTIL=0.97 ./launch/launch_tp2_dflash2.sh` |
| **Peak Uncached Speed (BF16 KV)** | **1–4 stream raw uncached coding throughput** | **379 / 429** | 456 / **875** | 520,516 (`1.99x`) | `MODEL_DIR=~/models/Qwen4-35B-A3B-W8Dense P2P=1 ./launch/launch_tp2_dflash2.sh` |
| **Zero-Patch Stock / No NVLink** | **Stock vLLM image only or 2x 3090 without bridge** | 187 / 192 | 499 / 572 | 386,103 (`1.47x`) | `P2P=1 ./launch/launch_tp2.sh` *(omit `P2P=1` if no NVLink)* |

---

## Why W8A16-Dense + FP8 KV Wins in Real Agent Workloads

Single-request uncached benchmarks can mislead on prefix-cached agent harnesses: shrinking the KV pool causes prefix-cache evictions, forcing expensive prefill re-computation.

| Configuration | KV Pool (`@ 262K`) | Prefix Cache Hit Rate | Real Multi-Agent Batch Time | Outcome |
|---|---:|---:|---:|---|
| `W8-Dense` + BF16 KV (`KV=auto`) | 520,516 (`1.99x`) | Low (evictions) | 369–417 s | Fastest uncached (`429`), slowest under cached batch load |
| Stock `W4A16` DFlash2 + FP8 KV | 735,957 (`2.81x`) | ~55% | 220–242 s | Previous live baseline |
| **`W8-Dense` + FP8 KV (`seqs=16`)** | **843,419 (`3.22x`)** | **~85%** | **95–101 s (`2.3x` faster)** | Deployed live after Dec 13 tuning |
| **`W8-Dense` + FP8 KV (`util=0.97, seqs=8`)** | **910,176 (`3.47x`)** | Even higher headroom | Candidate (`:8018`) | **`+66,757` KV tokens** via `-0.50 GiB/GPU` CUDA graphs |

---

## Quick Start

### 1. Download base weights & build W8A16-Dense (~70s on CPU, ~9.5 GB extra disk)

[`quant/quantize_dense_w8a16.py`](quant/quantize_dense_w8a16.py) quantizes only the 251 dense linear layers (`lm_head`, `linear_attn.{in_proj_qkv,in_proj_z,out_proj}`, `self_attn.{q,k,v,o}_proj`, `mlp.shared_expert.{gate,up,down}_proj`) to W8A16 Marlin (`g=128`), and hard-links the 27 untouched MoE expert + FP8 PLE shards so they take zero extra disk.

```bash
hf download Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE --local-dir ~/models/Qwen4-35B-A3B-W4A16-FP8PLE

docker run --rm --user $(id -u):$(id -g) -v "$HOME/models":/models -v "$PWD":/work \
  --entrypoint python3 vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 \
  /work/quant/quantize_dense_w8a16.py \
  --src /models/Qwen4-35B-A3B-W4A16-FP8PLE \
  --out /models/Qwen4-35B-A3B-W8Dense \
  --mode dense-w8a16
```

### 2. Launch the recommended server

```bash
MODEL_DIR="$HOME/models/Qwen4-35B-A3B-W8Dense" \
  P2P=1 KV=fp8 UTIL=0.97 MAX_SEQS=8 \
  ./launch/launch_tp2_dflash2.sh

docker logs -f qwen4-w4a16   # ready at "OpenAI server is ready to accept requests" (~3.5 min)
```

- First launch auto-downloads [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (~0.75 GB) and applies [`patches/qwen4_dflash2_taps.diff`](patches/qwen4_dflash2_taps.diff) cleanly (`--fuzz=0`, verified sha256) into bind-mounted files without altering the Docker image.
- Thinking is enabled by default (`reasoning_effort: high`); pass `"reasoning_effort": "none"` per request to skip reasoning.
- Stop and remove anytime with `./launch/stop.sh`.

---

## Launcher Environment Variables

| Env Var | Default | What It Does |
|---|---|---|
| `MODEL_DIR` | `~/models/Qwen4-35B-A3B-W4A16-FP8PLE` | Checkpoint directory (point to `~/models/Qwen4-35B-A3B-W8Dense` for W8-Dense) |
| `KV` | `auto` | `auto` = BF16 KV cache; `fp8` = `--kv-cache-dtype fp8` (`+ --block-size 2304` on DFlash2) |
| `UTIL` | `0.94` | `--gpu-memory-utilization` (`0.97` recommended for FP8 KV profiles) |
| `MAX_SEQS` | unset (vLLM default) | Sets `--max-num-seqs` (`8` frees `0.50 GiB/GPU` of CUDA graphs -> `910K` KV) |
| `P2P` | `0` | `1` = NCCL over NVLink (`NCCL_P2P_LEVEL=NVL`) + vLLM custom all-reduce |
| `MARLIN_ATOMIC` | `0` | `1` = `VLLM_MARLIN_USE_ATOMIC_ADD=1` (`launch_tp2_dflash2.sh`; helps **BF16 KV** C4 only — avoid with `KV=fp8`) |
| `K` / `MAX_BATCHED` | `7` / `4096` | DFlash2 draft tokens per step / `--max-num-batched-tokens` |
| `MTP` | `1` | Native MTP draft tokens (`0|1|3`, `launch_tp2.sh` only) |
| `GPUS` / `PORT` / `NAME` / `MAXLEN` | `0,1` / `8017` / `qwen4-w4a16` / `262144` | GPU device IDs, host port, container name, max context |

---

## Dec 13–14 Tuning Sweeps (GPU 2+3, 240 W, Vision ON)

### 2026-12-14 Config C Follow-Up (`W8A16-Dense + FP8 KV`)

Full data: [`results/tuning_2026_12_14/RESULTS.md`](results/tuning_2026_12_14/RESULTS.md)

| Run | KV Tokens (`@262K`) | Prose C1 (AL) | Code C1 (AL) | Greedy Prose / Code | Prose / Code C4 | TTFT 9K | Outcome |
|---|---:|---:|---:|---:|---:|---:|---|
| `03b_kvfp8` (`util=0.94, seqs=16`) | 843,419 (`3.22x`) | 200.7 (2.32) | 343.5 (3.99) | 200.3 / 348.9 | 379.6 / 615.2 | 1.00–1.01s | Baseline |
| `c1_marlin_atomic` (`ATOMIC_ADD=1`) | 843,419 (`3.22x`) | 189.8 (2.31) | 307.2 (3.98) | 184.4 / 321.5 | 347.2 / 280.9 | 0.98–0.99s | **Dropped** (hurt FP8-KV C4) |
| `c2_util0.97` (`util=0.97, seqs=16`) | 843,419 (`3.22x`) | 193.0 (2.25) | 341.6 (4.02) | **223.4 / 389.0** | 504.3 / **850.1** | 0.98–1.00s | **Win** (C4 jump, 16 slots) |
| **`c3_maxseqs8` (`util=0.97, seqs=8`)** | **910,176 (`3.47x`)** | 184.5 (2.18) | **353.8 (4.14)** | 207.6 / 369.0 | **504.6** / 795.7 | 0.98–0.99s | **Winner** (`+67K` KV, vision/tool/chat PASS) |
| `c4_hc_vis_w8a16` (`+HC+visual` W8) | 928,087 (`3.54x`) | 128.7 (2.31) | 219.6 (3.96) | 130.5 / 242.7 | 386.6 / 705.2 | 1.01–1.02s | **Rejected** (`-35%` C1; HC needs BF16 skinny GEMM) |

- **2026-12-13 11-Run Ablation & Logprob Parity:** See [`results/tuning_2026_12_13/RESULTS.md`](results/tuning_2026_12_13/RESULTS.md) (`W8-Dense` keeps **96.50% overall / 99.48% code top-1 agreement** vs stock FP8-KV, and **chat / vision / tool-calling pass**).
- **Pre–Dec 13 Tiers, Needle Tests & Base Rebuild Guide:** Archived in [`archive/DETAILS.md`](archive/DETAILS.md).

---

## Requirements & Clean Repo Layout

- **Hardware:** 2x 24 GB NVIDIA GPUs (`sm_86`, RTX 3090 + NVLink bridge recommended), ~46 GB NVMe (`+ 0.75 GB` DFlash2, `+ 9.5 GB` W8-Dense via hardlinks), tested on 31 GB host RAM (`--engram-config.disk_offload true`).
- **Software:** Docker + NVIDIA Container Toolkit + host `patch` CLI, pinned `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`.

```
assets/
  benchmark_comparison.png        3-panel throughput / KV / batch comparison chart
  generate_chart.py               Reproducible matplotlib chart script
launch/
  launch_tp2_dflash2.sh           Main launcher (DFlash2, KV=auto|fp8, UTIL, MAX_SEQS, MARLIN_ATOMIC)
  launch_tp2.sh                   Zero-patch stock launcher (MTP=0|1|3, No-NVLink fallback)
  stop.sh                         Stop & remove the running container
patches/
  qwen4_dflash2_taps.diff         Aux hidden-state taps, "dflash" whitelist, ParallelLMHead quant_config
  apply_dflash2_patch.sh          Applies & sha256-verifies patch from pinned vLLM image
quant/
  quantize_dense_w8a16.py         Convert stock checkpoint -> W8A16-Dense (~70s, hardlinks MoE shards)
  quantize_w4a16.py               Rebuild stock W4A16-FP8PLE checkpoint from BF16 + FP8-PLE sources
bench/
  bench_3090.py                   240 W speed suite (C1/C4 prose & code, greedy, TTFT, AL via /metrics)
  bench_qwen4.py                  Chat / vision / tool-call / PPL quality gate
  compare_logprobs.py             Per-token top-1 & logprob parity checker
  texts.py                        Shared benchmark prompts
results/
  tuning_2026_12_14/              RESULTS.md + raw JSONs for Config C boost sweep (910K KV win)
  tuning_2026_12_13/              RESULTS.md + raw JSONs for 11-run W8A16-Dense discovery sweep
archive/                          Legacy scripts (ab_spec, needle, nll_ref), pre-Dec 13 JSONs, DETAILS.md
```

---

## License & Credits

- **License:** Scripts are MIT ([`LICENSE`](LICENSE)). `patches/qwen4_dflash2_taps.diff` modifies two vLLM source files and is offered under Apache-2.0 (no vLLM source files are redistributed). Weights derive from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0); `RadixArk/Qwen4-35B-A3B-Dflash2` is downloaded directly from Hugging Face.
- **Credits:** Qwen team ([Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)), [vLLM](https://github.com/vllm-project/vllm), Thien Tran ([vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B), [PR #71737](https://github.com/vllm-project/vllm/pull/71737)), [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), DFlash ([paper](https://arxiv.org/abs/2602.06036), [DFlash 2](https://inco.ai/blog/dflash2/)), [SGLang #55182](https://github.com/sgl-project/sglang/pull/55182), [compressed-tensors](https://github.com/vllm-project/compressed-tensors), [Marlin](https://github.com/IST-DASLab/marlin), and [NVIDIA NCCL](https://github.com/NVIDIA/nccl).

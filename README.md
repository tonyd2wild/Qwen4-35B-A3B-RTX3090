# Qwen4-35B-A3B on 2x RTX 3090 (vLLM, W4A16 Experts + FP8 N-gram Table)

Run [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (vision + text, Apache-2.0) across two 24 GB RTX 3090s (`TP=2`, NVLink, **240 W** power limit) up to **429 tok/s greedy code (379 tok/s sampled)** and **875 tok/s 4-stream code** with [Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE).

- **2026-12-13 update (new Tier 6):** Quantizing the target's 251 dense linear layers (`lm_head`, Gated DeltaNet `linear_attn`, sparse `self_attn`, and `shared_expert`) to **W8A16 Marlin (`g=128`)** with **`KV=auto` (BF16 KV)** pushes 240 W decode from `338 → 429 tok/s` greedy code (`+26.8%`), `742 → 875 tok/s` 4-stream code (`+17.9%`), and `520,516` BF16 KV tokens (`96.5%` overall / `99.5%` code top-1 agreement vs live FP8-KV stock) — or **`843,419` KV tokens (`3.22x @ 262K`)** with `KV=fp8`.

Unofficial community recipe, not affiliated with Qwen / Alibaba, vLLM, or RadixArk. Deep historical writeups live in [docs/DETAILS.md](docs/DETAILS.md), and raw numbers for the latest sweep live in [results/tuning_2026_12_13/RESULTS.md](results/tuning_2026_12_13/RESULTS.md).

---

## Pick a Tier

All tiers use the same vLLM image (`vllm/vllm-openai@sha256:63a160da...`), served model name (`qwen4-35b-a3b-w4a16`), and API port (`:8017`).

| # | Tier | Best For | 1u Prose / Code (Sampled) | 1u Greedy Code | 4u Prose / Code (Total) | KV Pool / Max Context | Launch Command |
|---|---|---|---:|---:|---:|---:|---|
| 1 | **Default (`MTP=1`, BF16 KV)** | Mixed chat, tool calling, no patch needed | 163.8 / 187.1 | 191.7 | 499 / 572 | 386,103 / 262,144 | `P2P=1 ./launch/launch_tp2.sh` |
| 2 | **DFlash2 (BF16 KV)** | Coding agents (stock checkpoint) | 152.2 / 329.4 | 333.4 | 418 / 855 | 343,826 / 262,144 | `P2P=1 ./launch/launch_tp2_dflash2.sh` |
| 3 | **Long Context (`MTP=1` + FP8 KV)** | Heavy concurrent chat / long docs | 151.1 / 170.5 | — | 473 / 539 | 684,195 / 491,520 | `P2P=1 KV=fp8 MAXLEN=491520 ./launch/launch_tp2.sh` |
| 4 | **DFlash2 + FP8 KV (`262K`, tuned)** | High concurrency + coding agents | 185.6 / 329.1 | 338.4 | 467 / 742 | 735,957 / 262,144 | `P2P=1 KV=fp8 ./launch/launch_tp2_dflash2.sh` |
| 5 | **No NVLink Bridge (`MTP=1`)** | 2x 3090 without an NVLink bridge | 151.1 (mixed) | — | 112.6 / stream | 386,103 / 262,144 | `./launch/launch_tp2.sh` |
| **6a** | **Fast: DFlash2 + W8A16 Dense (`KV=auto`)** | **Fastest coding & C4 throughput @ 240 W** | **199.1 / 378.9** | **429.2** | **478 / 877**\* | **520,516** / 262,144 | `MODEL_DIR=~/models/Qwen4-35B-A3B-W8Dense P2P=1 ./launch/launch_tp2_dflash2.sh` |
| **6b** | **Max KV: DFlash2 + W8A16 Dense (`KV=fp8`)** | **Max KV pool (`3.22x @ 262K`) + W8 dense** | **200.7 / 343.5** | **348.9** | 380 / 615 | **843,419** / 262,144+ | `MODEL_DIR=~/models/Qwen4-35B-A3B-W8Dense P2P=1 KV=fp8 ./launch/launch_tp2_dflash2.sh` |

\* `478.2 / 876.7` tok/s 4-stream aggregate (`222.7` greedy prose C1) measured with `MARLIN_ATOMIC=1` (`VLLM_MARLIN_USE_ATOMIC_ADD=1`); without it, `03b_target_dense_w8a16` measured `456.4 / 875.0` tok/s C4 (`199.1 / 378.9` sampled C1, `429.2` greedy code C1). Tiers 1–3 were measured on [`bench/ab_spec.py`](bench/ab_spec.py) before the 2026-12-05 custom all-reduce + 4096 batch budget update; Tier 4 (`00_baseline`) and Tier 6a/6b were measured at **240 W** with [`bench/bench_3090.py`](bench/bench_3090.py).

### Which Tier Should I Run?

- **Fastest overall code & agent speed (`520K` BF16 KV, ~2x 262K slots):** **Tier 6a** (`W8A16 dense` + `DFlash2` + `KV=auto`).
- **Need >700K KV tokens for many long parallel sessions:** **Tier 4** (if C4 speed matters most, `736K` KV) or **Tier 6b** (for max `843K` KV / `3.22x @ 262K`).
- **Zero checkpoint conversion, stock image only (no patch):** **Tier 1** (`MTP=1`, fastest on pure prose with zero patch) or **Tier 3** (`MTP=1 + FP8 KV`).
- **No NVLink bridge:** **Tier 5** (omit `P2P=1`).

---

## Quick Start

### 1. Stock W4A16 (`MTP=1` or `DFlash2`)

```bash
hf download Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE --local-dir ~/models/Qwen4-35B-A3B-W4A16-FP8PLE

# Option A: Tier 1 (stock image, MTP=1, ~3 min startup)
P2P=1 ./launch/launch_tp2.sh

# Option B: Tier 2 / Tier 4 (DFlash2 drafter; auto-downloads drafter + applies patches/qwen4_dflash2_taps.diff)
P2P=1 ./launch/launch_tp2_dflash2.sh            # BF16 KV (faster)
P2P=1 KV=fp8 ./launch/launch_tp2_dflash2.sh     # FP8 KV (736K KV pool)

docker logs -f qwen4-w4a16   # ready at "OpenAI server is ready to accept requests"
```

### 2. Optional Tier 6: Fast W8A16-Dense Build (~70s on CPU, ~9.5 GB Extra Disk)

Quantizes the 251 dense linear projections (`lm_head`, `linear_attn.{in_proj_qkv,in_proj_z,out_proj}`, `self_attn.{q,k,v,o}_proj`, `mlp.shared_expert.{gate,up,down}_proj`) to W8A16 Marlin (`group_size=128`), and hard-links the 27 untouched expert + FP8 PLE shards so they take **zero extra disk**:

```bash
docker run --rm --user $(id -u):$(id -g) -v "$HOME/models":/models -v "$PWD":/work \
  --entrypoint python3 vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 \
  /work/quant/quantize_dense_w8a16.py \
  --src /models/Qwen4-35B-A3B-W4A16-FP8PLE \
  --out /models/Qwen4-35B-A3B-W8Dense \
  --mode dense-w8a16

# Serve Tier 6a (BF16 KV, fastest) or add KV=fp8 for Tier 6b (843K KV) or MARLIN_ATOMIC=1 for higher C4
MODEL_DIR="$HOME/models/Qwen4-35B-A3B-W8Dense" P2P=1 ./launch/launch_tp2_dflash2.sh
```

> **Note:** Thinking is enabled by default (`reasoning_effort: high`). Pass `"reasoning_effort": "none"` for direct non-thinking output. Stop and remove the server anytime with `./launch/stop.sh`.

---

## Launcher Environment Variables

| Env Var | Default | What It Does |
|---|---|---|
| `P2P` | `0` | `1` = NCCL over NVLink (`NCCL_P2P_LEVEL=NVL`) + vLLM custom all-reduce on DFlash2 |
| `KV` | `auto` | `auto` = BF16 KV cache; `fp8` = `--kv-cache-dtype fp8` (+ `--block-size 2304` for DFlash2) |
| `MARLIN_ATOMIC` | `0` | `1` = sets `VLLM_MARLIN_USE_ATOMIC_ADD=1` (`launch_tp2_dflash2.sh`, lifts C4 throughput) |
| `MTP` | `1` | Draft tokens for native MTP head (`0|1|3`, `launch_tp2.sh` only) |
| `K` | `7` | DFlash2 draft tokens per step (`launch_tp2_dflash2.sh`) |
| `MAX_BATCHED` | `4096` | `--max-num-batched-tokens` (`launch_tp2_dflash2.sh`) |
| `UTIL` / `MAXLEN` | `0.94` / `262144` | `--gpu-memory-utilization` / `--max-model-len` |
| `GPUS` / `PORT` / `NAME` | `0,1` / `8017` / `qwen4-w4a16` | Target GPUs, host port, Docker container name |
| `MODEL_DIR` | `~/models/Qwen4-35B-A3B-W4A16-FP8PLE` | Model checkpoint path |

---

## 2026-12-13 Tuning Sweep (GPU 2+3, 240 W)

We tested 11 configurations systematically on GPU 2+3 (`:8018`, NV4 bridge, `240 W` cap) against the live config (`00_baseline`):

| Run | KV Tokens | Prose C1 | Code C1 | Greedy Code C1 | Prose / Code C4 | Notes |
|---|---:|---:|---:|---:|---:|---|
| `00_baseline` (live config, `KV=fp8`) | 735,957 | 185.6 (`al=2.39`) | 329.1 (`al=4.28`) | 338.4 | 466.8 / 742.1 | Live `:8017` reference |
| `01a_kv_auto` (`KV=auto`, BF16 KV) | 454,508 | 185.2 (`al=2.29`) | 332.6 (`al=4.18`) | 348.1 | 439.7 / 826.3 | Unlocks fused QSA prepare on `sm_86` |
| `01b_ple_warm` (`KV=auto` + PLE page-cache warm) | 454,508 | 189.9 (`al=2.33`) | 341.9 (`al=4.23`) | 370.1 | 419.5 / 733.9 | TTFT `9K`: `0.91s` |
| `01c_draft_tp1` (`DRAFT_TP=1`) | 454,508 | 196.6 | 320.8 | 225.8 | 323.1 / 466.2 | Regressed heavily; keep `TP=2` drafter |
| `02a_dflash_w4a16` (W4A16 `g=32` drafter) | 471,482 | 136.1 | 231.3 | 274.4 | 372.0 / 639.9 | Lower AL (`3.87`) & slower `M=8` Marlin |
| `02b_dflash_w8a16` (W8A16 `g=128` drafter) | 466,767 | 179.5 | 326.1 | 344.8 | 425.7 / 801.8 | Close, still slightly behind BF16 drafter |
| `03a_target_lmhead_w8a16` (`lm_head` W8A16) | 472,424 | 184.9 | 337.0 | 392.6 | **485.0** / 758.3 | Needs `ParallelLMHead(..., quant_config=...)` |
| **`03b_target_dense_w8a16`** (`251` dense layers W8) | **520,516** | 199.1 (`al=2.24`) | **378.9** (`al=4.28`) | **429.2** | 456.4 / 875.0 | **Best balance: speed + quality + 520K KV** |
| `04_marlin_atomic` (`03b` + `MARLIN_ATOMIC=1`) | 520,516 | 194.4 | 358.0 | 367.9 | 478.2 / **876.7** | Fastest C4 & greedy prose (`222.7`) |
| `03b_dense_w8a16_kvfp8` (`03b` + `KV=fp8`) | **843,419** | 200.7 (`al=2.32`) | 343.5 (`al=3.99`) | 348.9 | 379.6 / 615.2 | **Max KV pool (`3.22x @ 262K`)** |
| `03c_target_attn_w4a16` (attention W4 + `lm_head` W8) | 553,519 | **218.0** | 325.3 | 357.8 | 336.0 / 546.6 | Hurts logprobs (`93.0%`) & C4 |

**Quality gate & logprob parity vs live `:8017`** (`bench_qwen4.py --skip-speed`, `compare_logprobs.py` over 885 tokens):
- **`03a_target_lmhead_w8a16`**: chat/image/tool **PASS**, overall top-1 agree **`97.85%`** (`code = 100.0%`, `mean_abs_dlogprob = 0.0685`).
- **`03b_target_dense_w8a16`**: chat/image/tool **PASS**, overall top-1 agree **`96.50%`** (`code = 99.48%`, `mean_abs_dlogprob = 0.0696`).
- **`03c_target_attn_w4a16`**: chat/image/tool pass, but overall top-1 agree drops to `92.99%` (`mean_abs_dlogprob = 0.160`).

Full results and commands: [`results/tuning_2026_12_13/RESULTS.md`](results/tuning_2026_12_13/RESULTS.md).

---

## Requirements

- **2x 24 GB NVIDIA GPUs** (tested on RTX 3090 `sm_86`, NVLink bridge recommended)
- **Docker** with NVIDIA Container Toolkit + `patch` CLI on host
- **Pinned vLLM image:** `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` (vLLM `f247de72b`)
- **Storage:** ~46 GB fast NVMe for stock W4A16-FP8PLE (+ ~0.75 GB for DFlash2, + ~9.5 GB if building W8A16-dense with hardlinks)
- **Host RAM:** Tested on 31 GB host RAM (n-gram table stays on NVMe via `--engram-config.disk_offload true`)

---

## Repo Layout

```
launch/
  launch_tp2.sh                     Tiers 1, 3, 5 (stock image, MTP=0|1|3, KV=auto|fp8, P2P=0|1)
  launch_tp2_dflash2.sh             Tiers 2, 4, 6 (+ DFlash2 drafter, custom AR, MARLIN_ATOMIC=0|1)
  stop.sh                           Stop and remove the server container
patches/
  qwen4_dflash2_taps.diff           Aux hidden-state taps, "dflash" whitelist, ParallelLMHead quant_config (Apache-2.0)
  apply_dflash2_patch.sh            Extracts stock vLLM files, applies diff (--fuzz=0), verifies sha256 -> patches/build/
quant/
  quantize_w4a16.py                 Build Qwen4-35B-A3B-W4A16-FP8PLE from BF16 + FP8-PLE sources
  quantize_dense_w8a16.py           Build Tier 6 W8A16-dense checkpoint (hard-links untouched shards)
  check_expert_layout.py            Verify fused gate/up split against Qwen's FP8 weights
bench/
  bench_3090.py                     2026-12-13 suite (C1/C4 prose & code, greedy, TTFT, AL from /metrics)
  bench_qwen4.py                    Chat/image/tool/PPL quality gate + initial speed bench
  ab_spec.py                        Original prose/code speculative decoding bench
  needle.py, nll_ref.py, compare_logprobs.py, texts.py
docs/
  DETAILS.md                        Full Tier 1–5 writeups, Dec 5 update, needle tests, rebuild guide
results/
  tuning_2026_12_13/                Raw JSONs + RESULTS.md for the Dec 13 W8A16-dense sweep
```

---

## License

- Repo scripts are MIT ([LICENSE](LICENSE)).
- `patches/qwen4_dflash2_taps.diff` modifies two vLLM source files and is offered under Apache-2.0 (matching vLLM). No vLLM source files are redistributed in this repo.
- Model weights derive from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0).
- The DFlash2 drafter is RadixArk's (`RadixArk/Qwen4-35B-A3B-Dflash2`), downloaded directly from Hugging Face (no license listed on card; never redistributed here).

## Credits

- **Qwen team (Alibaba Cloud):** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (whose FP8 n-gram table and reference outputs this builds on).
- **vLLM project** ([vllm-project/vllm](https://github.com/vllm-project/vllm)): `vllm/vllm-openai:qwen4`, Qwen4 implementation, Engram disk offload, and DFlash2 speculator support.
- **Thien Tran:** vLLM Qwen 4 recipe ([recipes.vllm.ai](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B), [PR #71737](https://github.com/vllm-project/vllm/pull/71737)).
- **[RadixArk](https://huggingface.co/RadixArk):** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) block drafter.
- **DFlash** ([paper](https://arxiv.org/abs/2602.06036), [z-lab/dflash](https://github.com/z-lab/dflash)) and **DFlash 2** ([Inco AI blog](https://inco.ai/blog/dflash2/)).
- **SGLang** ([sgl-project/sglang#55182](https://github.com/sgl-project/sglang/pull/55182)): aux hidden-state tap reference & FP8 reference server.
- **compressed-tensors** ([vllm-project/compressed-tensors](https://github.com/vllm-project/compressed-tensors)) and **Marlin** ([IST-DASLab/marlin](https://github.com/IST-DASLab/marlin), [paper](https://arxiv.org/abs/2408.11743)).
- **NVIDIA NCCL** ([NVIDIA/nccl](https://github.com/NVIDIA/nccl)) & **Greg Kamradt** ([gkamradt/needle-in-a-haystack](https://github.com/gkamradt/needle-in-a-haystack)).

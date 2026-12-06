# Qwen4-35B-A3B on 2x RTX 3090 (vLLM, W4A16 experts + FP8 n-gram table)

A day-0 vLLM W4A16 recipe for 2x RTX 3090.

Run [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (image + text, Apache-2.0) on two 24 GB
Ampere cards with vLLM tensor parallel 2, using the checkpoint
[Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE).

This repo has the scripts that built that checkpoint, a launcher for each tier below, a small vLLM patch for the
DFlash2 drafter, and the bench/quality checks with their raw results.

Unofficial community recipe, not affiliated with Qwen / Alibaba, vLLM or RadixArk. Every number below was measured on
our 2x RTX 3090 box (TP2, NVLink bridge between the two cards) unless the row says otherwise. Our own server runs
DFlash2 + FP8 KV at 262,144 context with the [2026-12-05 tuning](#2026-12-05-update-custom-all-reduce-and-a-4096-token-batch-budget) (custom all-reduce, 4096-token batch
budget); the repo's default launcher stays tier 1 (stock, no patch).

## Pick a tier

Same model, same image, same served name and port in every tier. They differ in three switches:
- the draft model: Qwen's built-in MTP head, or RadixArk's DFlash2 drafter;
- the KV cache dtype: BF16 or FP8;
- whether NCCL uses the NVLink bridge.

| # | Tier | Best for | Launch | 1 stream, prose / code (tok/s) | 4 streams, prose / code (total tok/s) | KV pool / max context | Cost |
|---|---|---|---|---|---|---|---|
| 1 | **Default: MTP=1** (stock, no patch) | chat, assistants, tool-calling agents, mixed work | `P2P=1 ./launch/launch_tp2.sh` | 163.8 / 187.1 | 499 / 572 | 386,103 / **262,144** | none, this is the baseline |
| 2 | **DFlash2** (code speed) | coding agents, code generation | `P2P=1 ./launch/launch_tp2_dflash2.sh` | 152.2 / **329.4** | 418 / **855** | 343,826 / **262,144** | prose -5% (1 stream) and -18% (4 streams) in the same-settings A/B; a 2-file vLLM patch + a 0.75 GB drafter |
| 3 | **Long context: MTP=1 + FP8 KV** | long documents, big repos, many long sessions at once | `P2P=1 KV=fp8 MAXLEN=491520 ./launch/launch_tp2.sh` | 151.1 / 170.5 | 473 / 539 | **684,195** / **491,520** | 4-9% slower than tier 1 |
| 4 | **DFlash2 + FP8 KV** | coding agents on long contexts | `P2P=1 KV=fp8 MAXLEN=491520 ./launch/launch_tp2_dflash2.sh` | 150.7 / **322.6** | 398 / **822** | 612,976 / **491,520** | vs tier 2: -1% / -2% at 1 stream, -5% / -4% at 4 streams |
| 5 | **No NVLink bridge** (MTP=1) | two cards without a bridge | `./launch/launch_tp2.sh` | 151.1 (mixed prompts, see note) | 112.6 per stream (mixed prompts; total not measured) | same as tier 1 | -12% single stream and 2x the TTFT on a 9K prompt, vs the same bench with NVLink |

Notes:
- Tiers 1-4 speeds come from one client, [`bench/ab_spec.py`](bench/ab_spec.py).
  - Thinking off, 512 tokens out, stops at EOS.
  - Sampled with Qwen's non-thinking settings (temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5).
  - "Prose" is a GPU-history essay; "code" is an LRU cache class with pytest tests.
- Tiers 2-4 were measured at their launch settings: util 0.94, with a 262,144 (tier 2) or 491,520 (tiers 3-4) max context.
- Tier 1's speeds are from util 0.90 / 131K. At util 0.94 / 262K it got about the same at 4 streams (496 / 569) with a 150K request in flight.
- Tier 5 comes from the older [`bench/bench_qwen4.py`](bench/bench_qwen4.py) run: three mixed prompts, stopping at EOS. Compare it with the tier 5 table below, not with tiers 1-4.
- "Max context" is the `--max-model-len` the launcher serves. Tiers 1-4 each passed a needle test near it (250K for 262,144, 420K for 491,520).
- The KV pool is the total for all requests together, so a pool bigger than the max context also lets several long requests run at once.
- **Tiers 1-4 were measured before the [2026-12-05 update](#2026-12-05-update-custom-all-reduce-and-a-4096-token-batch-budget)**, with `--disable-custom-all-reduce` and vLLM's 2,048-token step cap. With `P2P=1` the DFlash2 launcher (tiers 2 and 4) now runs custom all-reduce and a 4,096-token budget: +11% / +15% total tok/s at 4 streams (prose / code) in a same-box A/B (FP8 KV, 262K), single stream about the same. The MTP launcher (tiers 1, 3, 5) is unchanged until MTP is re-measured.

### Which tier should I run?

- **Coding agents** (code generation, refactors, test writing): **tier 2, DFlash2.** It nearly doubles single-stream code speed: 329 tok/s sampled and 333 greedy, vs 187 / 192 on tier 1. At 4 streams it does 855 vs 572.
- **Coding agents on long contexts** (big repos, long sessions): **tier 4, DFlash2 + FP8 KV.**
  - Compared with tier 2 it costs only 1-2% at 1 stream and 4-5% at 4 streams.
  - In exchange it serves 491,520 tokens of context (a 612,976-token pool).
  - Our box runs DFlash2 + FP8 KV at 262,144 context (a ~736K-token pool with `--max-num-seqs 16`), see the 2026-12-05 update.
- **Chat, assistants, general agents** (prose, tool calls, images): **tier 1.** It is the fastest on prose, needs no patch, and serves 256K.
- **Long documents** (one request over 256K, or several 100K+ requests at once): **tier 3, MTP=1 + FP8 KV.** It has the biggest pool (684,195 tokens), serves 491,520, and is 4-9% slower than tier 1.
- **4 or more users at once:** pick by the workload.
  - Prose-heavy: tier 1 (499 tok/s total at 4 streams vs 418 on DFlash2).
  - Code-heavy: tier 2 (855 vs 572).
  - If the users' contexts are long, the KV pool runs out before compute does; use FP8 KV (tier 3 or 4).
  - More than 4 streams was not measured.
- **No NVLink bridge:** tier 5 (the launcher default `P2P=0`). Keep MTP=1. DFlash2 without a bridge was not measured.
- **Coding and chat on the same two cards:** one server runs one draft model, so pick by the bigger share of traffic.
  - DFlash2 gives up only ~5% on single-stream prose, so a mostly-code mix loses little on its chat.
  - All tiers serve the same model name on the same port, so clients don't change when you switch.

### Context memory: BF16 or FP8 KV, for each draft model

Both draft models run with either KV cache dtype. `KV=fp8` is one env flag on both launchers; leave it out for BF16 (the default).

| Draft model + KV cache | Launch (add `P2P=1` with an NVLink bridge) | KV pool, util 0.90 | KV pool, util 0.94 (launcher default) | Max context (needle check) | 1 stream, prose / code | 4 streams, prose / code |
|---|---|---|---|---|---|---|
| MTP=1 + **BF16** (default) | `./launch/launch_tp2.sh` | 310,583 | 386,103 | 262,144 (250K: 3/3) | 163.8 / 187.1 (util 0.90) | 499 / 572 (util 0.90) |
| MTP=1 + **FP8** | `KV=fp8 MAXLEN=491520 ./launch/launch_tp2.sh` | 501,350 | **684,195** | **491,520** (420K: 3/3) | 151.1 / 170.5 | 473 / 539 |
| DFlash2 + **BF16** | `./launch/launch_tp2_dflash2.sh` | 244,344 | 343,826 | 262,144 (250K: 3/3) | 152.2 / 329.4 | 418 / 855 |
| DFlash2 + **FP8** | `KV=fp8 MAXLEN=491520 ./launch/launch_tp2_dflash2.sh` | not measured | 612,976 | **491,520** (420K: 3/3) | 150.7 / 322.6 | 398 / 822 |

- The util 0.94 rows' speeds were measured at those settings. The MTP=1 + BF16 speeds are from util 0.90 / 131K (see the notes above).
- FP8 KV gives 1.6-1.8x the BF16 pool (1.61x at util 0.90, 1.77-1.78x at util 0.94). It is not 2x because only the attention KV shrinks; the Gated DeltaNet and n-gram state stay the same size.
- With DFlash2, `KV=fp8` also sets `--block-size 2304` and keeps the drafter's own KV in BF16 (see [tier 4](#tier-4-dflash2--fp8-kv)).
- The FP8 pools hold more than 491,520 tokens, but a longer `--max-model-len` was not tried. A `--max-model-len` bigger than the pool won't start: vLLM checks that one full-length request fits.
- Pools and their log lines: [`results/kv_pools.md`](results/kv_pools.md).

## 2026-12-05 update: custom all-reduce and a 4096-token batch budget

Two flag changes in the DFlash2 launcher. No new code, same image (`sha256:63a160da...`). Both are on by default with `P2P=1`:

1. **Custom all-reduce on.** The launchers used to pass `--disable-custom-all-reduce`, so the tensor-parallel all-reduce
   went through NCCL only. On this image vLLM's own custom all-reduce runs on the 3090s (sm_86) over the NVLink bridge;
   the server log shows `Using ['CUSTOM', 'PYNCCL'] all-reduce backends (in dispatch order) for group 'tp:0'`.
   - `launch_tp2_dflash2.sh` now leaves it on with `P2P=1` (`DISABLE_CAR=1` turns it off) and always off with `P2P=0`.
   - `launch_tp2.sh` (the MTP tiers) keeps it off by default until MTP is re-measured. To try it: `P2P=1 DISABLE_CAR=0`.
2. **`--max-num-batched-tokens 4096`** (`MAX_BATCHED`). With speculative decoding on and no value set, vLLM caps a
   scheduler step at 2,048 tokens and logs a performance warning.

**Same-box A/B**, one change at a time, on our second pair of 3090s (GPU 2+3). Everything else fixed: DFlash2 k=7,
FP8 KV, 262,144 context, util 0.94, `--max-num-seqs 16`, NVLink P2P, 240 W per card, the same client as the tier
tables (`bench/ab_spec.py`, 512 tokens out).

| GPU 2+3 | Before: NCCL only, 2,048 | + custom all-reduce | **+ 4,096 budget (new default)** | Change |
|---|---|---|---|---|
| 4 streams, prose, total tok/s | 396.1 | 426.2 | **438.3** | **+11%** |
| 4 streams, code, total tok/s | 811.5 | 876.8 | **935.9** | **+15%** |
| TTFT, 2.3K / 9.1K-token prompt | 0.28 / 1.02 s | 0.28 / 1.02 s | **0.26 / 0.96 s** | -5% / -6% |
| 1 stream, prose, sampled / greedy | 159.0 / 160.3 | 164.1 / 171.8 | 161.1 / 168.2 | within run spread |
| 1 stream, code, sampled / greedy | 339.2 / 344.0 | 322.4 / 382.8 | 346.0 / 381.3 | within run spread |
| Acceptance length, prose / code | 2.11 / 4.53 | 2.12 / 4.13 | 2.11 / 4.51 | same |

- Single-stream runs spread widely (code, sampled: 317-353 tok/s before, 328-370 after), so read single stream as about
  the same. The 4-stream totals and the 9.1K-prompt TTFT are the gains.
- Raw: [`ab_..._ncclonly_batch2048_gpu23.json`](results/ab_dflash2_k7_fp8kv_util094_262k_ncclonly_batch2048_gpu23.json),
  [`ab_..._customar_batch2048_gpu23.json`](results/ab_dflash2_k7_fp8kv_util094_262k_customar_batch2048_gpu23.json),
  [`ab_..._customar_batch4096_gpu23.json`](results/ab_dflash2_k7_fp8kv_util094_262k_customar_batch4096_gpu23.json).

**Both pairs with the new defaults** (`P2P=1 KV=fp8 ./launch/launch_tp2_dflash2.sh --max-num-seqs 16`; GPU 0+1 is our live server):

| DFlash2 k=7, FP8 KV, 262K, tuned | GPU 0+1 (live) | GPU 2+3 |
|---|---|---|
| 1 stream, prose, sampled / greedy | 166.3 / 174.3 | 161.1 / 168.2 |
| 1 stream, code, sampled / greedy | 349.1 / **374.8** (best run 402.0) | 346.0 / **381.3** |
| 4 streams, prose / code, total | 409.9 / 795.5 | 438.3 / **935.9** |
| TTFT 2.3K / 9.1K-token prompt | 0.27 / 0.94 s | 0.26 / 0.96 s |
| KV pool | 739,213 (2.82x a 262K request) | 735,957 (2.81x) |
| NLL vs the 0.9852 reference / top-1 agreement / mean abs log-prob diff | 0.9807 / 96.8% / 0.067 | 0.9823 / 96.5% / 0.074 |

- `--max-num-seqs 16` is what our servers run. The launcher leaves vLLM's default, and the value changes the KV pool,
  so pass it to reproduce these numbers.
- The two pairs have different bridges (`nvidia-smi topo -m`: NV3 between GPU 0 and 1, NV4 between GPU 2 and 3). We have
  not isolated why GPU 2+3 is faster at 4 streams. GPU 0+1 has no saved before-run, so its gain is not in the A/B above.
- Quality: the NLL stays in the earlier band (0.9745-0.9851, see tier 2). The per-token differences are a little larger
  than before (mean abs log-prob diff 0.067-0.074 vs 0.062-0.065).
- As with tiers 2 and 4, these runs used our server's own launch of the same image, patched files and flags; the repo
  launcher's `DRY_RUN=1` output was checked against the live server's flags, but it was not booted from this repo.
- Raw: [`ab_..._customar_batch4096_gpu01.json`](results/ab_dflash2_k7_fp8kv_util094_262k_customar_batch4096_gpu01.json),
  [`nll_..._gpu01.json`](results/nll_dflash2_k7_fp8kv_util094_262k_customar_batch4096_gpu01.json),
  [`nll_..._gpu23.json`](results/nll_dflash2_k7_fp8kv_util094_262k_customar_batch4096_gpu23.json); KV pool log lines in
  [`results/kv_pools.md`](results/kv_pools.md).

**Other options we measured** on GPU 2+3, each against the new defaults (custom all-reduce, 4,096):

| Change | 1 stream prose, sampled / greedy | 1 stream code, sampled / greedy | 4 streams prose / code | TTFT 2.3K / 9.1K | Take |
|---|---|---|---|---|---|
| none (new defaults) | 161.1 / 168.2 | 346.0 / 381.3 | 438.3 / 935.9 | 0.26 / 0.96 s | |
| `K=5` | **171.9 / 181.3** | 299.1 / 325.3 | **463.1** / 799.5 | 0.27 / 0.95 s | prose-only servers: prose up, code 14-15% slower. Quality not checked |
| `MAX_BATCHED=8192` | 166.2 / 168.9 | 373.0 / 351.0 | 403.4 / 890.2 | **0.25 / 0.87 s** | faster long prompts, lower 4-stream totals |
| 280 W per card (our box: 240 W) | 168.0 / 178.6 | **399.2** / 381.1 | 408.4 / 923.9 | **0.21 / 0.86 s** | faster TTFT and single-stream code, not 4 streams. Check PSU headroom first |

- `torch.compile` mode 3 (with custom all-reduce, 2,048 budget) was slower at 4 streams (code 770.7 vs 876.8).
- At 280 W the two cards ran mostly at 1,875-1,920 MHz under load (`results/dmon_gpu23_280w.txt`). Four cards at 280 W
  is 1,120 W for the GPUs alone. Our box stays at 240 W.
- Raw: [`ab_dflash2_k5_..._gpu23.json`](results/ab_dflash2_k5_fp8kv_util094_262k_customar_batch4096_gpu23.json),
  [`ab_..._batch8192_gpu23.json`](results/ab_dflash2_k7_fp8kv_util094_262k_customar_batch8192_gpu23.json),
  [`ab_..._280w_gpu23.json`](results/ab_dflash2_k7_fp8kv_util094_262k_customar_batch4096_280w_gpu23.json),
  [`ab_..._compile3_gpu23.json`](results/ab_dflash2_k7_fp8kv_util094_262k_customar_compile3_gpu23.json).

## Quick start

```bash
hf download Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE --local-dir ~/models/Qwen4-35B-A3B-W4A16-FP8PLE
P2P=1 ./launch/launch_tp2.sh      # tier 1: :8017, 256K context, vision on, MTP=1. Drop P2P=1 without an NVLink bridge
docker logs -f qwen4-w4a16        # ready at "OpenAI server is ready to accept requests" (~3 min)
python3 bench/bench_qwen4.py http://127.0.0.1:8017/v1 qwen4-35b-a3b-w4a16 results.json
```

Switch tiers by stopping the server (`./launch/stop.sh`) and starting another launcher. Every launcher refuses to
start on a busy GPU unless `FORCE=1`.

| Env var | Default | What it does |
|---|---|---|
| `P2P` | `0` | `1` = NCCL over the NVLink bridge (`NCCL_P2P_LEVEL=NVL`); `0` = NCCL P2P off |
| `KV` | `auto` | `auto` = BF16 KV cache; `fp8` = `--kv-cache-dtype fp8` |
| `MTP` | `1` | draft tokens for the built-in MTP head; `0` = off (`launch_tp2.sh` only) |
| `UTIL` / `MAXLEN` | `0.94` / `262144` | `--gpu-memory-utilization` / `--max-model-len` |
| `GPUS` / `PORT` / `NAME` | `0,1` / `8017` / `qwen4-w4a16` | which cards, host port, container name |
| `MODEL_DIR` | `~/models/Qwen4-35B-A3B-W4A16-FP8PLE` | checkpoint path |
| `RESTART` / `FORCE` | `no` / unset | docker restart policy / skip the busy-GPU check |

Thinking is on by default (`reasoning_effort: high`). Send `"reasoning_effort": "none"` for direct answers.

## Tier 1: Default (MTP=1, NVLink P2P, BF16 KV, 256K)

`launch/launch_tp2.sh` is a plain `docker run` on the stock image; the flags that matter:

```
--trust-remote-code --tensor-parallel-size 2 --disable-custom-all-reduce
--engram-config.disk_offload true
--max-model-len 262144 --gpu-memory-utilization 0.94
--enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
--speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}'
```

`P2P=1` adds `-e NCCL_P2P_LEVEL=NVL`; without it the launcher sets `NCCL_P2P_DISABLE=1 NCCL_CUMEM_ENABLE=0`.

**Quality gate** (temperature 0, thinking off; `bench/bench_qwen4.py`, `bench/compare_logprobs.py`):

| Check | This build (INT4 experts) | Qwen FP8 reference |
|---|---|---|
| Chat: capital of Australia + 17 x 23 | pass | pass |
| Image: synthetic PNG (red circle, blue square, the number 43) | pass, all three named | pass |
| Tool call: `get_weather` for Tokyo, celsius | pass (correct name + arguments) | pass |
| Mean NLL over 6 fixed texts (prose, code, math, news, JSON, Spanish; 885 tokens) | **0.979** (PPL 2.66) | 0.987 (PPL 2.68) |
| Top-1 next-token agreement with the FP8 reference | 92.7% | n/a |
| Mean absolute log-prob difference per token | 0.139 | n/a |

The reference is [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), served by SGLang on a
separate machine.
- It is itself a quantized build (BF16 does not fit the test hardware). Read it as a sanity bound, not a BF16 baseline.
- Part of the difference is the engine (vLLM vs SGLang).
- The FP8 server agreed with itself exactly (0.0 difference on a repeat run).

Per-text numbers: `results/int4_vs_fp8.json`. The gate passed again with MTP=1 on, with and without P2P, and on the
util 0.94 / 262K server ([`results/gate_mtp1_bf16kv_util094.json`](results/gate_mtp1_bf16kv_util094.json)).
Speculative decoding does not change the output distribution.

**Speed** (`bench/ab_spec.py`, util 0.90, 131K; [`results/ab_mtp1_bf16kv_util090.json`](results/ab_mtp1_bf16kv_util090.json)):

| | Prose | Code |
|---|---|---|
| 1 stream, sampled (3 runs) | 163.8 tok/s (162.4 / 166.5 / 162.4) | 187.1 (185.4 / 184.3 / 191.7) |
| 1 stream, greedy (2 runs) | 167.6 | 191.7 |
| 4 streams, total | 499.0 (126-133 each) | 572.3 (146-151 each) |
| MTP acceptance length (1 + accepted per step) | 1.66 | 1.89 |
| TTFT, 41 / 2.3K / 9.1K-token prompt | 0.036 / 0.28 / 1.12 s | |

**Context (256K).** The default launch serves `--max-model-len 262144` at `--gpu-memory-utilization 0.94` with a
BF16 KV cache: a 386,103-token pool, 1.47x a full 256K request.
- Checks on the default launch, every prompt 3 of 3 planted needles recalled:
  - a 150K-token request while the 1- and 4-stream bench ran (21.4 s);
  - two 180K requests at once with different haystacks (28.0 s and 50.9 s; the scheduler prefills them one after the other);
  - one 250K request (249,755 tokens, 36.1 s).
- No out-of-memory errors or restarts. Peak use was 22,422 of 24,576 MiB per card.
- Raw results: `results/needle*_util094*.json`, `results/gpu_mem_mtp1_util094*.csv`.

**Memory:** 12.0 GiB of weights per GPU. CUDA graphs take 1.7 GiB (2.6 GiB with MTP). The rest of the
util 0.94 budget goes to KV cache and activations. Server start to ready is about 3 minutes: 30 s of weight
load, then compile, warm-up and graph capture.

## Tier 2: DFlash2 (code speed)

[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) is a 5-layer, 0.75 GB
block drafter made for Qwen4-35B-A3B. It reads hidden states from five layers of the target and proposes 7 tokens per
step; the target checks all 8 positions in one forward pass. On code, ~4.5 tokens land per step.

```bash
P2P=1 ./launch/launch_tp2_dflash2.sh       # first run: downloads the drafter, builds the patched files
DRY_RUN=1 ./launch/launch_tp2_dflash2.sh   # print the docker command only
```

The launcher does three things before `docker run`:
1. **Downloads the drafter** with `hf download RadixArk/Qwen4-35B-A3B-Dflash2` into `DRAFT_DIR`
   (default `~/models/Qwen4-35B-A3B-Dflash2`). The drafter is not in this repo, and its card lists no license.
   It is mounted at `/models/qwen4-dflash2` in the container: vLLM picks the DFlash speculator only when the drafter
   path contains "dflash".
2. **Builds the patched files** once, with [`patches/apply_dflash2_patch.sh`](patches/apply_dflash2_patch.sh):
   - copies `models/qwen4_exp/nvidia/model.py` and `model_executor/models/config.py` out of the image;
   - applies [`patches/qwen4_dflash2_taps.diff`](patches/qwen4_dflash2_taps.diff) with `patch --fuzz=0`;
   - checks the sha256 of the stock and patched files against the tested image;
   - byte-compiles the patched files with the image's Python.
   The output goes to `patches/build/` (git-ignored).
3. **Bind-mounts the two patched files read-only** over the stock ones. The image is unchanged, and stopping the
   container leaves nothing behind. It also mounts `~/.cache/qwen4-dflash2` for the JIT/Triton caches, so restarts are faster.

Everything else (model, flags, served name, port) is the same as tier 1, with this speculative config:
`{"method":"dflash","model":"/models/qwen4-dflash2","num_speculative_tokens":7}`. Seven is the default: the drafter's
block size is 8 (1 + 7 drafts), and the drafter's conv kernel positions are taken mod the block size. `K=5` was
speed-tested only (see the [2026-12-05 update](#2026-12-05-update-custom-all-reduce-and-a-4096-token-batch-budget)). Boot takes ~3.5 min.

The launcher pins the image by digest (`vllm/vllm-openai@sha256:63a160da...`, the same image as tier 1) because the
diff is for those exact files. On another image, the apply script stops if the diff does not apply cleanly.

### What the patch does

The `vllm/vllm-openai:qwen4` image already ships DFlash2: the drafter model (`qwen3_dflash2.py`), its speculator
(`spec_decode/dflash2`) and the V2 model runner that tier 1 also uses. Two things on the **target** side blocked Qwen4:

1. **Qwen4's vLLM model had no aux hidden-state taps.** A DFlash/EAGLE3-style drafter is fed hidden states from
   chosen target layers. `Qwen4ExpModel` was not an `EagleModelMixin`, so `set_aux_hidden_state_layers` failed at load,
   and its forward never returned taps. The patch:
   - makes `Qwen4ExpModel` an `EagleModelMixin` and adds `SupportsEagle3` to the text-only wrapper (the vision-language wrapper already has it);
   - captures a tap in the decoder layer's forward and returns `(hidden_states, taps)` when taps are requested.
   - **Where the tap is:** the drafter's `target_layer_ids` are 19/23/27/31/35. vLLM asks for layer id + 1, so the taps
     are at **layers 20/24/28/32/36** (the log line: `Using Eagle3 auxiliary layers from config: (20, 24, 28, 32, 36)`).
   - **Which tensor:** at each of those layers it is `block_input`, the attention input after the hyper-connection mix
     and the per-stream GemmaRMSNorm, from `GatedResidual.mix` / `combine_and_mix`, shape `[tokens, 2048]`, cloned.
     It is the same tensor that SGLang's Qwen 4 support ([PR #55182](https://github.com/sgl-project/sglang/pull/55182))
     captures, in `_prepare_attn_stage` via `attn_boundary.prepare`. We used that PR as the reference for the definition.
     The measured acceptance length on code (4.5) agrees with it.
   - `QWEN4_DFLASH_TAP=streams_mean` (env) switches to the mean of the raw multi-stream state, kept only as an A/B
     fallback. It was not needed.
2. **The Qwen4 config hook only allowed `mtp` / `ngram` / `ngram_gpu`.** Anything else fails with
   `NotImplementedError: Qwen4Exp speculative decoding supports only its native MTP checkpoint...`. The patch adds
   `"dflash"` to that list (one line in `model_executor/models/config.py`).

The drafter loads as-is: its SpecForge weight names map 1:1. It is causal with a 2,048-token sliding window, keeps
its own BF16 draft KV, and shares the target's embeddings and LM head. No kernel port was needed on sm_86: Qwen4's
sparse attention, Gated DeltaNet, n-gram table, FlashAttention and Triton kernels all ran the 8-token verify as shipped.
Changed lines carry a `# [t2w-dflash-taps]` marker.

### Results

The first two columns are a same-settings A/B (util 0.90, 131K). The third is the launcher default (util 0.94, 262K).
Raw: [`results/ab_mtp1_bf16kv_util090.json`](results/ab_mtp1_bf16kv_util090.json),
[`results/ab_dflash2_k7_bf16kv_util090.json`](results/ab_dflash2_k7_bf16kv_util090.json),
[`results/ab_dflash2_k7_bf16kv_util094.json`](results/ab_dflash2_k7_bf16kv_util094.json).

| | MTP=1 (tier 1), util 0.90 | **DFlash2 k=7**, util 0.90 | Change (A/B) | **DFlash2 k=7, util 0.94, 262K (tier 2)** |
|---|---|---|---|---|
| 1 stream, prose, sampled | **163.8** tok/s | 155.9 | -5% | 152.2 |
| 1 stream, code, sampled | 187.1 | **330.2** (342.8 / 325.6 / 322.2) | **+76%** | **329.4** (343.0 / 312.0 / 333.1) |
| 1 stream, prose, greedy | **167.6** | 162.6 | -3% | 168.6 |
| 1 stream, code, greedy | 191.7 | **353.0** | **+84%** | **333.4** |
| 4 streams, prose, total | **499** | 410 | -18% | 418 |
| 4 streams, code, total | 572 | **886** (228-248 each) | **+55%** | **855** (220-240 each) |
| Acceptance length, prose / code (1 + accepted per step) | 1.66 / 1.89 (of 2) | 2.11 / 4.48 (of 8) | | 2.04 / 4.40 (of 8) |
| TTFT 2.3K / 9.1K-token prompt | 0.28 / 1.12 s | 0.29 / 1.12-1.13 s | same | 0.28 / 1.10-1.11 s |
| KV pool | 310,583 | 244,344 | -21% (drafter weights, draft KV, graphs) | 343,826 (1.31x a 262K request) |

**Long context on tier 2** (util 0.94, 262K), 3 of 3 needles each time:
- one 250K request (250,717 tokens) in 34.0 s;
- a 150K request alongside a 4-stream run, in 21.5 s.

Files: `results/needle250k_dflash2_k7_bf16kv_util094.json`, `results/needle150k_dflash2_k7_bf16kv_util094_with_c4.json`.

- **Why code wins and prose loses.** The target always verifies 8 positions per step.
  - On code, half the drafted tokens are accepted (accept rate 0.50, ~4.5 tokens per step), so each step does far more than MTP's ~1.9.
  - On prose only 16% are accepted (~2.1 tokens per step, about what MTP=1 gets), so the bigger verify costs more than it saves, most of all at 4 streams.
  - Our code AL of ~4.5 is in line with the 4.5-4.9 RadixArk reports on HumanEval/MBPP.
- **Quality.** Chat, image and tool-call gate: pass, at util 0.90 and at util 0.94 ([`results/gate_dflash2_k7_bf16kv_util090.json`](results/gate_dflash2_k7_bf16kv_util090.json), [`results/gate_dflash2_k7_bf16kv_util094.json`](results/gate_dflash2_k7_bf16kv_util094.json), [`results/gate_dflash2_k7_bf16kv_util094_restart.json`](results/gate_dflash2_k7_bf16kv_util094_restart.json)).
  - Per-token log-probs on the 6 fixed texts, against a saved MTP=1 reference ([`results/nll_ref_mtp1_bf16kv.json`](results/nll_ref_mtp1_bf16kv.json), mean NLL 0.9852):

    | Server | Mean NLL | Top-1 agreement | Mean abs log-prob diff |
    |---|---|---|---|
    | DFlash2 k=7 | 0.9745 | 97.2% | 0.064 |
    | DFlash2 k=7 + FP8 KV (tier 4) | 0.9783 | 97.3% | 0.064 |
    | MTP=1 + FP8 KV | 0.9804 | 97.1% | 0.065 |
    | MTP=1, a fresh restart of the reference config | 0.9851 | 96.6% | 0.062 |

    A fresh restart of the reference server agrees with the reference no better than the other two do, so these differences are run-to-run noise, not the patch or FP8 KV.
- **Images.** The drafter is text-only. vLLM logs that it gets text-only draft inputs, so image prompts are answered by the target and drafted from text. The image check passed.

### How it was tested

- The util 0.90 A/B came from a test container that applied the same edits at container start, with an anchor-checked
  Python patcher, on the same image, flags and drafter.
- The diff in `patches/` was generated from that patcher's output. Applying it to the stock files gives byte-identical
  files: the sha256 values the apply script checks.
- The util 0.94 numbers (tiers 2 and 4) came from the bind-mount launch that `launch/launch_tp2_dflash2.sh` does:
  - the stock image pinned by digest;
  - the same two patched files, mounted read-only;
  - the same vLLM flags.
- Our own server runs that launch with `--restart unless-stopped` (now FP8 KV at 262K with the 2026-12-05 flags).
- The repo script adds only the drafter download, the patch build and the env knobs; the script itself was not
  booted from this repo.
- Not tested: DFlash2 with thinking on (acceptance may differ), without NVLink, block sizes other than 8, and more
  than 4 streams.

## Tier 3: Long context (MTP=1 + FP8 KV)

```bash
P2P=1 KV=fp8 MAXLEN=491520 ./launch/launch_tp2.sh
```

`KV=fp8` adds `--kv-cache-dtype fp8`. It works on Ampere with no patch: vLLM picks `QWEN4_EXP_QSA_TRITON [kv_cache=fp8]`
for the sparse-attention layers.

| MTP=1, util 0.94 | BF16 KV (tier 1) | **FP8 KV, MAXLEN 491,520 (tier 3)** |
|---|---|---|
| KV pool | 386,103 | **684,195** (1.77x; 1.39x a 491,520 request) |
| Max context served | 262,144 | **491,520** |
| Needle, 3 planted codes | 250K: 3/3 in 36.1 s | **420K (420,297 tokens): 3/3 in 63.2 s** |
| 1 stream, prose / code | 163.8 / 187.1 (util 0.90) | 151.1 / 170.5 |
| 4 streams, prose / code | 499 / 572 (util 0.90) | 473 / 539 |
| Acceptance length, prose / code | 1.66 / 1.89 | 1.69 / 1.88 |
| TTFT 9.1K-token prompt | 1.12 s | 1.17-1.48 s |

- **Speed:** 4-9% below BF16 KV. In the same-settings A/B at util 0.90 it was 149.7 / 172.4 tok/s at 1 stream and 476 / 551 at 4 streams.
  The cost is the FP8 dequant in the Triton attention.
- **Quality:** NLL 0.9804 vs the 0.9852 reference, in the noise band of the tier 2 table ([`results/nll_mtp1_fp8kv_util090.json`](results/nll_mtp1_fp8kv_util090.json)). A 100K needle at util 0.90 also recalled 3 of 3.
- Raw: [`results/ab_mtp1_fp8kv_util094_491k.json`](results/ab_mtp1_fp8kv_util094_491k.json), [`results/needle420k_mtp1_fp8kv_util094.json`](results/needle420k_mtp1_fp8kv_util094.json), [`results/ab_mtp1_fp8kv_util090.json`](results/ab_mtp1_fp8kv_util090.json).
- It is not the default because it is slower and 256K covers most work. Use it when one request needs more than 256K,
  or when several long requests have to share the pool.

## Tier 4: DFlash2 + FP8 KV

```bash
P2P=1 KV=fp8 MAXLEN=491520 ./launch/launch_tp2_dflash2.sh
```

DFlash2's code speed with nearly twice the context of tier 2. With DFlash2,
`KV=fp8` sets three things:
- `--kv-cache-dtype fp8` for the target model;
- `"kv_cache_dtype":"bfloat16"` in the speculative config, so the drafter's own KV stays BF16 (as RadixArk's card
  specifies);
- `--block-size 2304` (see the gotcha below).

| DFlash2 k=7, util 0.94 | BF16 KV, 262K (tier 2) | **FP8 KV, 491,520 (tier 4)** | Change |
|---|---|---|---|
| KV pool | 343,826 | **612,976** (1.78x; 1.25x a 491,520 request) | |
| Max context served | 262,144 | **491,520** | |
| Needle, 3 planted codes | 250K: 3/3 in 34.0 s | **420K (419,111 tokens): 3/3 in 57.5 s** | |
| 1 stream, prose / code, sampled | 152.2 / 329.4 | 150.7 / **322.6** | -1% / -2% |
| 1 stream, prose / code, greedy (2 runs) | 168.6 / 333.4 | 165.8 / **350.4** (312.6 / 388.2) | -2% / +5%, wide spread |
| 4 streams, prose / code | 418 / 855 | 398 / **822** | -5% / -4% |
| Acceptance length, prose / code | 2.04 / 4.40 | 2.10 / 4.48 | same |
| TTFT 2.3K / 9.1K-token prompt | 0.28 / 1.10-1.11 s | 0.36 / 1.04-1.05 s | |

- **Quality:** NLL 0.9783 with 97.3% top-1 agreement against the 0.9852 reference, in the noise band ([`results/nll_dflash2_k7_fp8kv_util094.json`](results/nll_dflash2_k7_fp8kv_util094.json)).
  The chat / image / tool gate passed on the BF16 KV servers above (result files) and passes on our running tier 4 server.
- Raw: [`results/ab_dflash2_k7_fp8kv_util094_491k.json`](results/ab_dflash2_k7_fp8kv_util094_491k.json), [`results/needle420k_dflash2_k7_fp8kv_util094.json`](results/needle420k_dflash2_k7_fp8kv_util094.json).

**Gotcha on sm_86: DFlash2 + FP8 KV needs `--block-size 2304`.** Without it, init fails with
`AssertionError: QSA ring capacity 12 must divide the attention block size 2240`.
- Qwen4's sparse attention (QSA) keeps a ring of `round_up(compress_ratio 4 + k, 4)` slots: 12 for DFlash2's k=7, 8 for MTP's k=1.
- The attention block size must be a multiple of the ring. FP8 halves the KV page, and vLLM's hybrid page alignment then
  picks a 2,240-token block for DFlash2, which 12 does not divide.
- `--block-size 2304` (12 x 192, also a multiple of 64, and at least 2,240) fixes it. vLLM keeps a larger user block size
  and pads the Gated DeltaNet state page to match.
- BF16 KV (1,152-token blocks = 12 x 96) and MTP=1 + FP8 (2,112-token blocks, ring 8) are not affected.
- The launcher adds the flag automatically when `KV=fp8`.

## Tier 5: No NVLink bridge, and the MTP sweep

Without a bridge, run the launcher default (`P2P=0`, which sets `NCCL_P2P_DISABLE=1 NCCL_CUMEM_ENABLE=0`). PCIe-only P2P
was not tested, and `NCCL_P2P_LEVEL=NVL` keeps NCCL off PCIe P2P anyway.

This matrix used the first bench (`bench/bench_qwen4.py --speed-only`) at util 0.90 / 131K, before the prose/code
client existed. Every request started with a random run id; tok/s:

| Config (TP2, 2x RTX 3090) | 1 stream, stop at EOS | 1 stream, 512 fixed | 4 streams, per stream | 4 streams, total, 4 x 512 | TTFT short / 2.3K / 9.1K tokens |
|---|---|---|---|---|---|
| P2P off, MTP off | 113.1 | 113.6 | 84-86 | 330 | 0.04 / 0.59 / 2.33 s |
| **P2P off, MTP=1 (tier 5)** | **151.1** | n/a | **112.6** | n/a | 0.05 / 0.64 / 2.46 s |
| P2P off, MTP=3 | 147.2 | 152.6 | 91-96 | 308 | 0.05 / 0.61 / 2.47 s |
| NVLink P2P, MTP off | 118.6 | 118.3 | 98-99 | 388 | 0.04 / 0.30 / 1.15 s |
| **NVLink P2P, MTP=1 (tier 1)** | **172.5** | **173.8** | **135-141** | **495** | 0.05 / 0.29 / 1.16 s |

- "1 stream, stop at EOS" is 3 prompts (350-1,024 tokens each) one at a time. "512 fixed" forces 512 tokens with `ignore_eos`.
- "NVLink P2P" is `P2P=1` (`NCCL_P2P_LEVEL=NVL`) on a box whose two cards have an NVLink bridge.
- Raw numbers: `results/speed_*.json`.

**What the bridge buys:**
- At MTP=1, P2P lifts single-stream decode by 14% (151.1 to 172.5) and per-stream decode at 4 streams by ~20-25%.
- It halves the TTFT on 2.3K and 9.1K prompts (2.46 to 1.16 s).
- Tensor parallel runs an all-reduce between the two cards in every layer; over NVLink those are cheaper than over PCIe through the host.

**Why MTP=1 and not 3 (Qwen's recipe value) or off:**
- **MTP=1** accepts its one draft 77-89% of the time (acceptance length 1.77-1.89 of 2). That is +34% single stream over MTP off with P2P off, and +45% with P2P.
- **MTP=3** proposes 3 drafts but only ~1.3-1.5 of them land (acceptance length 2.29-2.49 of 4). Drafts 2 and 3 cost
  verify work they rarely pay back: MTP=3 is slower than MTP=1 at 1 stream (147.2 vs 151.1) and at 4 streams (91-96 vs
  112.6 per stream).
- With 4 x 512 fixed tokens, MTP=3 (308 total) is even below MTP off (330).
- Set it with `MTP=0|1|3 ./launch/launch_tp2.sh`. The MTP head is in the checkpoint; no extra download.

## Why the usual INT4 recipe does not fit

Qwen4-35B-A3B has 56.8B stored parameters:

| Part | Params | In this build |
|---|---|---|
| Routed experts (40 layers + MTP layer, 256 experts each) | 33.0B | **INT4** (W4A16, group 32, symmetric) |
| N-gram embedding table (PLE / Engram, layer 1) | 20.5B | **FP8 E4M3**, taken byte-for-byte from [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) |
| Everything else: embeddings, lm_head, Gated DeltaNet + sparse attention + indexer, shared experts, routers, hyper-connections, PLE projections, vision tower, MTP non-expert weights | 3.3B | BF16, unchanged |

The n-gram table is a lookup table (each token reads a few rows), so GPTQ/AWQ-style weight quantization does
not apply to it, and in BF16 it alone is 41 GB. Qwen's own FP8 release already stores it as FP8 (20.5 GB),
so this build reuses those bytes. vLLM keeps it **on NVMe** (`--engram-config.disk_offload true`) and reads
only the rows each step needs, so it costs neither VRAM nor much host RAM.

GPU-resident weights are about 24 GiB in total (12.0 GiB per card on TP2), which leaves room for KV cache.

## Requirements

- 2x NVIDIA GPU with 24 GB (tested: RTX 3090, sm_86, driver 580.178.04 / CUDA 13.0)
- Docker with the NVIDIA runtime
- The day-0 vLLM image `vllm/vllm-openai:qwen4` (tested digest
  `sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`, vLLM commit f247de72).
  Upstream Qwen4 support (vllm-project/vllm#71659) was not merged at the time of writing.
- ~46 GB of local NVMe for the checkpoint (the FP8 table is read from it at runtime; keep it on fast storage)
- Host RAM: the box this was tested on has 31 GB total; no table is held in RAM
- Tiers 2 and 4 also need `patch` on the host and the `hf` CLI (or download the drafter yourself into `DRAFT_DIR`); ~0.75 GB for the drafter

## Rebuild the checkpoint yourself

```bash
# 1. sources: BF16 without the BF16 n-gram table files (00001-00010), and the FP8 table files
hf download Qwen/Qwen4-35B-A3B --local-dir bf16-src \
  --exclude "model-0000[1-9]-of-00033.safetensors" --exclude "model-00010-of-00033.safetensors"
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir fp8-src \
  --include "model-0000[1-9]-of-00033.safetensors" --include "model-0001[01]-of-00033.safetensors" --include "*.json"
# 2. quantize (one GPU, a few minutes; streams one shard at a time)
docker run --rm --gpus '"device=0"' --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/work \
  --entrypoint python3 vllm/vllm-openai:qwen4 /work/quant/quantize_w4a16.py \
  --bf16 /work/bf16-src --fp8 /work/fp8-src --out /work/Qwen4-35B-A3B-W4A16-FP8PLE
# 3. optional: confirm the fused gate/up split against Qwen's FP8 per-expert weights
docker run --rm -v $PWD:/work --entrypoint python3 vllm/vllm-openai:qwen4 \
  /work/quant/check_expert_layout.py /work/bf16-src /work/fp8-src
```

Method: data-free round-to-nearest INT4 with a per-group MSE search over 11 clip ratios (1.0 to 0.75); scales
stored in BF16; compressed-tensors `pack-quantized` layout, one tensor set per expert. No calibration data.
Experts are the only weights changed. Mean relative RMSE of the INT4 experts vs BF16: 0.090 (range 0.088-0.099 over 123 expert tensors; see `quant_log.jsonl` in the checkpoint).

## Reproduce the numbers

```bash
python3 bench/bench_qwen4.py http://127.0.0.1:8017/v1 qwen4-35b-a3b-w4a16 out.json            # gate + first speed bench
python3 bench/ab_spec.py     http://127.0.0.1:8017    qwen4-35b-a3b-w4a16 "label" out.json    # tier tables (prose/code, AL)
python3 bench/needle.py      http://127.0.0.1:8017    qwen4-35b-a3b-w4a16 250000 out.json     # needle recall at a length
python3 bench/nll_ref.py compare http://127.0.0.1:8017/v1 qwen4-35b-a3b-w4a16 results/nll_ref_mtp1_bf16kv.json out.json
```

| Result file | What |
|---|---|
| `ab_mtp1_bf16kv_util090.json`, `ab_dflash2_k7_bf16kv_util090.json`, `ab_mtp1_fp8kv_util090.json` | same-settings A/B at util 0.90 / 131K: MTP=1, DFlash2, MTP=1 + FP8 KV (prose, code, sampled, greedy, 1 and 4 streams, AL, TTFT) |
| `ab_dflash2_k7_bf16kv_util094.json` | tier 2 at its launch settings (util 0.94, 262K) |
| `ab_mtp1_fp8kv_util094_491k.json`, `ab_dflash2_k7_fp8kv_util094_491k.json` | tiers 3 and 4 at their launch settings (util 0.94, 491,520) |
| `ab_mtp1_bf16kv_util094_during_150k.json` | tier 1 at util 0.94 / 262K while a 150K request ran. One prose run (30.3 tok/s) overlapped the 150K prefill |
| `gate_*.json`, `int4_3090_quality*.json`, `int4_thinking_check.json` | chat / image / tool / PPL gate (`gate_dflash2_k7_bf16kv_util094_restart.json` = after a fresh restart of the bind-mount launch) |
| `nll_*.json`, `nll_ref_mtp1_bf16kv.json`, `int4_vs_fp8.json`, `reference_fp8.json`, `fp8_vs_fp8_noise.json` | per-token log-prob comparisons |
| `needle*.json` | long-context recall (3 planted codes per prompt) |
| `gpu_mem_mtp1_util094*.csv`, `gpu_mem_util094_run2_*.csv` | per-card memory (nvidia-smi, 1 s) during the util 0.94 runs. The three `run2` logs overlap in time and cover the DFlash2 BF16, DFlash2 FP8 and MTP=1 FP8 servers; the peak across all of them was 22,622 of 24,576 MiB |
| `speed_*.json` | the P2P x MTP matrix (tier 5) |
| `kv_pools.md` | KV pool per server, with the vLLM log lines |
| `ab_dflash2_*_262k_*_gpu23.json`, `ab_dflash2_*_262k_*_gpu01.json`, `nll_dflash2_*_262k_*.json`, `dmon_gpu23_280w.txt` | the 2026-12-05 update: same-box A/B (NCCL only vs custom all-reduce vs + 4,096 budget), both pairs tuned, K=5, 8,192 budget, 280 W, compile mode 3, and the 280 W clock log |

## Limits

- **Data-free quantization.** No GPTQ/AWQ calibration. Quality checks are in the tier 1 section; a calibrated
  build may do better.
- Only tested with the image above on RTX 3090s. Other GPUs/versions untested.
- vLLM only. Loading this checkpoint with plain transformers was not tested.
- The n-gram table is read from disk every step; on slow storage, prefill and decode will suffer.
- Speed numbers come from a few prompts at a time (thinking off); expect some spread on other workloads, especially with speculative decoding.
- Long context was checked with needle-in-a-haystack recall (3 needles per prompt, up to 420K tokens), not with a full long-context benchmark. A `--max-model-len` above 491,520 was not tried.
- The DFlash2 patch is for one image digest. It is a local patch, not upstream vLLM.

## Repo layout

```
launch/launch_tp2.sh           tiers 1, 3, 5: stock image, MTP head (MTP=0|1|3), KV=auto|fp8, P2P=0|1, DISABLE_CAR (default 1)
launch/launch_tp2_dflash2.sh   tiers 2, 4: + RadixArk DFlash2 drafter (downloaded) + the two patched vLLM files (bind-mounted);
                               custom all-reduce with P2P=1 (DISABLE_CAR=1 = off), MAX_BATCHED=4096, K=7
launch/stop.sh                 stop and remove the container
patches/qwen4_dflash2_taps.diff     unified diff against the image's vLLM files (Apache-2.0, as vLLM)
patches/apply_dflash2_patch.sh      copy the stock files out of the image, apply the diff, check sha256 -> patches/build/
quant/                         checkpoint builder (quantize_w4a16.py) and the gate/up layout check
bench/bench_qwen4.py           quality gate + first speed bench
bench/ab_spec.py               prose/code speed client behind the tier tables (reads AL from /metrics)
bench/needle.py, nll_ref.py, compare_logprobs.py, texts.py   long-context recall, log-prob checks, fixed texts
results/                       raw results for every number in this README
```

## License

- The scripts in this repo are MIT ([LICENSE](LICENSE)).
- `patches/qwen4_dflash2_taps.diff` modifies two vLLM source files. vLLM is Apache-2.0 (Copyright contributors to the vLLM project), and the diff is offered under the same license. No vLLM files are copied into this repo; the apply script takes them from the image you pull.
- The model weights are a derivative of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team (Alibaba Cloud), Apache-2.0; see the Hugging Face model card for the change notice.
- The DFlash2 drafter is RadixArk's. Its card lists no license, so this repo only downloads it from Hugging Face and never redistributes it.

## Credits

Thank you to everyone whose work this builds on:

- **Qwen team (Alibaba Cloud)**: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), the model we quantized, and [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), whose FP8 n-gram table we reuse byte-for-byte and which is our quality reference. Apache-2.0; the checkpoint is a derivative (see [License](#license)).
- **vLLM project** ([vllm-project/vllm](https://github.com/vllm-project/vllm)): the `vllm/vllm-openai:qwen4` image we serve with, its Qwen4 implementation, the Engram disk-offload path, and the DFlash2 drafter and speculator code. Our DFlash2 diff patches two of its files. Apache-2.0.
- **Thien Tran** for the vLLM Qwen 4 recipe ([recipes.vllm.ai](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B), [PR #71737](https://github.com/vllm-project/vllm/pull/71737)), whose MTP speculative config our launchers start from.
- **[RadixArk](https://huggingface.co/RadixArk)** for the DFlash2 drafter [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) used in tiers 2 and 4, and the acceptance lengths we compare against. Its card lists no license, so we download it and never redistribute it.
- **DFlash** by Jian Chen, Yesheng Liang and Zhijian Liu ([paper](https://arxiv.org/abs/2602.06036), [z-lab/dflash](https://github.com/z-lab/dflash)) and **DFlash 2** by Inco AI ([blog](https://inco.ai/blog/dflash2/)): the block-drafting method the drafter is built on.
- **SGLang** ([sgl-project/sglang](https://github.com/sgl-project/sglang)): Qwen 4 day-0 support in [PR #55182](https://github.com/sgl-project/sglang/pull/55182) by Qiaolin Yu and co-authors, our reference for which tensor the DFlash2 taps capture. SGLang also served the FP8 reference in the quality comparison.
- **compressed-tensors** by Red Hat AI and the vLLM project ([vllm-project/compressed-tensors](https://github.com/vllm-project/compressed-tensors)): the checkpoint format. Our quantizer writes its `pack-quantized` layout and checks it against the library's packer.
- **Marlin** by Elias Frantar, Roberto L. Castro, Jiale Chen, Torsten Hoefler and Dan Alistarh ([IST-DASLab/marlin](https://github.com/IST-DASLab/marlin), [paper](https://arxiv.org/abs/2408.11743)): the INT4 kernel design behind vLLM's `MarlinExperts`, which runs our INT4 experts on the 3090s.
- **NVIDIA NCCL** ([NVIDIA/nccl](https://github.com/NVIDIA/nccl)): the tensor-parallel all-reduce between the two cards, over the NVLink bridge with `P2P=1`.
- **Greg Kamradt** for the needle-in-a-haystack test ([gkamradt/needle-in-a-haystack](https://github.com/gkamradt/needle-in-a-haystack)). `bench/needle.py` is our own take on the idea.

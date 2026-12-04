# Qwen4-35B-A3B on 2x RTX 3090 (vLLM, W4A16 experts + FP8 n-gram table)

A day-0 vLLM W4A16 recipe for 2x RTX 3090.

Run [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (image + text, Apache-2.0) on two 24 GB
Ampere cards with vLLM tensor parallel 2, using the checkpoint
[Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE).

This repo has the scripts that built that checkpoint, the launch script, and the bench/quality checks.

## Results (2x RTX 3090, TP2)

**Quality gate** (temperature 0, thinking off; `bench/bench_qwen4.py`, `bench/compare_logprobs.py`):

| Check | This build (INT4 experts) | Qwen FP8 reference |
|---|---|---|
| Chat: capital of Australia + 17 x 23 | pass | pass |
| Image: synthetic PNG (red circle, blue square, the number 43) | pass, all three named | pass |
| Tool call: `get_weather` for Tokyo, celsius | pass (correct name + arguments) | pass |
| Mean NLL over 6 fixed texts (prose, code, math, news, JSON, Spanish; 885 tokens) | **0.979** (PPL 2.66) | 0.987 (PPL 2.68) |
| Top-1 next-token agreement with the FP8 reference | 92.7% | n/a |
| Mean absolute log-prob difference per token | 0.139 | n/a |

The reference is [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) served by SGLang on a
separate machine. It is itself a quantized build (BF16 does not fit the test hardware), so read it as a sanity bound,
not a BF16 baseline; part of the difference is the engine (vLLM vs SGLang). The FP8 server agreed with itself exactly
(0.0 difference on a repeat run). Per-text numbers: `results/int4_vs_fp8.json`.

**Speed** (`bench/bench_qwen4.py --speed-only`; every request starts with a random run id so the prefix cache never
helps; tok/s):

| Config (TP2, 2x RTX 3090) | C1 decode, stop at EOS | C1 decode, 512 fixed | C4 per stream | C4 total, 4 x 512 | TTFT short / 2.3K / 9.1K tokens |
|---|---|---|---|---|---|
| P2P off, MTP off | 113.1 | 113.6 | 84-86 | 330 | 0.04 / 0.59 / 2.33 s |
| P2P off, MTP=1 | 151.1 | n/a | 112.6 | n/a | 0.05 / 0.64 / 2.46 s |
| P2P off, MTP=3 | 147.2 | 152.6 | 91-96 | 308 | 0.05 / 0.61 / 2.47 s |
| NVLink P2P, MTP off | 118.6 | 118.3 | 98-99 | 388 | 0.04 / 0.30 / 1.15 s |
| **NVLink P2P, MTP=1** | **172.5** | **173.8** | **135-141** | **495** | 0.05 / 0.29 / 1.16 s |

"C1 decode, stop at EOS" is 3 prompts (350-1,024 tokens each) one at a time; "512 fixed" forces 512 tokens with
`ignore_eos`. MTP mean acceptance length: 1.77-1.89 at MTP=1, 2.29-2.49 at MTP=3. "NVLink P2P" is `P2P=1`
(`NCCL_P2P_LEVEL=NVL`) on a box whose two cards have an NVLink bridge; without a bridge use the P2P-off rows.
Raw numbers: `results/speed_*.json`.

**Context (256K):** the default launch serves `--max-model-len 262144` at `--gpu-memory-utilization 0.94`, BF16 KV cache.

| KV setting (TP2, MTP=1) | KV pool | Fits | Speed vs default |
|---|---|---|---|
| BF16 KV, util 0.90 | 310,583 tokens | one 256K request (1.2x) | about the same |
| **BF16 KV, util 0.94 (default)** | **386,103 tokens** | **one 256K request (1.47x)** | baseline |
| FP8 KV (`--kv-cache-dtype fp8`), util 0.90 | 501,350 tokens | about one 490K request | 4-9% slower |

Checked on the default launch: a 150K-token request while 4 other streams ran, two 180K requests at once, and one 250K
request. Every prompt recalled 3 of 3 planted needles, with no out-of-memory errors or restarts. FP8 KV works on
Ampere with no patch (100K-token needle test 3/3 in 13 s); it is not the default because it is slower. The speed tables above were measured with the
earlier 131K / util 0.90 launch.

The MTP head ships with Qwen4; its experts are INT4 here too. Speculative decoding does not change the output
distribution; the quality checks above passed again with MTP=1 on (with and without P2P).

**Memory:** 12.0 GiB of weights per GPU. CUDA graphs take 1.7 GiB (2.6 GiB with MTP). The rest of the
`--gpu-memory-utilization 0.94` budget goes to KV cache and activations (peak 22.4 of 24 GiB per card under load). Server start to ready is about 3 minutes
(30 s weight load, the rest is compile/warm-up/graph capture).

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

## Quick start

```bash
hf download Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE --local-dir ~/models/Qwen4-35B-A3B-W4A16-FP8PLE
./launch/launch_tp2.sh            # :8017, 256K context, vision on, MTP=1
docker logs -f qwen4-w4a16        # ready at "OpenAI server is ready to accept requests"
python3 bench/bench_qwen4.py http://127.0.0.1:8017/v1 qwen4-35b-a3b-w4a16 results.json
```

`launch/launch_tp2.sh` is a plain `docker run`; the flags that matter:

```
--trust-remote-code --tensor-parallel-size 2 --disable-custom-all-reduce
--engram-config.disk_offload true
--max-model-len 262144 --gpu-memory-utilization 0.94
--enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
--speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}'
```

Thinking is on by default (`reasoning_effort: high`). Send `"reasoning_effort": "none"` for direct answers.

## MTP (speculative decoding with the built-in head)

`MTP=1` (the default) drafts one token per step with Qwen4's MTP layer; `MTP=3` follows Qwen's recipe;
`MTP=0` turns it off. On 2x 3090, one draft token was the best setting for both single-stream and
4-concurrent decode (table above). The MTP layer needs no extra download: it is in the checkpoint.

```bash
MTP=0 ./launch/launch_tp2.sh   # off
MTP=3 ./launch/launch_tp2.sh   # Qwen's recipe setting
P2P=1 ./launch/launch_tp2.sh   # NVLink bridge between the two cards: fastest setting measured (MTP=1 + P2P)
```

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

## Limits

- **Data-free quantization.** No GPTQ/AWQ calibration. Quality checks are in the results table; a calibrated
  build may do better.
- Only tested with the image above on RTX 3090s. Other GPUs/versions untested.
- vLLM only. Loading this checkpoint with plain transformers was not tested.
- The n-gram table is read from disk every step; on slow storage, prefill and decode will suffer.

- `P2P=1` was measured only with an NVLink bridge. PCIe-only P2P was not tested (`NCCL_P2P_LEVEL=NVL` keeps NCCL off
  PCIe P2P anyway).
- Speed numbers come from 3-4 prompts at temperature 0; expect some spread on other workloads, especially with MTP.
- Long context was checked with needle-in-a-haystack recall (3 needles per prompt) up to one 250K-token request, not
  with a full long-context benchmark. The speed tables above use prompts up to 9.1K tokens.

## License

The scripts in this repo are MIT ([LICENSE](LICENSE)). The model weights are a derivative of
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team (Alibaba), Apache-2.0; see the
Hugging Face model card for the change notice.

## Credits

- Qwen team for Qwen4-35B-A3B and the FP8 release whose n-gram table is reused here.
- vLLM project for the Qwen4 implementation and the Engram disk-offload path.
- Neural Magic / Red Hat for the compressed-tensors format.

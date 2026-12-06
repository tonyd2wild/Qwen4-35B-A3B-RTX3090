# KV cache pools (2x RTX 3090, TP2)

vLLM prints the pool once at startup, as `GPU KV cache size: N tokens`. All servers below used the same model, image and flags. Only three things change between them:
- the speculator;
- the KV dtype;
- `--gpu-memory-utilization` and `--max-model-len`.

| Server | util | max-model-len | KV pool (tokens) | Max concurrency at max-model-len |
|---|---|---|---|---|
| MTP=1, BF16 KV | 0.90 | 131,072 | 310,583 | 2.37x |
| MTP=1, BF16 KV (launcher default) | 0.94 | 262,144 | 386,103 | 1.47x |
| MTP=1, FP8 KV | 0.90 | 131,072 | 501,350 | 3.83x |
| DFlash2 k=7, BF16 KV | 0.90 | 131,072 | 244,344 | 1.86x |
| DFlash2 k=7, BF16 KV | 0.94 | 262,144 | 343,826 | 1.31x |
| MTP=1, FP8 KV | 0.94 | 491,520 | 684,195 | 1.39x |
| DFlash2 k=7, FP8 KV (`--block-size 2304`, BF16 draft KV) | 0.94 | 491,520 | 612,976 | 1.25x |

Log excerpts (TP0 / engine core; timestamps are the server's UTC clock):

```
# MTP=1, BF16 KV, util 0.90, max-model-len 131072
(Worker_TP0 pid=326) INFO 12-04 04:18:10 [gpu_worker.py:862] Available KV cache memory: 6.87 GiB
(EngineCore pid=227) INFO 12-04 04:19:03 [kv_cache_utils.py:1218] GPU KV cache size: 310,583 tokens, Maximum concurrency for 131,072 tokens per request: 2.37x

# MTP=1, BF16 KV, util 0.94, max-model-len 262144
(Worker_TP0 pid=326) INFO 12-04 04:49:10 [gpu_worker.py:862] Available KV cache memory: 7.81 GiB
(EngineCore pid=227) INFO 12-04 04:50:03 [kv_cache_utils.py:1218] GPU KV cache size: 386,103 tokens, Maximum concurrency for 262,144 tokens per request: 1.47x

# MTP=1, FP8 KV, util 0.90, max-model-len 131072
(Worker_TP0 pid=321) INFO 12-04 04:44:35 [gpu_worker.py:862] Available KV cache memory: 6.87 GiB
(EngineCore pid=222) INFO 12-04 04:45:09 [kv_cache_utils.py:1218] GPU KV cache size: 501,350 tokens, Maximum concurrency for 131,072 tokens per request: 3.83x

# DFlash2 k=7, BF16 KV, util 0.90, max-model-len 131072
(Worker_TP0 pid=326) INFO 12-04 04:40:51 [gpu_worker.py:862] Available KV cache memory: 6.36 GiB
(EngineCore pid=227) INFO 12-04 04:41:49 [kv_cache_utils.py:1218] GPU KV cache size: 244,344 tokens, Maximum concurrency for 131,072 tokens per request: 1.86x

# DFlash2 k=7, BF16 KV, util 0.94, max-model-len 262144
(Worker_TP0 pid=268) INFO 12-04 05:03:17 [gpu_worker.py:862] Available KV cache memory: 7.31 GiB
(EngineCore pid=168) INFO 12-04 05:03:49 [kv_cache_utils.py:1218] GPU KV cache size: 343,826 tokens, Maximum concurrency for 262,144 tokens per request: 1.31x

# MTP=1, FP8 KV, util 0.94, max-model-len 491520
(Worker_TP0 pid=213) INFO 12-04 05:12:47 [gpu_worker.py:862] Available KV cache memory: 7.81 GiB
(EngineCore pid=114) INFO 12-04 05:13:18 [kv_cache_utils.py:1218] GPU KV cache size: 684,195 tokens, Maximum concurrency for 491,520 tokens per request: 1.39x

# DFlash2 k=7, FP8 KV, --block-size 2304, util 0.94, max-model-len 491520
(Worker_TP0 pid=213) INFO 12-04 05:08:52 [gpu_worker.py:862] Available KV cache memory: 7.3 GiB
(EngineCore pid=114) INFO 12-04 05:09:30 [kv_cache_utils.py:1218] GPU KV cache size: 612,976 tokens, Maximum concurrency for 491,520 tokens per request: 1.25x

# DFlash2 k=7, FP8 KV, util 0.94, without --block-size (fails at init)
(Worker_TP0 pid=213) INFO 12-04 05:06:55 [interface.py:1195] Setting attention block size to 2240 tokens to ensure that attention page size is >= mamba page size.
(Worker_TP0 pid=213) ERROR 12-04 05:06:55 [multiproc_executor.py:1226] AssertionError: QSA ring capacity 12 must divide the attention block size 2240
```

GPU memory at util 0.94 (MTP=1, BF16 KV):
- Idle: `nvidia-smi` showed 22,418 of 24,576 MiB used on each card.
- Under load (needle and bench runs): peak 22,422 MiB. See `gpu_mem_mtp1_util094*.csv`.

Notes:
- FP8 KV gives 1.61x the BF16 pool at util 0.90 (same 6.87 GiB) and 1.77-1.78x at util 0.94, not 2x. Only the attention KV shrinks; the Gated DeltaNet and n-gram (PLE) state does not.
- At util 0.90, the DFlash2 drafter takes about 21% of the BF16 pool (244,344 vs 310,583 tokens). That covers its weights, its own BF16 draft KV and its CUDA graphs.

## 2026-12-05 update (custom all-reduce, `--max-num-batched-tokens 4096`, `--max-num-seqs 16`)

Two servers on the same 4-card box, same image and patched files. Both use DFlash2 k=7, FP8 KV (`--block-size 2304`, BF16 draft KV), util 0.94 and max-model-len 262,144. Unlike the rows above, these also use `--max-num-seqs 16`, custom all-reduce and a 4,096-token batch budget, so their pools are not comparable one-to-one with the rows above.

| Server | KV pool (tokens) | Max concurrency at 262,144 |
|---|---|---|
| GPU 0+1 (NV3), live | 739,213 | 2.82x |
| GPU 2+3 (NV4) | 735,957 | 2.81x |

```
# GPU 0+1
(Worker pid=213) INFO 12-06 00:59:52 [cuda_communicator.py:380] Using ['CUSTOM', 'PYNCCL'] all-reduce backends (in dispatch order) for group 'tp:0' ...
(Worker_TP0 pid=213) INFO 12-06 01:00:48 [gpu_worker.py:862] Available KV cache memory: 7.61 GiB
(EngineCore pid=114) INFO 12-06 01:01:01 [kv_cache_utils.py:1218] GPU KV cache size: 739,213 tokens, Maximum concurrency for 262,144 tokens per request: 2.82x

# GPU 2+3
(Worker pid=213) INFO 12-06 00:31:49 [cuda_communicator.py:380] Using ['CUSTOM', 'PYNCCL'] all-reduce backends (in dispatch order) for group 'tp:0' ...
(Worker_TP0 pid=213) INFO 12-06 00:32:24 [gpu_worker.py:862] Available KV cache memory: 7.6 GiB
(EngineCore pid=114) INFO 12-06 00:32:37 [kv_cache_utils.py:1218] GPU KV cache size: 735,957 tokens, Maximum concurrency for 262,144 tokens per request: 2.81x
```

#!/usr/bin/env bash
# Qwen4-35B-A3B W4A16 on 2x RTX 3090 (TP2) with RadixArk's DFlash2 drafter instead of the MTP head.
# Same server as launch_tp2.sh (same model, served name, port and flags), plus:
#   - the drafter RadixArk/Qwen4-35B-A3B-Dflash2, downloaded from Hugging Face on first run
#     (not part of this repo; its card lists no license), 7 draft tokens per step
#   - two vLLM files patched by patches/qwen4_dflash2_taps.diff, bind-mounted read-only over the
#     stock image (built on first run by patches/apply_dflash2_patch.sh; the image itself is unchanged)
#
# usage: ./launch/launch_tp2_dflash2.sh [extra vLLM flags]
# env:   GPUS=0,1  PORT=8017  NAME=qwen4-w4a16  MAXLEN=262144  UTIL=0.94
#        KV=auto|fp8 (auto = BF16 KV cache, the default; fp8 = 1.8x the KV pool for 491,520 context,
#                     1-2% slower at 1 stream, 4-5% at 4 streams; use with MAXLEN=491520)
#        P2P=0|1 (1 = let NCCL use NVLink/P2P between the two cards; all DFlash2 numbers used P2P=1)
#        DISABLE_CAR=0|1 (with P2P=1, vLLM's custom all-reduce is on unless DISABLE_CAR=1; P2P=0 always turns it off)
#        MAX_BATCHED=4096 (--max-num-batched-tokens; without it vLLM caps a step at 2048 tokens when drafting)
#        MAX_SEQS= (unset = vLLM default; set MAX_SEQS=8 with UTIL=0.97 to cut CUDA graph VRAM by 0.50 GiB/GPU -> 910K FP8 KV)
#        MARLIN_ATOMIC=0|1 (1 sets VLLM_MARLIN_USE_ATOMIC_ADD=1 for Marlin linear/MoE kernels; helps C4 throughput)
#        K=7 (draft tokens per step; 5 was speed-tested only: faster prose, slower code, quality not checked)
#        MODEL_DIR=~/models/Qwen4-35B-A3B-W4A16-FP8PLE  DRAFT_DIR=~/models/Qwen4-35B-A3B-Dflash2
#        CACHE_DIR=~/.cache/qwen4-dflash2 (JIT/Triton caches, so restarts are faster)
#        IMAGE=vllm/vllm-openai@sha256:63a160da... (the digest the patch was made for)
#        RESTART=no  FORCE=1  DRY_RUN=1 (print the docker command, start nothing)
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
NAME=${NAME:-qwen4-w4a16}
PORT=${PORT:-8017}
GPUS=${GPUS:-0,1}
IMAGE=${IMAGE:-vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286}
MODEL_DIR=${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-W4A16-FP8PLE}
DRAFT_DIR=${DRAFT_DIR:-$HOME/models/Qwen4-35B-A3B-Dflash2}
DRAFT_REPO=RadixArk/Qwen4-35B-A3B-Dflash2
CACHE_DIR=${CACHE_DIR:-$HOME/.cache/qwen4-dflash2}
BUILD=$ROOT/patches/build
RESTART=${RESTART:-no}
# 7 draft tokens = the drafter's block size of 8 (1 anchor + 7). K=5 was speed-tested (README, 2026-12-05 update).
K=${K:-7}
MAX_BATCHED=${MAX_BATCHED:-4096}

[ -f "$MODEL_DIR/model.safetensors.index.json" ] || { echo "no model in $MODEL_DIR (set MODEL_DIR=...)"; exit 1; }

# 1. drafter (~0.75 GB)
if [ "${DRY_RUN:-0}" != 1 ] && [ ! -f "$DRAFT_DIR/config.json" ]; then
  command -v hf >/dev/null || { echo "need the drafter: hf download $DRAFT_REPO --local-dir $DRAFT_DIR"; exit 1; }
  echo "downloading $DRAFT_REPO -> $DRAFT_DIR"
  hf download "$DRAFT_REPO" --local-dir "$DRAFT_DIR"
fi

# 2. patched vLLM files (rebuilt when missing, IMAGE changes, or the diff itself changes)
DIFF_SHA=$(shasum -a 256 "$ROOT/patches/qwen4_dflash2_taps.diff" 2>/dev/null | cut -d' ' -f1 || sha256sum "$ROOT/patches/qwen4_dflash2_taps.diff" | cut -d' ' -f1)
if [ "${DRY_RUN:-0}" != 1 ] && { [ ! -f "$BUILD/vllm_dir.txt" ] || [ "$(cat "$BUILD/image.txt" 2>/dev/null)" != "$IMAGE" ] || [ "$(cat "$BUILD/diff.sha256" 2>/dev/null)" != "$DIFF_SHA" ]; }; then
  IMAGE="$IMAGE" OUT="$BUILD" "$ROOT/patches/apply_dflash2_patch.sh"
  echo "$IMAGE" > "$BUILD/image.txt"
  echo "$DIFF_SHA" > "$BUILD/diff.sha256"
fi
V=$(cat "$BUILD/vllm_dir.txt" 2>/dev/null || echo /usr/local/lib/python3.14/dist-packages/vllm)

KV_ARGS=()
DRAFT_KV=""
case "${KV:-auto}" in
  auto) ;;
  fp8)
    # FP8 KV for the target only. The drafter's own KV stays BF16, as RadixArk's card specifies.
    # --block-size 2304: with k=7 the Qwen4 sparse-attention (QSA) ring holds round_up(4 + 7, 4) = 12 slots,
    # and the attention block size must be a multiple of it. FP8 halves the KV page, so vLLM's hybrid page
    # alignment picks a 2240-token block and init fails ("QSA ring capacity 12 must divide the attention
    # block size 2240"). 2304 = 12 x 192 (also a multiple of 64, and >= 2240); vLLM keeps the larger user
    # block size and pads the Gated DeltaNet state page to match. BF16 KV (1152 = 12 x 96) is not affected.
    KV_ARGS=(--kv-cache-dtype fp8 --block-size 2304)
    DRAFT_KV=',"kv_cache_dtype":"bfloat16"' ;;
  *) echo "KV must be auto or fp8"; exit 1 ;;
esac
# Custom all-reduce: vLLM's own TP all-reduce kernel. On this image it runs on the 3090 (sm_86) over the NVLink
# bridge (log: "Using ['CUSTOM', 'PYNCCL'] all-reduce backends"), faster than NCCL alone. Without a bridge, keep it off.
CAR_ARGS=()
if [ "${P2P:-0}" = 1 ]; then
  NCCL_ENV="-e NCCL_P2P_LEVEL=NVL"
  [ "${DISABLE_CAR:-0}" = 1 ] && CAR_ARGS=(--disable-custom-all-reduce)
else
  NCCL_ENV="-e NCCL_P2P_DISABLE=1 -e NCCL_CUMEM_ENABLE=0"
  CAR_ARGS=(--disable-custom-all-reduce)
fi

EXTRA_ENV=()
[ "${MARLIN_ATOMIC:-0}" = 1 ] && EXTRA_ENV+=(-e VLLM_MARLIN_USE_ATOMIC_ADD=1)
MAX_SEQS_ARGS=()
[ -n "${MAX_SEQS:-}" ] && MAX_SEQS_ARGS=(--max-num-seqs "$MAX_SEQS")

# The drafter must be mounted at a path containing "dflash": vLLM picks the DFlash speculator by name.
CMD=(docker run -d --name "$NAME" --gpus "\"device=$GPUS\"" --ipc=host --restart "$RESTART" -p "$PORT":8000
  $NCCL_ENV -e VLLM_USE_RUST_FRONTEND=1 ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"}
  -v "$MODEL_DIR":/models/model:ro
  -v "$DRAFT_DIR":/models/qwen4-dflash2:ro
  -v "$BUILD/patched/vllm/models/qwen4_exp/nvidia/model.py":"$V/models/qwen4_exp/nvidia/model.py":ro
  -v "$BUILD/patched/vllm/model_executor/models/config.py":"$V/model_executor/models/config.py":ro
  -v "$CACHE_DIR/dotcache":/root/.cache
  -v "$CACHE_DIR/triton":/root/.triton
  "$IMAGE" /models/model
  --served-model-name qwen4-35b-a3b-w4a16
  --trust-remote-code
  --tensor-parallel-size 2 ${CAR_ARGS[@]+"${CAR_ARGS[@]}"}
  --engram-config.disk_offload true
  --max-model-len "${MAXLEN:-262144}" --gpu-memory-utilization "${UTIL:-0.94}"
  --max-num-batched-tokens "$MAX_BATCHED" ${MAX_SEQS_ARGS[@]+"${MAX_SEQS_ARGS[@]}"}
  --limit-mm-per-prompt '{"image":4,"video":0}'
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
  --speculative-config "{\"method\":\"dflash\",\"model\":\"/models/qwen4-dflash2\",\"num_speculative_tokens\":$K$DRAFT_KV}"
  ${KV_ARGS[@]+"${KV_ARGS[@]}"} "$@")

if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi

if [ "${FORCE:-0}" != 1 ]; then
  for g in ${GPUS//,/ }; do
    used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    [ "${used:-0}" -gt 500 ] && { echo "GPU$g is busy (${used} MiB). Free it (./launch/stop.sh) or set FORCE=1."; exit 1; }
  done
fi
mkdir -p "$CACHE_DIR/dotcache" "$CACHE_DIR/triton"
docker rm -f "$NAME" >/dev/null 2>&1 || true
"${CMD[@]}"
echo "starting $NAME on :$PORT, DFlash2 k=$K KV=${KV:-auto} P2P=${P2P:-0} custom-all-reduce=$([ ${#CAR_ARGS[@]} = 0 ] && echo on || echo off) batch=$MAX_BATCHED seqs=${MAX_SEQS:-default}  (follow: docker logs -f $NAME; ready at 'OpenAI server is ready to accept requests', ~3.5 min)"

#!/usr/bin/env bash
# Qwen4-35B-A3B W4A16 (+ Qwen's FP8 n-gram table) on 2x RTX 3090, tensor parallel 2, vision on.
#   The 20.5 GB FP8 n-gram (PLE/Engram) table stays on NVMe: vLLM reads the rows it
#   needs each step (--engram-config.disk_offload), so host RAM stays small.
#
# usage: ./launch/launch_tp2.sh [extra vLLM flags]
# env:   GPUS=0,1  PORT=8017  NAME=qwen4-w4a16  MAXLEN=262144  UTIL=0.94
#        MTP=1 (draft tokens for the built-in MTP head; 0 = off. 1 was fastest on 2x 3090)
#        MODEL_DIR=~/models/Qwen4-35B-A3B-W4A16-FP8PLE  IMAGE=vllm/vllm-openai:qwen4
#        P2P=0|1 (1 = let NCCL use NVLink/P2P between the two cards)  RESTART=no  FORCE=1
#        DISABLE_CAR=1|0 (1 = --disable-custom-all-reduce, the default here: the MTP tiers were measured that way.
#                    With P2P=1, DISABLE_CAR=0 turns vLLM's custom all-reduce on; it sped up DFlash2 (README,
#                    2026-12-05 update) but MTP has not been benchmarked with it yet. P2P=0 always keeps it off)
#        KV=auto|fp8 (auto = BF16 KV cache, the default; fp8 = 1.6-1.8x the KV pool, 4-9% slower;
#                     with MAXLEN=491520 it serves 491,520 tokens of context)
set -eu
NAME=${NAME:-qwen4-w4a16}
PORT=${PORT:-8017}
GPUS=${GPUS:-0,1}
IMAGE=${IMAGE:-vllm/vllm-openai:qwen4}
MODEL_DIR=${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-W4A16-FP8PLE}
RESTART=${RESTART:-no}

KV_ARGS=()
case "${KV:-auto}" in
  auto) ;;
  fp8) KV_ARGS=(--kv-cache-dtype fp8) ;;
  *) echo "KV must be auto or fp8"; exit 1 ;;
esac

[ -f "$MODEL_DIR/model.safetensors.index.json" ] || { echo "no model in $MODEL_DIR (set MODEL_DIR=...)"; exit 1; }
if [ "${FORCE:-0}" != 1 ]; then
  for g in ${GPUS//,/ }; do
    used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    [ "${used:-0}" -gt 500 ] && { echo "GPU$g is busy (${used} MiB). Free it or set FORCE=1."; exit 1; }
  done
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true

SPEC=()
MTP=${MTP:-1}
if [ "$MTP" != 0 ]; then
  SPEC=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP,\"index_share_for_mtp_iteration\":true}")
fi

CAR_ARGS=(--disable-custom-all-reduce)
if [ "${P2P:-0}" = 1 ]; then
  NCCL_ENV="-e NCCL_P2P_LEVEL=NVL"
  [ "${DISABLE_CAR:-1}" = 0 ] && CAR_ARGS=()
else
  NCCL_ENV="-e NCCL_P2P_DISABLE=1 -e NCCL_CUMEM_ENABLE=0"
fi

# shellcheck disable=SC2086
docker run -d --name "$NAME" --gpus "\"device=$GPUS\"" --ipc=host --restart "$RESTART" -p "$PORT":8000 \
  $NCCL_ENV -e VLLM_USE_RUST_FRONTEND=1 \
  -v "$MODEL_DIR":/models/model:ro "$IMAGE" /models/model \
  --served-model-name qwen4-35b-a3b-w4a16 \
  --trust-remote-code \
  --tensor-parallel-size 2 ${CAR_ARGS[@]+"${CAR_ARGS[@]}"} \
  --engram-config.disk_offload true \
  --max-model-len "${MAXLEN:-262144}" --gpu-memory-utilization "${UTIL:-0.94}" \
  --limit-mm-per-prompt '{"image":4,"video":0}' \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  ${SPEC[@]+"${SPEC[@]}"} ${KV_ARGS[@]+"${KV_ARGS[@]}"} "$@"
echo "starting $NAME on :$PORT, MTP=$MTP KV=${KV:-auto} P2P=${P2P:-0}  (follow: docker logs -f $NAME; ready at 'OpenAI server is ready to accept requests')"

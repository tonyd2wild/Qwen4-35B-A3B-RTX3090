#!/usr/bin/env bash
# Build the two patched vLLM files that let RadixArk's DFlash2 drafter run on the Qwen4 target.
#
#   1. copies the two stock files out of the vLLM image (no GPU needed, nothing in the image changes)
#   2. applies patches/qwen4_dflash2_taps.diff with `patch -p1 --fuzz=0`
#   3. checks the sha256 of the inputs and outputs against the tested image, and byte-compiles
#      the results with the image's own Python
#
# Output (bind-mounted read-only by launch/launch_tp2_dflash2.sh):
#   $OUT/patched/vllm/models/qwen4_exp/nvidia/model.py
#   $OUT/patched/vllm/model_executor/models/config.py
#   $OUT/vllm_dir.txt   (where the vllm package lives inside the image)
#
# usage: ./patches/apply_dflash2_patch.sh
# env:   IMAGE=vllm/vllm-openai@sha256:63a160da...  OUT=patches/build
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE=${IMAGE:-vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286}
OUT=${OUT:-$HERE/build}
DIFF=$HERE/qwen4_dflash2_taps.diff

# sha256 as tested (vLLM 0.1.dev26393+gf247de72b in the image above)
STOCK_MODEL=7231086ca7f183da3806f30ffc9eb4f9e697c81e6471c206a715fcd2dd8a18cb
STOCK_CONFIG=307e3633a8449cf0f401e976e3247a69504f9061be2eb7894b62b5af5e03848a
PATCHED_MODEL=fd15b646f527be29798ac3fcebd1f05607a39af1ae552f9222423d6d039b1e69
PATCHED_CONFIG=568db3b2feab89b9b27b3aa29dd0742afb01959082cf1f07c15034226c1b8032

MODEL_REL=vllm/models/qwen4_exp/nvidia/model.py
CONFIG_REL=vllm/model_executor/models/config.py

command -v patch >/dev/null || { echo "needs 'patch' (sudo apt install patch)"; exit 1; }
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
check() {  # check FILE EXPECTED LABEL
  local got; got=$(sha "$1")
  if [ "$got" = "$2" ]; then echo "  ok   $3"; else echo "  WARN $3: sha256 $got differs from the tested file"; MISMATCH=1; fi
}
MISMATCH=0

docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull "$IMAGE"

# where vllm lives in the image (find_spec does not import vllm, so no GPU / CUDA init)
VLLM_PARENT=$(docker run --rm --entrypoint python3 "$IMAGE" -c \
  'import importlib.util as u, os; print(os.path.dirname(list(u.find_spec("vllm").submodule_search_locations)[0]))')
echo "vllm package in the image: $VLLM_PARENT/vllm"

rm -rf "$OUT/stock" "$OUT/patched"
mkdir -p "$OUT/stock/$(dirname $MODEL_REL)" "$OUT/stock/$(dirname $CONFIG_REL)"
for rel in $MODEL_REL $CONFIG_REL; do
  docker run --rm --entrypoint cat "$IMAGE" "$VLLM_PARENT/$rel" > "$OUT/stock/$rel"
done
echo "stock files:"
check "$OUT/stock/$MODEL_REL" $STOCK_MODEL "$MODEL_REL"
check "$OUT/stock/$CONFIG_REL" $STOCK_CONFIG "$CONFIG_REL"

cp -R "$OUT/stock" "$OUT/patched"
if ! patch -d "$OUT/patched" -p1 --fuzz=0 --forward --batch --dry-run < "$DIFF" >/dev/null; then
  echo "the diff does not apply to this image's files; use the tested image digest"; rm -rf "$OUT/patched"; exit 1
fi
patch -d "$OUT/patched" -p1 --fuzz=0 --forward --batch < "$DIFF"
find "$OUT/patched" -name '*.orig' -delete
echo "patched files:"
check "$OUT/patched/$MODEL_REL" $PATCHED_MODEL "$MODEL_REL"
check "$OUT/patched/$CONFIG_REL" $PATCHED_CONFIG "$CONFIG_REL"

# byte-compile with the image's Python (syntax check only; writes nothing)
docker run --rm -v "$OUT/patched":/p:ro --entrypoint python3 "$IMAGE" -c \
  "import sys; [compile(open('/p/'+f).read(), f, 'exec') for f in sys.argv[1:]]; print('  ok   compiles')" \
  "$MODEL_REL" "$CONFIG_REL"

echo "$VLLM_PARENT/vllm" > "$OUT/vllm_dir.txt"
[ "$MISMATCH" = 0 ] || echo "NOTE: the image differs from the tested one; the diff applied cleanly, but this combination is untested."
echo "done: $OUT/patched"

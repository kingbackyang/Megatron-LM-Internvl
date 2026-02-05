#!/bin/bash
set -euo pipefail

PRETRAIN_SCRIPT=${PRETRAIN_SCRIPT:-examples/multimodal/internvl3_5_1b/pretraining_internvl3_5_1b.sh}

_get_var() {
  local key="$1"
  local file="$2"
  if [[ -f "$file" ]]; then
    local line
    line=$(grep -E "^${key}=" "$file" | head -n 1 | cut -d= -f2-)
    line=${line%\"}
    line=${line#\"}
    echo "$line"
  fi
}

WORKSPACE=${WORKSPACE:-$(_get_var WORKSPACE "$PRETRAIN_SCRIPT")}
LOAD_NAME=${LOAD_NAME:-$(_get_var LOAD_NAME "$PRETRAIN_SCRIPT")}
TOKENIZER_MODEL=${TOKENIZER_MODEL:-$(_get_var TOKENIZER_MODEL "$PRETRAIN_SCRIPT")}

MODEL_DIR=${MODEL_DIR:-${TOKENIZER_MODEL}}
MCORE_DIR=${MCORE_DIR:-${WORKSPACE}/${LOAD_NAME}}

IMAGE_DEFAULT=/workspace/Dockers/dockers/Megatron-LM/examples/multimodal/assets/pretrain_curves.png
IMAGE=${IMAGE:-$IMAGE_DEFAULT}

PROMPT_DEFAULT=$'<image>\nDescribe this image briefly.'
PROMPT=${PROMPT:-$PROMPT_DEFAULT}
HF_PROMPT=${HF_PROMPT:-$PROMPT}

OUT_DIR=${OUT_DIR:-examples/multimodal/internvl3_5_1b/consistency_test}
NPROC_PER_NODE=${NPROC_PER_NODE:-1}
SKIP_HF=${SKIP_HF:-0}
USE_TILING=${USE_TILING:-1}
MAX_NUM_TILES=${MAX_NUM_TILES:-12}
USE_THUMBNAIL=${USE_THUMBNAIL:-1}
USE_HF_PROCESSOR=${USE_HF_PROCESSOR:-1}
TEXT_ONLY=${TEXT_ONLY:-0}
DUMP_VISION=${DUMP_VISION:-0}
DUMP_PROJ=${DUMP_PROJ:-0}

if [[ "${TEXT_ONLY}" == "1" ]]; then
  PROMPT="$(echo "${PROMPT}" | sed -e 's/<image>//g' -e 's/<IMG_CONTEXT>//g' -e 's/<img>//g' -e 's#</img>##g')"
  PROMPT="$(echo "${PROMPT}" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
  HF_PROMPT="${PROMPT}"
else
  if [[ "${HF_PROMPT}" != *"<IMG_CONTEXT>"* ]]; then
    HF_PROMPT="${HF_PROMPT//<image>/<IMG_CONTEXT>}"
    HF_PROMPT="${HF_PROMPT//<img>/}"
    HF_PROMPT="${HF_PROMPT//<\/img>/}"
  fi
fi

if [[ -z "${MODEL_DIR}" ]]; then
  echo "MODEL_DIR is empty. Set MODEL_DIR or TOKENIZER_MODEL." >&2
  exit 1
fi
if [[ -z "${MCORE_DIR}" ]]; then
  echo "MCORE_DIR is empty. Set MCORE_DIR or WORKSPACE/LOAD_NAME." >&2
  exit 1
fi
if [[ -z "${IMAGE}" ]]; then
  echo "IMAGE is empty. Set IMAGE." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

HF_OUT="${OUT_DIR}/hf_lp.npy"
MEGA_OUT="${OUT_DIR}/mega_lp.npy"
CMP_OUT="${OUT_DIR}/compare.txt"
HF_VISION_OUT="${OUT_DIR}/hf_vision.npy"
MEGA_VISION_OUT="${OUT_DIR}/mega_vision.npy"
HF_VISION_PRE_OUT="${OUT_DIR}/hf_vision_pre.npy"
MEGA_VISION_PRE_OUT="${OUT_DIR}/mega_vision_pre.npy"
MEGA_PROJ_OUT="${OUT_DIR}/mega_proj.npz"

if [[ "${SKIP_HF}" != "1" ]]; then
  echo "[HF] exporting prompt logprobs..."
  python examples/multimodal/internvl3_5_1b/consistency_test_hf_internvl.py \
    --model-dir "${MODEL_DIR}" \
    --image "${IMAGE}" \
    --prompt "${HF_PROMPT}" \
    --out "${HF_OUT}" \
    --out-meta "${OUT_DIR}/hf_meta.json" \
    $( [[ "${DUMP_VISION}" == "1" ]] && echo "--out-vision-pre ${HF_VISION_PRE_OUT}" ) \
    $( [[ "${DUMP_VISION}" == "1" ]] && echo "--out-vision ${HF_VISION_OUT}" ) \
    $( [[ "${TEXT_ONLY}" == "1" ]] && echo "--text-only" )
else
  echo "[HF] skipped (SKIP_HF=1)"
fi

echo "[Megatron] exporting prompt logprobs..."
torchrun --nproc_per_node "${NPROC_PER_NODE}" \
  examples/multimodal/internvl3_5_1b/consistency_test_megatron_internvl.py \
  --load "${MCORE_DIR}" \
  --no-load-rng \
  --micro-batch-size 1 \
  --global-batch-size 1 \
  --tokenizer-type MultimodalTokenizer \
  --tokenizer-model "${MODEL_DIR}" \
  --tokenizer-prompt-format chatml \
  --image-tag-type internvl \
  --language-model-type internvl3_5_1b \
  --vision-model-type internvit300M \
  --img-h 448 --img-w 448 --patch-dim 14 --pixel-shuffle \
  --seq-length 1024 --decoder-seq-length 4096 \
  --max-position-embeddings 40960 \
  --num-layers 28 --hidden-size 1024 --num-attention-heads 16 \
  --ffn-hidden-size 3072 --vocab-size 151936 --padded-vocab-size 151936 \
  --group-query-attention --num-query-groups 8 --kv-channels 128 --qk-layernorm \
  --position-embedding-type rope --rotary-base 1000000 \
  --inference-max-seq-length 4096 \
  --transformer-impl transformer_engine --bf16 \
  --normalization RMSNorm \
  --untie-embeddings-and-output-weights \
  --disable-vision-class-token \
  $( [[ "${USE_HF_PROCESSOR}" == "1" ]] && echo "--use-hf-processor" ) \
  $( [[ "${USE_TILING}" == "1" ]] && echo "--use-tiling" ) \
  --max-num-tiles "${MAX_NUM_TILES}" \
  $( [[ "${USE_THUMBNAIL}" == "1" ]] && echo "--use-thumbnail" ) \
  --image "${IMAGE}" \
  --prompt "${PROMPT}" \
  --out "${MEGA_OUT}" \
  --out-meta "${OUT_DIR}/mega_meta.json" \
  $( [[ "${DUMP_PROJ}" == "1" ]] && echo "--out-proj ${MEGA_PROJ_OUT}" ) \
  $( [[ "${DUMP_VISION}" == "1" ]] && echo "--out-vision-pre ${MEGA_VISION_PRE_OUT}" ) \
  $( [[ "${DUMP_VISION}" == "1" ]] && echo "--out-vision ${MEGA_VISION_OUT}" ) \
  $( [[ "${TEXT_ONLY}" == "1" ]] && echo "--text-only" )

if [[ -f "${HF_OUT}" && -f "${MEGA_OUT}" ]]; then
  echo "[Compare]"
  python examples/multimodal/internvl3_5_1b/compare_prompt_logprobs.py \
    --a "${HF_OUT}" \
    --b "${MEGA_OUT}" | tee "${CMP_OUT}"
else
  echo "[Compare] skipped (missing hf or megatron output)"
fi

echo "Done. Outputs in ${OUT_DIR}"

#!/bin/bash
set -euo pipefail

# Pretrain InternVL3_5-1B (TP=1)

export NCCL_IB_SL=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
MODEL_NAME="mcore-internvl3_5-1b-pretraining"

# Required envs
WORKSPACE=/workspace/Dockers/dockers/Megatron-LM
LOAD_NAME=examples/multimodal/internvl3_5_1b/InternVL3_5-1B-HF_mcore
TOKENIZER_MODEL=examples/multimodal/internvl3_5_1b/InternVL3_5-1B-HF

# Optional overrides
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
VISION_MODEL_TYPE=${VISION_MODEL_TYPE:-internvit300M}
IMAGE_TAG_TYPE=${IMAGE_TAG_TYPE:-internvl}
PATCH_DIM=${PATCH_DIM:-14}
IMG_H=${IMG_H:-448}
IMG_W=${IMG_W:-448}
TOKENIZER_PROMPT_FORMAT=${TOKENIZER_PROMPT_FORMAT:-chatml}
LANGUAGE_MODEL_TYPE=${LANGUAGE_MODEL_TYPE:-internvl3_5_1b}

SOURCE=$(pwd)
OUTPUT_BASE="${WORKSPACE}/output"
OUTPUT="${OUTPUT_BASE}/${MODEL_NAME}"

FINETUNE_DIR=${OUTPUT}
LOGS_DIR="${OUTPUT}/logs"
TENSORBOARD_DIR="${OUTPUT}/tensorboard"

export TRITON_CACHE_DIR="${WORKSPACE}/triton-cache/"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

CHECKPOINT_DIR="${WORKSPACE}/${LOAD_NAME}"
DATA_TRAIN="${SOURCE}/examples/multimodal/internvl3_5_1b/pretrain_dataset.yaml"

# Minimal smoke-test friendly defaults
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-32}
BZ=${GLOBAL_BATCH_SIZE:-256}
NW=${NUM_WORKERS:-2}
HD=${HIDDEN_DROPOUT:-0.1}
LI=${LOG_INTERVAL:-10}
TRAIN_ITERS=${TRAIN_ITERS:-10000}
LR=${LR:-0.00015}

OPTIONS=" \
    --apply-layernorm-1p \
    --attention-softmax-in-fp32 \
    --use-checkpoint-args \
    --use-distributed-optimizer \
    --transformer-impl local \
    --normalization RMSNorm \
    --group-query-attention \
    --num-query-groups 8 \
    --kv-channels 128 \
    --qk-layernorm \
    --norm-epsilon 1.0e-6 \
    --no-masked-softmax-fusion \
    --num-workers ${NW} \
    --exit-duration-in-mins 230 \
    --use-flash-attn \
    --untie-embeddings-and-output-weights \
    --position-embedding-type rope \
    --rotary-percent 1.0 \
    --rotary-base 1000000 \
    --swiglu \
    --attention-dropout 0.0 \
    --hidden-dropout ${HD} \
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 1 \
    --num-layers 28 \
    --hidden-size 1024 \
    --num-attention-heads 16 \
    --ffn-hidden-size 3072 \
    --vocab-size 151936 \
    --padded-vocab-size 151936 \
    --seq-length 1024 \
    --decoder-seq-length 4096 \
    --max-position-embeddings 40960 \
    --train-iters ${TRAIN_ITERS} \
    --micro-batch-size ${MICRO_BATCH_SIZE} \
    --global-batch-size ${BZ} \
    --lr-decay-iters ${TRAIN_ITERS} \
    --lr-warmup-fraction .01 \
    --lr ${LR} \
    --min-lr 1.0e-5 \
    --lr-decay-style cosine \
    --use-checkpoint-opt_param-scheduler \
    --log-interval ${LI} \
    --eval-iters 0 \
    --eval-interval 1 \
    --tokenizer-type MultimodalTokenizer \
    --tokenizer-model ${TOKENIZER_MODEL} \
    --tokenizer-prompt-format ${TOKENIZER_PROMPT_FORMAT} \
    --data-path ${DATA_TRAIN} \
    --prompt-path ${SOURCE}/examples/multimodal/manual_prompts.json \
    --save-interval 50 \
    --save ${FINETUNE_DIR} \
    --load ${FINETUNE_DIR} \
    --dataloader-save ${FINETUNE_DIR}/dataloader \
    --pretrained-checkpoint ${CHECKPOINT_DIR} \
    --split 100,0,0 \
    --clip-grad 1.0 \
    --weight-decay 1e-2 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --init-method-std 0.014 \
    --log-params-norm \
    --log-num-zeros-in-grad \
    --bf16 \
    --eod-mask-loss \
    --freeze-LM \
    --freeze-ViT \
    --patch-dim ${PATCH_DIM} \
    --img-h ${IMG_H} \
    --img-w ${IMG_W} \
    --pixel-shuffle \
    --dataloader-type external \
    --tensorboard-dir ${TENSORBOARD_DIR} \
    --language-model-type ${LANGUAGE_MODEL_TYPE} \
    --vision-model-type ${VISION_MODEL_TYPE} \
    --image-tag-type ${IMAGE_TAG_TYPE} \
    --disable-vision-class-token \
    --allow-missing-vision-projection-checkpoint \
    --ckpt-format torch \
    --distributed-timeout-minutes 60 \
"

export NVTE_APPLY_QK_LAYER_SCALING=0
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=1

torchrun --nproc_per_node ${NPROC_PER_NODE} examples/multimodal/train.py ${OPTIONS}

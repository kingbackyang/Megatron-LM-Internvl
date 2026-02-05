# InternVL3_5-1B Multimodal Pretrain Runbook (Megatron-LM)

This is a concise, end-to-end runbook for **getting InternVL3_5-1B pretraining running** with Megatron-LM multimodal. It captures the working setup and common pitfalls we hit during bring-up.

---

## 0. Paths used in examples

- Repo: `/workspace/Dockers/dockers/Megatron-LM`
- HF model dir: `examples/multimodal/internvl3_5_1b/InternVL3_5-1B-HF`
- MCore output: `${WORKSPACE}/internvl3_5_1b_mcore`
- Training output: `${WORKSPACE}/output/mcore-internvl3_5-1b-pretraining`

---

## 1. Convert HF -> MCore checkpoint

```bash
python examples/multimodal/internvl3_5_1b/convert_internvl3_5_1b_to_mcore.py \
  --model-dir examples/multimodal/internvl3_5_1b/InternVL3_5-1B-HF \
  --output-dir ${WORKSPACE}/internvl3_5_1b_mcore \
  --tensor-parallel-size 1
```

Expected output:
```
${WORKSPACE}/internvl3_5_1b_mcore/
  latest_checkpointed_iteration.txt
  iter_0000001/mp_rank_00/model_optim_rng.pt
```

---

## 2. Dataset (energon)

`examples/multimodal/internvl3_5_1b/pretrain_dataset.yaml` should point to your prepared energon dataset:

```
splits:
  train:
    datasets:
      - path: /path/to/your/energon/dataset
```

---

## 3. Train script (TP=1)

Main script:
```
examples/multimodal/internvl3_5_1b/pretraining_internvl3_5_1b.sh
```

Required env vars:
```bash
export WORKSPACE=/workspace/Dockers/dockers/Megatron-LM
export LOAD_NAME=internvl3_5_1b_mcore
export TOKENIZER_MODEL=examples/multimodal/internvl3_5_1b/InternVL3_5-1B-HF
```

Run:
```bash
NPROC_PER_NODE=8 \
MICRO_BATCH_SIZE=4 \
GLOBAL_BATCH_SIZE=256 \
bash examples/multimodal/internvl3_5_1b/pretraining_internvl3_5_1b.sh
```

Notes:
- `MICRO_BATCH_SIZE` is per-GPU. With 8 GPUs, micro=4 and global=256 uses grad accumulation.
- `TOKENIZER_MODEL` should point to the **HF tokenizer directory** (contains `tokenizer.json`).

---

## 4. Key settings (why they matter)

- `--transformer-impl local`
  - Converter writes **local** naming. Do not use `--use-te`.

- `--pixel-shuffle`
  - InternVL `downsample_ratio=0.5`. This reduces image tokens to 256.

- `--padded-vocab-size 151936`
  - Checkpoint vocab is 151936. HF tokenizer length is 151679. Padding must match.

- `--use-checkpoint-opt_param-scheduler`
  - Needed when resuming from existing output checkpoint.

- `--eval-iters 0 --eval-interval 1`
  - Disable validation while avoiding division by zero.

---

## 5. Common errors and fixes

### 5.1 `unknown language model type internvl3_5_1b`
Fix: sync updated file to server:
```
examples/multimodal/config.py
```

### 5.2 `No checkpoint found in load directory or pretrained directory`
Fix: ensure mcore dir has:
```
latest_checkpointed_iteration.txt
iter_0000001/mp_rank_00/model_optim_rng.pt
```
Also ensure:
```
CHECKPOINT_DIR = ${WORKSPACE}/${LOAD_NAME}
```

### 5.3 `size mismatch for word_embeddings`
Fix: set:
```
--padded-vocab-size 151936
```

### 5.4 `ZeroDivisionError ... eval_interval`
Fix: do not set `--eval-interval 0`. Use:
```
--eval-iters 0
--eval-interval 1
```

### 5.5 `OptimizerParamScheduler ... warmup mismatch`
Fix: resume with:
```
--use-checkpoint-opt_param-scheduler
```
(or remove old output checkpoint if you want to restart)

### 5.6 `dataset state ... does not exist`
This is safe. It just means no dataloader state yet. If you want to hide it, remove:
```
--dataloader-save ...
```

---

## 6. Performance sanity

Example log:
```
iteration 60 | elapsed time per iteration (ms): 897.7 | global batch size: 256
```

Approx tokens per day (upper bound):
- Iter/day: 86400 / 0.9s ≈ 96,000
- Tokens/iter: 256 * 4096 = 1,048,576
- Tokens/day: ~100.7B (upper bound if fully packed)

---

## 7. Useful knobs

- Increase per-GPU batch:
  - `MICRO_BATCH_SIZE=4` or `8`
- Increase throughput:
  - reduce `--seq-length` or `--decoder-seq-length`
- Change warmup:
  - adjust `--lr-warmup-fraction`

---

## 8. Current working script snapshot

File:
```
examples/multimodal/internvl3_5_1b/pretraining_internvl3_5_1b.sh
```

Key parameters already set in script:
- InternVL language config (28L, 1024 hidden, GQA)
- InternViT-300M vision config (448/14)
- Pixel shuffle enabled
- Padded vocab size forced to 151936
- Eval disabled


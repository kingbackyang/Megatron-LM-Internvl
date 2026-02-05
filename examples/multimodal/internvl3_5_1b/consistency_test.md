# InternVL3_5-1B Consistency Test (HF vs Megatron)

This check compares **prompt log-probabilities** between:
- **HF InternVL3_5-1B** (original model)
- **Megatron MCore** checkpoint (converted + sharded)

It avoids generation randomness by comparing logprobs on the **text prompt tokens** only
(image tokens are filtered out automatically).

---

## Files

- `consistency_test_hf_internvl.py`
- `consistency_test_megatron_internvl.py`
- `compare_prompt_logprobs.py`
- `run_consistency_test.sh` (one-click runner)

---

## 1. One-click (recommended)

```bash
# The script will read WORKSPACE / LOAD_NAME / TOKENIZER_MODEL from
# pretraining_internvl3_5_1b.sh by default.
# You can override any path via env vars below.
export IMAGE=/Users/jingruyang/Desktop/research_projects/code_upload/wecar_pretrain/Megatron-LM/examples/multimodal/assets/pretrain_curves.png
export PROMPT='<image>\nDescribe this image briefly.'

bash examples/multimodal/internvl3_5_1b/run_consistency_test.sh

# Text-only sanity check (no image tokens)
# TEXT_ONLY=1 bash examples/multimodal/internvl3_5_1b/run_consistency_test.sh
```

Outputs:
```
${WORKSPACE}/consistency_test/hf_lp.npy
${WORKSPACE}/consistency_test/mega_lp.npy
${WORKSPACE}/consistency_test/compare.txt
```

---

## 2. Manual steps (if you want control)

### 2.1 HF side

```bash
python examples/multimodal/internvl3_5_1b/consistency_test_hf_internvl.py \
  --model-dir /path/to/InternVL3_5-1B-HF \
  --image /path/to/test.jpg \
  --prompt "<image>\nDescribe this image briefly." \
  --out /tmp/hf_lp.npy \
  --out-meta /tmp/hf_meta.json
```

### 2.2 Megatron side

```bash
torchrun --nproc_per_node 1 \
  examples/multimodal/internvl3_5_1b/consistency_test_megatron_internvl.py \
  --load /path/to/internvl3_5_1b_mcore \
  --tokenizer-type MultimodalTokenizer \
  --tokenizer-model /path/to/InternVL3_5-1B-HF \
  --tokenizer-prompt-format chatml \
  --image-tag-type internvl \
  --language-model-type internvl3_5_1b \
  --vision-model-type internvit300M \
  --img-h 448 --img-w 448 --patch-dim 14 --pixel-shuffle \
  --seq-length 1024 --decoder-seq-length 4096 \
  --num-layers 28 --hidden-size 1024 --num-attention-heads 16 \
  --ffn-hidden-size 3072 --vocab-size 151936 --padded-vocab-size 151936 \
  --group-query-attention --num-query-groups 8 --kv-channels 128 --qk-layernorm \
  --position-embedding-type rope --rotary-base 1000000 \
  --transformer-impl local --bf16 \
  --disable-vision-class-token \
  --image /path/to/test.jpg \
  --prompt "<image>\nDescribe this image briefly." \
  --out /tmp/mega_lp.npy \
  --out-meta /tmp/mega_meta.json
```

### 2.3 Compare

```bash
python examples/multimodal/internvl3_5_1b/compare_prompt_logprobs.py \
  --a /tmp/hf_lp.npy \
  --b /tmp/mega_lp.npy
```

---

## Notes / Common pitfalls

- **Prompt must contain `<image>`** so the Megatron tokenizer inserts the image token.
- The HF side expects `<IMG_CONTEXT>`; the script auto-rewrites `<image>` -> `<IMG_CONTEXT>` for HF.
- InternVL HF expands `<IMG_CONTEXT>` into many image tokens; the scripts filter those tokens
  before comparison.
- InternVL HF also uses **tiling + thumbnail**. The one-click script defaults to:
  `--use-tiling --max-num-tiles 12 --use-thumbnail` to match HF preprocessing.
- If you still see large diffs, enable HF preprocessing in Megatron with
  `USE_HF_PROCESSOR=1` (default in the one-click script).
- HF side requires `trust_remote_code=True`. If you are fully offline, make sure
  the model code files are already in the HF directory.
- Megatron side must use **the same config** as training:
  - `--transformer-impl local`
  - `--pixel-shuffle`
  - `--padded-vocab-size 151936`
- If HF or Megatron logprobs length differs, the comparison script trims to
  the shorter length.

---

## What "good" looks like

Small numerical differences are expected (bf16 + different kernels). Typical:
- `max_abs_diff` in ~1e-2 to 1e-1 range
- `cosine_similarity` very close to 1.0

If the diff is huge, mapping or config is likely wrong.

# InternVL 3.5 1B (Megatron-LM) Runbook

> This doc summarizes local changes, why they were made, and how to reproduce smoke tests and training.
> You chose to **fork** and keep changes locally (no upstream PR).

---

## 1) What Changed and Why

### A) HF -> MCore conversion
**File**: `examples/multimodal/internvl3_5_1b/convert_internvl3_5_1b_to_mcore.py`

**Change**:
- Fixed projector weight key mapping from:
  - `vision_projection.encoder.layers.0.mlp.*`
  - to `vision_projection.encoder.*`

**Why**:
- `MultimodalProjector` uses an `MLP` encoder directly (no TransformerBlock wrapper), so the correct keys are under `vision_projection.encoder.*`.
- Wrong keys caused projector weights to be **ignored**, leaving random init and breaking multimodal alignment.

---

### B) InternVL config alignment (model side)
**Files**:
- `examples/multimodal/config.py`
- `examples/multimodal/layer_specs.py`
- `examples/multimodal/model.py`

**Changes**:
- Added `internvl3_5_1b` language config (RMSNorm, qk_layernorm, rope base, etc.).
- Enabled qk_layernorm wiring in TE / non-TE layer specs.
- Propagated `rotary_base` into language config when not preset.
- Set `image_token_index` to `<IMG_CONTEXT>` when `image_tag_type=internvl`.

**Why**:
- InternVL text backbone uses QK layernorm and specific RoPE base.
- InternVL uses `<IMG_CONTEXT>` as the **actual image token id**.
- Model side must exactly mirror HF to avoid drift.

---

### C) InternVL dataset alignment (data side)
**File**: `examples/multimodal/dataset_helpers.py`

**Change**:
- In `image_tag_type=internvl` mode, remap `<image>` token id -> `<IMG_CONTEXT>` id after tokenization.

**Why**:
- Data pipeline previously injected `<image>` tokens.
- Model expects `<IMG_CONTEXT>` tokens.
- Mismatch causes `num_image_tiles` split errors and breaks training.

---

### D) LLaVA preprocess supports expanded image tokens
**File**: `megatron/core/models/multimodal/llava_model.py`

**Change**:
- If image tokens are already expanded (e.g., HF processor expands `<IMG_CONTEXT>` into per-patch tokens), skip placeholder expansion and keep length.

**Why**:
- Prevents double-expansion and token misalignment.
- Enables HF-processor-aligned multimodal consistency.

---

## 2) Smoke Tests

### 2.1 Text-only consistency
```
TEXT_ONLY=1 bash examples/multimodal/internvl3_5_1b/run_consistency_test.sh
```
Expected: cosine similarity ~ 1.0

---

### 2.2 Multimodal consistency (HF vs Megatron)
```
DUMP_VISION=1 USE_HF_PROCESSOR=1 USE_TILING=1 MAX_NUM_TILES=12 USE_THUMBNAIL=1 \
IMAGE=/workspace/Dockers/dockers/Megatron-LM/examples/multimodal/assets/pretrain_curves.png \
PROMPT=$'<image>\nDescribe this image briefly.' \
bash examples/multimodal/internvl3_5_1b/run_consistency_test.sh
```
Expected: cosine similarity ~ 0.999+

---

## 3) Launch Scripts (Training)

### 3.1 Convert HF -> MCore
```
python examples/multimodal/internvl3_5_1b/convert_internvl3_5_1b_to_mcore.py \
  --model-dir /workspace/Dockers/dockers/Megatron-LM/examples/multimodal/internvl3_5_1b/InternVL3_5-1B-HF \
  --output-dir /workspace/Dockers/dockers/Megatron-LM/examples/multimodal/internvl3_5_1b/InternVL3_5-1B-HF_mcore \
  --tensor-parallel-size 1
```

---

### 3.2 Pretraining (script)
```
cd /workspace/Dockers/dockers/Megatron-LM
bash examples/multimodal/internvl3_5_1b/pretraining_internvl3_5_1b.sh
```

Key defaults in the script:
- `IMAGE_TAG_TYPE=internvl`
- `--image-tag-type internvl`
- `--pixel-shuffle`
- `--rotary-base 1000000`
- `--qk-layernorm`
- `--normalization RMSNorm`

---

## 4) End-to-End: From Data to Training

### Step 1) Prepare data
- Prepare multimodal data in Energon-compatible format.
- Ensure **image tags exist only when images exist**.
- For InternVL, use `<image>` in raw text, but tokenization will be remapped to `<IMG_CONTEXT>` automatically in `dataset_helpers.py`.

### Step 2) Create dataset YAML
- Example: `examples/multimodal/internvl3_5_1b/pretrain_dataset.yaml`
- Point to correct shards / cache directories.

### Step 3) Set environment variables
- `WORKSPACE`, `TOKENIZER_MODEL`, `LOAD_NAME` etc.
- Ensure `IMAGE_TAG_TYPE=internvl` (default in script).

### Step 4) Convert checkpoint
- Run the HF -> MCore conversion once (see Section 3.1)

### Step 5) Launch training
- Run `pretraining_internvl3_5_1b.sh`
- If mixed text+image training, ensure data has correct image tags and `num_tiles` is valid.

---

## 5) Troubleshooting

**Error:**
```
RuntimeError: split_with_sizes expects split_sizes to sum exactly to ...
```

**Cause:**
- Image tokens in data do not match `image_token_index` in model.
- Typically `<image>` used in data but model expects `<IMG_CONTEXT>`.

**Fix:**
- Ensure the InternVL remap in `dataset_helpers.py` is present.
- Rebuild / restart training.

---

## 6) Notes
- This is a **fork-only workflow**; no upstream PRs required.
- Keep `pr_patches/` if you want to reapply the 3 commits on another machine.

# InternVL3_5-1B (TP=1) 多模态预训练入口

本目录用于把 **InternVL3_5-1B** 作为基座模型接入 Megatron-LM 的多模态训练流程，
并固定 **tensor parallel = 1**。

> 数据集可以直接复用你已准备好的 LLaVA-Pretrain（wds + energon）。

---

## 0. 目录约定（示例）

- 模型（HF 格式）：`/path/to/InternVL3_5-1B-HF`
- 转换后 mcore：`${WORKSPACE}/internvl3_5_1b_mcore`
- 训练输出：`${WORKSPACE}/output/...`
- 预训练数据：`examples/multimodal/internvl3_5_1b/pretrain_dataset.yaml`

---

## 1. 读取模型配置（可选）

```bash
python examples/multimodal/internvl3_5_1b/probe_config.py \
  --model-dir /path/to/InternVL3_5-1B-HF
```

关键点（已确认）：
- 文本：hidden=1024, layers=28, heads=16, kv_heads=8, head_dim=128
- 视觉：image=448, patch=14, hidden=1024, layers=24, heads=16
- `downsample_ratio=0.5` -> 需要 `--pixel-shuffle`
- tokenizer：走 HF tokenizer（`TOKENIZER_MODEL` 指向 HF 目录即可）

---

## 2. 转换脚本（HF -> mcore）

脚本：`convert_internvl3_5_1b_to_mcore.py`

```bash
python examples/multimodal/internvl3_5_1b/convert_internvl3_5_1b_to_mcore.py \
  --model-dir /path/to/InternVL3_5-1B-HF \
  --output-dir ${WORKSPACE}/internvl3_5_1b_mcore \
  --tensor-parallel-size 1
```

输出结构示例：
```
${WORKSPACE}/internvl3_5_1b_mcore/
  latest_checkpointed_iteration.txt
  iter_0000001/
    mp_rank_00/model_optim_rng.pt
```

---

## 3. 预训练脚本（TP=1）

脚本：`pretraining_internvl3_5_1b.sh`

需要设置环境变量：
- `WORKSPACE`：输出目录
- `LOAD_NAME`：转换后 mcore 目录名（在 WORKSPACE 下）
- `TOKENIZER_MODEL`：HF tokenizer 目录路径（包含 tokenizer.json）

可选（默认已设好）：
- `TOKENIZER_PROMPT_FORMAT`：默认 `chatml`
- `LANGUAGE_MODEL_TYPE`：默认 `internvl3_5_1b`

示例：

```bash
export WORKSPACE=/path/to/workspace
export LOAD_NAME=internvl3_5_1b_mcore
export TOKENIZER_MODEL=/path/to/InternVL3_5-1B-HF

examples/multimodal/internvl3_5_1b/pretraining_internvl3_5_1b.sh
```

脚本要点：
- 当前转换脚本按 **local transformer impl** 命名参数，训练时保持 `--transformer-impl local`（不要加 `--use-te`）
- `--pixel-shuffle` 已开启（对应 downsample_ratio=0.5）
- 视觉模型类型：`internvit300M`
- LLM 类型：`internvl3_5_1b`
- `--image-tag-type internvl`，prompt 格式 `chatml`

---

## 4. 转换一致性 smoke test（模板）

建议在训练前跑一次最小 smoke test：同一张图 + 同一条 prompt，
分别用 **HF** 与 **mcore** 前向输出 logits，对比相似度。

模板参考：`examples/multimodal/multimodal_pretrain_internvl.md`

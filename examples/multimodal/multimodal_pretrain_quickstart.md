# Megatron-LM 多模态预训练：最小可跑通流程（Mistral + CLIP）

本教程用于**验证端到端流程能跑通**，完全基于 `examples/multimodal` 现有脚本。跑通后再切换到 InternVL。

---

## 0. 软硬件前置条件

- 至少 8 张 GPU（脚本默认 `torchrun --nproc_per_node 8`，TP=4）。
- 磁盘空间：LLaVA-Pretrain 数据集仅图片约 79GB。
- 已安装 Megatron-LM 依赖（推荐 Docker）。

---

## 1. 环境准备（推荐 Docker）

```bash
cd /Users/jingruyang/Desktop/research_projects/code_upload/wecar_pretrain/Megatron-LM/examples/multimodal
docker build -t megatron-multimodal -f Dockerfile .
```

---

## 2. 准备语言模型（Mistral-7B-Instruct-v0.3）

按仓库文档 `docs/llama_mistral.md` 中 Mistral 部分，将 HuggingFace 权重转换为 Megatron core 格式。示例命令模板如下（按实际路径填写）：

```bash
cd /Users/jingruyang/Desktop/research_projects/code_upload/wecar_pretrain/Megatron-LM

python tools/checkpoint/convert.py \
  --model-type GPT \
  --loader llama_mistral \
  --checkpoint-type hf \
  --saver core \
  --target-tensor-parallel-size 4 \
  --load-dir /path/to/mistral_hf_checkpoint \
  --save-dir /path/to/mistral_mcore_tp4 \
  --tokenizer-model /path/to/mistral_tokenizer.model \
  --bf16
```

---

## 3. 准备视觉模型（CLIP ViT-L/14@336px）

用仓库脚本转换为 Megatron core 结构：

```bash
cd /Users/jingruyang/Desktop/research_projects/code_upload/wecar_pretrain/Megatron-LM

python examples/multimodal/model_converter/clip_converter.py \
  --download-root /path/to/clip_download \
  --output /path/to/clip_mcore_tp4 \
  --tensor-parallel-size 4 \
  --use-te
```

---

## 4. 合并 LM + Vision checkpoint

```bash
cd /Users/jingruyang/Desktop/research_projects/code_upload/wecar_pretrain/Megatron-LM

examples/multimodal/combine_lm_vision_checkpoints.sh \
  /path/to/mistral_mcore_tp4 \
  /path/to/clip_mcore_tp4 \
  /path/to/llava_combined/checkpoints
```

---

## 5. 获取 LLaVA-Pretrain（ModelScope）

数据集链接（按你的要求使用 ModelScope）：

```
https://modelscope.cn/datasets/AI-ModelScope/LLaVA-Pretrain
```

下载后确保目录结构包含：
- `images.zip`
- `blip_laion_cc_sbu_558k.json`

解压：

```bash
cd /path/to/LLaVA-Pretrain
unzip images.zip
```

---

## 6. 转换为 WebDataset

编辑 `examples/multimodal/convert_llava_pretrain_to_wds.py`：

- 将 `llava_pretrain_dir = '<path_to_LLaVA-Pretrain>'` 改成真实路径

运行：

```bash
cd /Users/jingruyang/Desktop/research_projects/code_upload/wecar_pretrain/Megatron-LM
python examples/multimodal/convert_llava_pretrain_to_wds.py
```

---

## 7. 转换为 Megatron-Energon 格式

```bash
cd /path/to/LLaVA-Pretrain/wds
energon prepare ./
```

交互式参数选择：
```
train/val/test split: 9,1,0
create dataset.yaml: Y
class: 10 (VQAWebdataset)
simple field_map: Y
image field: jpg
context field: json[0][value]
answers field: json[1][value]
answer_weights: <留空>
```

---

## 8. 更新预训练数据配置

修改 `examples/multimodal/pretrain_dataset.yaml`：

- 将 train/val 的 `path` 指向你转换后的 `LLaVA-Pretrain/wds` 路径

---

## 9. 启动训练（最小跑通）

设置环境变量并启动：

```bash
export WORKSPACE=/path/to/workspace
export LOAD_NAME=llava_combined

cd /Users/jingruyang/Desktop/research_projects/code_upload/wecar_pretrain/Megatron-LM
examples/multimodal/pretrain_mistral_clip.sh
```

**建议做最小 smoke test：**

- 在 `examples/multimodal/pretrain_mistral_clip.sh` 里把 `--train-iters` 改成 10~50
- 或把 `--exit-duration-in-mins` 改成更小值

这样可以快速验证：
- dataloader 是否正常
- checkpoint 是否正确加载
- 前向/反向训练流程是否跑通

---

## 10. 输出与日志

输出目录：

```
${WORKSPACE}/output/mcore-llava-mistral-7b-instruct-clip336-pretraining/checkpoints
${WORKSPACE}/output/mcore-llava-mistral-7b-instruct-clip336-pretraining/logs
${WORKSPACE}/output/mcore-llava-mistral-7b-instruct-clip336-pretraining/tensorboard
```

---

## 11. GPU 少于 8 的调整

如果 GPU < 8：

- 修改 `examples/multimodal/pretrain_mistral_clip.sh`：
  - `torchrun --nproc_per_node`
  - `--tensor-model-parallel-size`
- 并重新按相同 TP 转换 Mistral/CLIP checkpoint


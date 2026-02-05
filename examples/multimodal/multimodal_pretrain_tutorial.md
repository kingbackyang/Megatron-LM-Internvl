# Megatron-LM 多模态预训练：最小可跑通流程（保留 InternVL 入口）

本教程目标：**先验证端到端流程能跑通**，采用仓库内 `examples/multimodal` 的 **Mistral + CLIP** 示例做“快速验证”；同时保留 **InternVL3_5-1B** 作为后续替换基座模型的入口。

> 说明：`examples/multimodal` 本身就是一套端到端多模态示例（从数据准备到训练/评测）。citeturn13search1turn13search0

---

## 0. 资源链接（按你的要求保留）

**InternVL3_5-1B（ModelScope）**
```
https://www.modelscope.cn/models/OpenGVLab/InternVL3_5-1B
```

**LLaVA-Pretrain（ModelScope）**
```
https://modelscope.cn/datasets/AI-ModelScope/LLaVA-Pretrain
```

---

## 1. 验证流程能跑通（基于 Mistral + CLIP 原示例）

> 这部分以仓库原有示例为主，先确保训练脚本能正常起跑。确认流程无误后，再切换到 InternVL。

### 1.1 语言模型：Mistral 转 Megatron

Megatron 支持从 HuggingFace 格式转换 Llama/Mistral 类模型的 checkpoint，使用 `tools/checkpoint/convert.py` 并设置 `--loader llama_mistral` 与 `--checkpoint-type hf`。citeturn14view0

下面给出**通用模板**（参数按你机器与模型实际路径填写）：

```bash
cd /Users/jingruyang/Desktop/research_projects/code_upload/wecar_pretrain/Megatron-LM

python tools/checkpoint/convert.py \
  --model-type GPT \
  --loader llama_mistral \
  --checkpoint-type hf \
  --saver core \
  --target-tensor-parallel-size <TP> \
  --load-dir <HF_FORMAT_DIR> \
  --save-dir <MEGATRON_FORMAT_DIR> \
  --tokenizer-model <TOKENIZER_MODEL> \
  --bf16
```

> 具体 Mistral-7B 的参数组合与示例命令，请直接参考本仓库 `docs/llama_mistral.md` 的 Mistral 部分（本地文件）。

### 1.2 视觉模型：CLIP 转 Megatron

使用仓库内脚本 `examples/multimodal/model_converter/clip_converter.py` 按提示转换。建议先运行 `--help` 查看参数说明：

```bash
python examples/multimodal/model_converter/clip_converter.py --help
```

### 1.3 合并 LM + Vision checkpoint

使用仓库脚本 `examples/multimodal/combine_lm_vision_checkpoints.sh` 合并语言模型与视觉模型的 Megatron checkpoint，得到统一的多模态初始 checkpoint。

### 1.4 数据准备（LLaVA-Pretrain）

原示例步骤包括：

1) 获取 LLaVA-Pretrain 数据并解压图片
2) 运行 `convert_llava_pretrain_to_wds.py` 转换为 WebDataset
3) 运行 `energon` 命令生成 Energon 元数据，并按交互式提示输入以下字段：

- split：`9,1,0`
- class：`VQAWebdataset`
- field map：`image=jpg`、`context=json[0][value]`、`answers=json[1][value]`

以上步骤与交互选项，均来自原示例说明。citeturn13search7

> 注意：你现在使用的是 ModelScope 数据集链接（上面已给出），只要下载后的目录结构符合脚本要求即可复用这套流程。

### 1.5 更新数据配置

修改 `examples/multimodal/pretrain_dataset.yaml`：
- 将 train/val 的 `path` 指向你转换后的 `wds` 目录。

### 1.6 启动训练（快速验证）

使用 `examples/multimodal/pretrain_mistral_clip.sh` 直接启动即可。为了快速验证流程能跑，你可以做最小改动：

- 将 `--train-iters` 改成更小的值（比如 10~50）
- 或缩短 `--exit-duration-in-mins`

这样能在几分钟内确认：
- dataloader 是否工作
- checkpoint 是否正确加载
- 训练是否能前向/反向

---

## 2. InternVL 保留入口（后续替换基座模型）

你已经指定要用 **InternVL3_5-1B** 作为基础模型。由于当前 `examples/multimodal` 默认是 Mistral + CLIP 流程，**InternVL 需要额外适配**：

- 将 InternVL 权重转换到 Megatron core 格式
- 对齐语言模型与视觉模型权重命名（`language_model.*` / `vision_model.*`）
- 调整训练脚本的 `--language-model-type`、tokenizer 等参数

如果你愿意，我可以继续帮你：

1) 写 InternVL -> Megatron core 的转换脚本
2) 基于你的 GPU 数量与路径生成一版可直接运行的训练脚本

---

如需我把上述步骤“路径化 + 最小跑通参数化”，告诉我：
- GPU 数量
- 期望的模型/数据存放路径
- 是否要把 `train-iters` 调到极小做 smoke test

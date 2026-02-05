# Megatron-LM 多模态预训练：InternVL3_5-1B 替换基座（可运行版本）

本文件用于保留 **InternVL3_5-1B** 的接入入口与替换要点（含可执行脚本）。

**模型与数据集链接（按你的要求）**

```
https://www.modelscope.cn/models/OpenGVLab/InternVL3_5-1B
https://modelscope.cn/datasets/AI-ModelScope/LLaVA-Pretrain
```

---

## 1. 背景说明

`examples/multimodal` 的原始示例是 **Mistral + CLIP** 结构（语言模型 + 视觉编码器）。
当前已补齐 **InternVL3_5-1B** 的转换与训练入口，集中放在：

```
examples/multimodal/internvl3_5_1b
```

---

## 2. 推荐替换路径（高层步骤）

1. **下载 InternVL3_5-1B 权重**（ModelScope 上述链接）
2. **转换成 Megatron core**
   - 脚本：`examples/multimodal/internvl3_5_1b/convert_internvl3_5_1b_to_mcore.py`
3. **Smoke test（强烈建议）**
   - 同一张图 + 同一条 prompt，对比 HF 与 mcore logits
4. **用 TP=1 预训练脚本起跑**
   - 脚本：`examples/multimodal/internvl3_5_1b/pretraining_internvl3_5_1b.sh`

---

## 3. 关键配置已确认

- **文本**：hidden=1024, layers=28, heads=16, kv_heads=8, head_dim=128, ffn=3072
- **视觉**：image=448, patch=14, hidden=1024, layers=24, heads=16
- **downsample_ratio=0.5** -> 训练脚本中启用 `--pixel-shuffle`，将 32x32 patch token 下采样到 16x16（256 tokens）
- **tokenizer**：HF tokenizer，prompt 格式 `chatml`

---

## 4. 转换一致性 smoke test 模板（可直接套用）

> 目标：同一张图 + 同一条 prompt，在 **原始权重** 与 **转换后 Megatron 权重** 上跑一次前向，比较 logits（或生成结果）。

### 4.1 HF / 原始权重侧（保存 logits）

```python
# smoke_test_hf.py
import argparse
import numpy as np
import torch

# TODO: 用 InternVL 官方或 HF 的加载方式替换这里
# from transformers import AutoModelForCausalLM, AutoProcessor

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(1)

    # TODO: 替换为 InternVL 推荐的 processor / tokenizer / image preprocess
    # processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    # model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, trust_remote_code=True).eval().cuda()
    #
    # inputs = processor(images=..., text=args.prompt, return_tensors="pt").to("cuda")
    # with torch.no_grad():
    #     out = model(**inputs)
    # logits = out.logits[:, -1, :].float().cpu().numpy()

    # 占位：请用真实 logits 替换
    logits = np.zeros((1, 10), dtype=np.float32)
    np.save(args.out, logits)

if __name__ == "__main__":
    main()
```

### 4.2 Megatron 侧（保存 logits）

> 下面是 **模板骨架**，你需要在 Megatron 侧写一个最小前向脚本，加载转换后的 checkpoint，并在同一输入上导出 logits。

```python
# smoke_test_megatron.py
import argparse
import numpy as np
import torch

# TODO: 按 Megatron 的初始化流程加载模型与 tokenizer
# 参考 examples/multimodal/train.py 或 run_text_generation.py 的模型构建与 checkpoint 加载部分

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)  # Megatron core checkpoint dir
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(1)

    # TODO:
    # 1) 初始化 Megatron
    # 2) 构建 multimodal 模型
    # 3) load_checkpoint(args.ckpt)
    # 4) 走一遍 forward 得到 logits
    # logits = ...

    logits = np.zeros((1, 10), dtype=np.float32)
    np.save(args.out, logits)

if __name__ == "__main__":
    main()
```

### 4.3 对比脚本（logits 相似度）

```python
# compare_logits.py
import argparse
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--megatron", required=True)
    args = ap.parse_args()

    a = np.load(args.hf).reshape(-1)
    b = np.load(args.megatron).reshape(-1)

    max_abs = np.max(np.abs(a - b))
    cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)

    print(f"max_abs_diff: {max_abs:.6f}")
    print(f"cosine_similarity: {cos:.6f}")

if __name__ == "__main__":
    main()
```

### 4.4 最小执行流程（示例）

```bash
# HF / 原始权重
python smoke_test_hf.py \
  --model /path/to/internvl_hf \
  --image /path/to/test.jpg \
  --prompt "Describe the image in one sentence." \
  --out /tmp/hf_logits.npy

# Megatron / 转换后权重
python smoke_test_megatron.py \
  --ckpt /path/to/internvl_megatron_ckpt \
  --image /path/to/test.jpg \
  --prompt "Describe the image in one sentence." \
  --out /tmp/mega_logits.npy

# 对比
python compare_logits.py --hf /tmp/hf_logits.npy --megatron /tmp/mega_logits.npy
```

> 如果你暂时不方便导出 logits，可以退一步做 **“生成一致性”**：用同样输入，分别输出生成文本，人工比对（或计算一致率）。但 logits 对比更稳。

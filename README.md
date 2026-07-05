# T5 RACE Distractor Generation

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-red.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.45.2-yellow.svg)](https://huggingface.co/docs/transformers)

基于 **T5-small** 在 [RACE](https://huggingface.co/datasets/race) 阅读理解数据集上微调，自动生成选择题的**干扰项（Distractors）**。

## 项目简介

阅读理解选择题通常包含 1 个正确答案和多个干扰项。本项目将干扰项生成建模为 **Seq2Seq** 任务：

- **输入**：文章 + 问题 + 正确答案
- **输出**：其余错误选项（干扰项）

示例输入格式：

```text
generate distractors for question: What ... context: [article] correct: B
```

示例输出格式：

```text
option A, option C, option D
```

## 项目结构

```text
.
├── train_t5_distractor.py   # 完整训练脚本（推荐）
├── T5-small.py              # 早期实验脚本（训练草稿版）
├── requirements.txt         # Python 依赖
├── install_pytorch_cn.ps1   # Windows 国内镜像安装 PyTorch（可选）
└── docs/
    └── t5-tokenizer-notes.md  # T5 Tokenizer 学习笔记
```

| 文件 | 说明 |
|------|------|
| `train_t5_distractor.py` | 加载数据 → 微调 → 保存模型 → 推理演示 |
| `T5-small.py` | 环境验证 + 训练流程草稿，不保存模型 |

## 环境要求

- Python 3.10+
- CUDA 11.8+（推荐，GPU 训练）
- 约 6GB 显存（`batch_size=4`，T5-small）

## 安装

### 1. 克隆仓库

```bash
git clone https://github.com/<your-username>/distractor-generation.git
cd distractor-generation
```

### 2. 创建环境并安装依赖

```bash
conda create -n nlp_env python=3.10 -y
conda activate nlp_env
pip install -r requirements.txt
```

**GPU 版 PyTorch（CUDA 11.8）**：

```bash
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu118
```

国内用户可使用阿里云镜像，详见 `install_pytorch_cn.ps1`。

### 3. Hugging Face 镜像（可选）

若下载模型或数据集较慢：

```bash
# Linux / macOS
export HF_ENDPOINT=https://hf-mirror.com

# Windows PowerShell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

## 快速开始

### 运行完整训练流程

```bash
python train_t5_distractor.py
```

脚本将依次完成：

1. 检查 CUDA 并加载 `t5-small`
2. 快速测试 T5 原始翻译能力
3. 加载 RACE-high 数据集并预处理
4. 微调模型（默认 500 训练样本 / 100 验证样本）
5. 保存模型到 `./t5-distractor-race-final`
6. 在验证集样本上生成干扰项并对比真实标签

### 训练参数概览

| 参数 | 默认值 |
|------|--------|
| 基础模型 | `t5-small` |
| 数据集 | RACE-high |
| 训练样本 | 500（可改为全量） |
| 验证样本 | 100 |
| Epochs | 3 |
| Batch size | 4 |
| Learning rate | 3e-4 |
| 评估指标 | ROUGE |

## 数据预处理逻辑

对每条 RACE 样本：

1. 从 `options` 中移除 `answer`（正确答案）
2. 剩余选项拼接为训练标签
3. 构造 T5 指令式输入

```python
input  = f"generate distractors for question: {q} context: {c} correct: {a}"
target = ", ".join([opt for opt in options if opt != answer])
```

## 推理示例

训练完成后，可使用 `generate_distractors()` 函数：

```python
from transformers import T5Tokenizer, T5ForConditionalGeneration

tokenizer = T5Tokenizer.from_pretrained("./t5-distractor-race-final")
model = T5ForConditionalGeneration.from_pretrained("./t5-distractor-race-final")

input_text = "generate distractors for question: ... context: ... correct: ..."
inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=512)
outputs = model.generate(**inputs, max_new_tokens=128, num_beams=5)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## 输出目录

| 路径 | 内容 |
|------|------|
| `./t5-distractor-race/` | 训练过程中的 checkpoint |
| `./t5-distractor-race-final/` | 最终保存的模型与 tokenizer |
| `./logs/` | 训练日志 |

> 以上目录已在 `.gitignore` 中排除，不会上传到 GitHub。

## 参考资料

- [T5: Text-to-Text Transfer Transformer](https://arxiv.org/abs/1910.10683)
- [RACE: Large-scale ReAding Comprehension Dataset](https://arxiv.org/abs/1704.04341)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Hugging Face Datasets - RACE](https://huggingface.co/datasets/race)

## License

本项目代码仅供学习与研究使用。使用的预训练模型与数据集请遵循其各自的开源协议。

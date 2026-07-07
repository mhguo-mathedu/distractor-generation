#!/usr/bin/env python3
"""下载模型与数据集，验证环境（不训练）。适配无卡模式低内存。"""

import argparse
import importlib.util
import os
import subprocess
import sys

REQUIRED = [
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "evaluate",
    "rouge_score",
    "sentencepiece",
    "numpy",
    "huggingface_hub",
]


def check_imports():
    """只检查包是否已安装，不 import 重型库，避免无卡模式 OOM。"""
    print("=" * 50)
    print("1. 检查 Python 依赖")
    print("=" * 50)
    missing = []
    for pkg in REQUIRED:
        if importlib.util.find_spec(pkg) is None:
            print(f"  ✗ {pkg:20s} 未安装")
            missing.append(pkg)
            continue
        try:
            from importlib.metadata import version

            ver = version(pkg)
        except Exception:
            ver = "ok"
        print(f"  ✓ {pkg:20s} {ver}")
    if missing:
        print(f"\n缺少依赖，请运行：")
        print(f"  pip install {' '.join(missing)}")
        sys.exit(1)
    print()


def check_cuda():
    """在独立子进程中检查 CUDA，避免与后续步骤共用内存。"""
    print("=" * 50)
    print("2. 检查 GPU / CUDA")
    print("=" * 50)
    code = """
import torch
print(f"  PyTorch:  {torch.__version__}")
print(f"  CUDA:     {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  GPU:      {torch.cuda.get_device_name(0)}")
    mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"  显存:     {mem:.1f} GB")
else:
    print("  ⚠ CUDA 不可用（无卡模式下正常，切 GPU 后再训练）")
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    print()


def download_model(cache_dir="./models"):
    print("=" * 50)
    print("3. 下载 T5-small 模型与分词器")
    print("=" * 50)
    os.makedirs(cache_dir, exist_ok=True)
    model_name = "t5-small"
    print(f"  模型: {model_name}")
    print(f"  缓存: {os.path.abspath(cache_dir)}")
    code = f"""
from huggingface_hub import snapshot_download
path = snapshot_download(repo_id="{model_name}", cache_dir="{cache_dir}")
print(f"  ✓ 已下载到: {{path}}")
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    print()


def download_dataset(cache_dir="./data"):
    print("=" * 50)
    print("4. 下载 RACE 数据集 (high)")
    print("=" * 50)
    os.makedirs(cache_dir, exist_ok=True)
    print(f"  缓存: {os.path.abspath(cache_dir)}")
    code = f"""
from datasets import load_dataset
dataset = load_dataset("race", "high", cache_dir="{cache_dir}")
for split in dataset:
    print(f"  ✓ {{split:12s}} {{len(dataset[split]):,}} 条")
print(f"  示例字段: {{list(dataset['train'][0].keys())}}")
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    print()


STEPS = {
    "deps": check_imports,
    "cuda": check_cuda,
    "model": download_model,
    "data": download_dataset,
}


def main():
    parser = argparse.ArgumentParser(description="环境准备（不训练）")
    parser.add_argument(
        "--step",
        choices=["all", *STEPS.keys()],
        default="all",
        help="分步执行，无卡模式内存不足时可逐步运行",
    )
    args = parser.parse_args()

    if not os.environ.get("HF_ENDPOINT"):
        print("提示: 建议先设置镜像加速下载")
        print("  export HF_ENDPOINT=https://hf-mirror.com\n")

    if args.step == "all":
        for name, fn in STEPS.items():
            fn()
    else:
        STEPS[args.step]()

    print("=" * 50)
    print("本步骤完成！")
    if args.step == "all":
        print("环境就绪！模型和数据集已下载完毕。")
        print("后续训练: python3 train_t5_distractor.py")
    else:
        print("继续下一步，例如: python3 setup_env.py --step model")
    print("=" * 50)


if __name__ == "__main__":
    main()

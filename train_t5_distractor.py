#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
T5 微调脚本：在 RACE 数据集上生成阅读理解干扰项(Distractors)
原为 Jupyter Notebook, 已转换为纯 Python 脚本。

使用前请安装依赖：
    pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu118
    pip install transformers==4.45.2 datasets accelerate evaluate rouge_score
"""

import os
import subprocess
import sys

import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
import evaluate

# -------------------- 可选：自动安装依赖（如果不想手动安装可取消注释）--------------------
# def install(package):
#     subprocess.check_call([sys.executable, "-m", "pip", "install", package])
#
# # 注意：PyTorch 需要指定 index-url，这里只做示例，建议手动安装
# install("transformers==4.45.2")
# install("datasets")
# install("accelerate")
# install("evaluate")
# install("rouge_score")
# ---------------------------------------------------------------------------------

def preprocess_function(examples, tokenizer):
    """
    将 RACE 样本转换成 T5 的输入格式
    """
    questions = examples["question"]
    articles = examples["article"]
    answers = examples["answer"]
    all_options = examples["options"]

    inputs = [
        f"generate distractors for question: {q} context: {c} correct: {a}"
        for q, c, a in zip(questions, articles, answers)
    ]

    targets = []
    for opts, ans in zip(all_options, answers):
        distractor_list = [opt for opt in opts if opt != ans]
        targets.append(', '.join(distractor_list))

    model_inputs = tokenizer(inputs, max_length=512, truncation=True, padding="max_length")
    labels = tokenizer(targets, max_length=128, truncation=True, padding="max_length")
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

def compute_metrics(eval_pred, tokenizer, rouge):
    """
    计算 ROUGE 分数
    """
    predictions, labels = eval_pred
    vocab_size = tokenizer.vocab_size
    predictions = np.clip(predictions, 0, vocab_size - 1)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # ROUGE 要求每个样本的预测/参考之间用换行符分隔（因为每个干扰项可以视为一行）
    decoded_preds = ["\n".join(pred.split(", ")) for pred in decoded_preds]
    decoded_labels = ["\n".join(label.split(", ")) for label in decoded_labels]

    result = rouge.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
    return {k: v * 100 for k, v in result.items()}

def generate_distractors(model, tokenizer, question, context, correct_answer, device):
    """
    使用训练好的模型生成干扰项
    """
    input_text = f"generate distractors for question: {question} context: {context} correct: {correct_answer}"
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=512).to(device)
    outputs = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=128,
        num_beams=5,
        early_stopping=True,
        no_repeat_ngram_size=2,
    )
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    distractors = [d.strip() for d in decoded.split(",")]
    return distractors

def main():
    # 检查 CUDA
    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 加载模型和分词器
    print("Loading T5-small...")
    tokenizer = T5Tokenizer.from_pretrained("t5-small")
    model = T5ForConditionalGeneration.from_pretrained("t5-small")
    model.to(device)

    # 快速测试原始 T5 翻译能力
    input_text = "translate English to French: Hello, how are you?"
    inputs = tokenizer(input_text, return_tensors="pt").to(device)
    outputs = model.generate(**inputs)
    print("Original T5 translation:", tokenizer.decode(outputs[0], skip_special_tokens=True))

    # 1. 加载 RACE 数据集（high 难度）
    print("Loading RACE dataset...")
    dataset = load_dataset("race", "high")
    print("Sample data:", dataset["train"][0])

    # 2. 预处理数据集（为快速测试，只取前 500 训练样本和 100 验证样本）
    print("Preprocessing data...")
    tokenized_train = dataset["train"].select(range(500)).map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=dataset["train"].column_names,
    )
    tokenized_val = dataset["validation"].select(range(100)).map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=dataset["validation"].column_names,
    )
    print("Preprocessing done.")

    # 3. 设置训练参数
    training_args = Seq2SeqTrainingArguments(
        output_dir="./t5-distractor-race",
        evaluation_strategy="steps",
        eval_steps=100,
        learning_rate=3e-4,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        num_train_epochs=3,
        weight_decay=0.01,
        predict_with_generate=True,
        generation_max_length=128,
        logging_dir="./logs",
        logging_steps=20,
        save_total_limit=2,
        fp16=True if device == "cuda" else False,   # 仅在 CUDA 上启用 fp16
        report_to="none",      # 禁用 wandb 等日志工具
    )

    # 加载 ROUGE 指标
    rouge = evaluate.load("rouge")

    # 定义 metrics 包装函数
    def metrics_wrapper(eval_pred):
        return compute_metrics(eval_pred, tokenizer, rouge)

    # 4. 创建 Trainer 并开始训练
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        compute_metrics=metrics_wrapper,
    )

    print("Starting training...")
    trainer.train()

    # 5. 保存模型（注意：普通 py 脚本无 Google Drive 挂载，默认保存到本地目录）
    output_dir = "./t5-distractor-race-final"
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")

    # 如果想保存到 Google Drive（仅限 Colab），请取消下面注释并适当修改路径
    # from google.colab import drive
    # drive.mount('/content/drive')
    # model.save_pretrained("/content/drive/MyDrive/t5-distractor-race-final")
    # tokenizer.save_pretrained("/content/drive/MyDrive/t5-distractor-race-final")

    # 6. 从验证集中取一个样本测试生成效果
    print("\n" + "="*50)
    print("Testing on a validation example...")
    sample = dataset["validation"][0]
    question = sample["question"]
    context = sample["article"]
    correct = sample["answer"]

    print("Question:", question)
    print("Context (first 200 chars):", context[:200], "...")
    print("Correct answer:", correct)
    print("-"*50)
    print("Generated distractors:")
    gen_distractors = generate_distractors(model, tokenizer, question, context, correct, device)
    for i, d in enumerate(gen_distractors, 1):
        print(f"{i}. {d}")
    print("Real distractors (from RACE):")
    real_idx = 1
    for opt in sample["options"]:
        if opt != correct:
            print(f"{real_idx}. {opt}")
            real_idx += 1

if __name__ == "__main__":
    main()
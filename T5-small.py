from transformers import T5Tokenizer, T5ForConditionalGeneration
from datasets import load_dataset
import torch
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer
import evaluate
import numpy as np

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

tokenizer = T5Tokenizer.from_pretrained("t5-small")
model = T5ForConditionalGeneration.from_pretrained("t5-small")

input_text = "translate English to French: Hello, how are you?"
inputs = tokenizer(input_text, return_tensors="pt")
outputs = model.generate(**inputs)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

# 1. 加载 RACE 数据集（high 难度版本）
#   from datasets import load_dataset
dataset = load_dataset("race", "high")

# 2. 检查数据结构，可以看到字段包括 'question', 'article', 'answer', 'options'
print(dataset["train"][0])

# 3. 定义预处理函数，将原始 RACE 数据适配成 T5 格式
def preprocess_function(examples):
    questions = examples["question"]
    articles = examples["article"]
    answers = examples["answer"]
    all_options = examples["options"]

    # 输入格式：清晰的指令，告知模型任务
    inputs = [
        f"generate distractors for question: {q} context: {c} correct: {a}"
        for q, c, a in zip(questions, articles, answers)
    ]

    # 输出格式：从选项中移除正确答案，剩余的作为干扰项，用逗号和空格连接
    targets = []
    for opts, ans in zip(all_options, answers):
        # 过滤掉正确答案，保留错误选项
        distractor_list = [opt for opt in opts if opt != ans]
        # 将列表转化为单个字符串，例如 "distractor1, distractor2, distractor3"
        targets.append(', '.join(distractor_list))

    # 分词（tokenization）
    model_inputs = tokenizer(inputs, max_length=512, truncation=True, padding="max_length")
    labels = tokenizer(targets, max_length=128, truncation=True, padding="max_length")
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

# 4. 对数据集应用预处理函数，并暂时移除原始列
#    为了快速测试，可以先用 .select() 选取一小部分数据。确认代码无误后，再移除 .select() 使用全量数据。
# tokenized_dataset = dataset.map(preprocess_function, batched=True, remove_columns=dataset["train"].column_names)
tokenized_train = dataset["train"].select(range(500)).map(preprocess_function, batched=True, remove_columns=dataset["train"].column_names)
tokenized_val = dataset["validation"].select(range(100)).map(preprocess_function, batched=True, remove_columns=dataset["validation"].column_names)
print("数据预处理完成！")


# 加载评估指标
rouge = evaluate.load("rouge")

def compute_metrics(eval_pred):
    predictions, labels = eval_pred

    # 获取词汇表大小
    vocab_size = tokenizer.vocab_size

    # 将超出词汇表范围的 token ID 裁剪到有效范围内（替换为 pad_token_id）
    predictions = np.clip(predictions, 0, vocab_size - 1)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # ROUGE 要求每个样本的预测/参考之间用换行符分隔
    decoded_preds = ["\n".join(pred.split(", ")) for pred in decoded_preds]
    decoded_labels = ["\n".join(label.split(", ")) for label in decoded_labels]

    result = rouge.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
    return {k: v * 100 for k, v in result.items()}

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
    fp16=True,
    report_to="none",          # 关键：禁用 wandb
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

trainer.train()
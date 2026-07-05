# T5 Tokenizer 处理流程笔记

下面以 `input_text = "translate English to French: Hello, how are you?"` 为例，具体、分步地解释它在 `T5Tokenizer` 内部的变化过程及最终输出格式。

---

## 一、Tokenizer 内部的逐步处理

### 第 1 步：标准化（Normalization）
T5 Tokenizer 基于 **SentencePiece**，会执行一些统一化操作（例如将英文标点、空格统一处理，但 T5 不会自动转小写，它会保留大小写和原始格式）。

### 第 2 步：预分词（Pre-tokenization）
按空格和标点大致切分，但并不是最终 token。这一步骤主要是为 SentencePiece 子词分词做准备。

### 第 3 步：SentencePiece 子词分词（Subword Tokenization）
T5 使用 **Unigram 语言模型** 的子词分词算法。  
它会将较长的单词或未知词拆分为更小的、常见的子词单元。

具体到你的句子，实际发生的切分类似（为了便于理解，近似展示真实行为）：

```text
原始文本：
"translate English to French: Hello, how are you?"

经过 SentencePiece 后得到的 token 序列（字符串形式）：
["▁translate", "▁English", "▁to", "▁French", ":", "▁Hello", ",", "▁how", "▁are", "▁you", "?"]
```

> `▁` 是一个特殊字符，表示**单词之间的空格**，这样可以区分词边界，也允许还原时正确添加空格。

### 第 4 步：映射为 Token ID
每个子词 token 在 T5 的词表（vocab）中都有一个固定的整数 ID。  
T5-small 的词表大小约为 **32100**。

### 第 5 步：生成 Attention Mask
`attention_mask` 是与 `input_ids` 等长的 0/1 序列，1 表示真实 token，0 表示填充（padding）的位置。

### 第 6 步：转换为 PyTorch 张量
由于指定了 `return_tensors="pt"`，tokenizer 会将 Python 列表转换为 PyTorch 张量，并添加 batch 维度。

---

## 二、最终输出格式

`inputs` 是一个**字典**，包含 `input_ids` 和 `attention_mask` 两个 key，形状均为 `(batch_size, sequence_length)`。

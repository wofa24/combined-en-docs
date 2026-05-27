# 07-transformers-deep-dive/01-why-transformers

# 为什么是Transformer——RNN的问题

> RNN逐个处理词元。Transformer一次处理所有词元。这一个架构上的赌注改变了2017年以后深度学习中每一个扩展曲线。

**类型：** 学习
**语言：** Python
**前置知识：** 阶段3（深度学习核心），阶段5·09（序列到序列），阶段5·10（注意力机制）
**时间：** ~45分钟

## 问题背景

2017年之前，全球每一个最先进的序列模型——语言、翻译、语音——都是循环神经网络。LSTM和GRU统治了翻译基准测试长达五年之久。它们是唯一可用的工具。

它们有三个致命弱点。顺序计算意味着你无法沿着时间轴并行化：词元`t+1`需要来自词元`t`的隐藏状态。一个1,024词元的序列意味着在一个每周期可执行1,000,000次浮点运算的GPU上需要1,024个串行步骤。在专为并行设计的硬件上，训练墙钟时间随序列长度线性增长。

梯度消失意味着50个词元之前的信息已经经过了50个非线性层的压缩。门控循环单元（LSTM、GRU）缓解了这种压缩但从未消除它。长距离依赖——"我去年夏天在去京都的飞机上读的那本书是……"——通常都会失败。

固定宽度的隐藏状态意味着编码器在解码器看到任何东西之前就将整个源序列压缩成一个单独的向量。无论源序列是5个词元还是500个，瓶颈的形状都一样。

2017年的论文"Attention Is All You Need"提出了一种激进的做法：完全去掉循环。让每个位置并行地关注每个其他位置。通过一个大的矩阵乘法进行训练，而不是1,024个顺序的矩阵乘法。

到2026年，这一结果主导了每一个模态。语言（GPT-5、Claude 4、Llama 4）、视觉（ViT、DINOv2、SAM 3）、音频（Whisper）、生物学（AlphaFold 3）、机器人（RT-2）。相同的模块，不同的输入。

## 核心概念

![RNN顺序计算 vs Transformer并行注意力](../assets/rnn-vs-transformer.svg)

**循环作为瓶颈。** RNN计算`h_t = f(h_{t-1}, x_t)`。每一步都依赖于前一步。你无法在`h_4`之前计算`h_5`。在现代拥有10,000多个并行核心的GPU上，对于长序列这浪费了99%的硅片。

**注意力作为广播。** Self-attention同时为每一对`(i, j)`计算`output_i = sum_j(a_ij * v_j)`。整个N×N注意力矩阵在一次批处理矩阵乘法中填充。没有任何步骤依赖于其他步骤。GPU喜欢这样。

**加速不是常数。** 它是`O(N)`串行深度和`O(1)`串行深度之间的差异。在实践中，在相同的硬件上，当N=512时，transformer每个epoch的训练速度快5–10倍，而且随着序列长度的增长，差距会进一步扩大，直到你遇到注意力的`O(N²)`内存墙（后来被Flash Attention解决了——见第12课）。

**Transformer的代价。** 注意力内存随`O(N²)`扩展。对于2K上下文，还行。对于128K上下文，你需要滑动窗口、RoPE外推、Flash Attention分块或线性注意力变体。循环在时间和内存上都是`O(N)`；transformer用时间换取内存，然后通过并行性赢回时间。

**归纳偏置的转变。** RNN假设局部性和近因性。Transformer不做任何假设——每一对都是注意力的候选者。这就是为什么transformer需要更多数据才能训练好，但一旦有了数据就能扩展得更远。Chinchilla（2022）形式化了这一点：给定足够的词元，transformer总是能在同等参数数量下击败RNN。

## 动手实践

这里没有神经网络——我们通过数值模拟核心瓶颈，让你在笔记本电脑上感受到差距。

### 第1步：测量串行深度

见`code/main.py`。我们构建两个函数。一个将序列编码为加法链（串行，像RNN）。一个将其编码为并行归约（广播，像attention）。相同的数学，不同的依赖图。

```python
def rnn_style(xs):  # RNN风格顺序计算：每个步骤依赖于上一步
    h = 0.0
    for x in xs:
        h = 0.9 * h + x  # 无法并行化：h依赖于前一个h
    return h

def attention_style(xs):  # Attention风格并行计算：所有元素独立求和
    return sum(xs) / len(xs)  # 每个x是独立的
```

我们测量两者在多达100,000个元素的序列上的时间。RNN版本是O(N)且为单CPU流水线。即使在纯Python中，attention风格的归约在长度≥1,000时就超过了它，因为Python的`sum()`是用C实现的，每一步都没有解释器开销。

### 第2步：计算理论操作

两种算法都进行N次加法。区别在于*依赖深度*：有多少操作必须在下一个操作开始之前顺序执行。RNN深度 = N。Attention深度 = 使用树归约为log(N)，或使用并行扫描为1。决定GPU时间的是深度，而不是操作数量。

### 第3步：长序列上的经验缩放

我们打印一个时序表，使O(N)的差距可视化。在2026年的Mac笔记本电脑上，1,000个元素以下的序列快得无法测量。100,000个元素的序列显示出清晰的线性缩放。将其扩展到具有12层LSTM等价物的16,384词元transformer，你就会明白为什么训练墙钟时间在2016年是一个障碍。

## 使用场景

2026年仍然选择RNN的情况：

| 场景 | 选择 |
|-----------|------|
| 流式推理，一次一个词元，恒定内存 | RNN或状态空间模型（Mamba，RWKV） |
| 非常长的序列（>1M词元），attention内存爆炸 | 线性注意力，Mamba 2，Hyena |
| 没有矩阵乘法加速器的边缘设备 | 深度可分离RNN在FLOPs/瓦特上仍有优势 |
| 其他任何情况（训练、批处理推理、上下文最多128K） | Transformer |

像Mamba这样的状态空间模型（SSM）本质上是具有结构化参数化的RNN，兼具两者优点：`O(N)`扫描内存，通过选择性扫描进行并行训练。它们恢复了transformer质量的90%，同时具有更好的长上下文扩展。在2026年，大多数前沿实验室训练混合SSM+transformer模型（例如Jamba、Samba）——循环并没有消亡，它只是一个组件。

## 交付

见`outputs/skill-architecture-picker.md`。该技能根据长度、吞吐量和训练预算约束为新的序列问题选择架构。对于超过1B词元的训练运行，它应始终拒绝推荐纯RNN而不说明权衡。

## 关键术语

| 术语 | 人们说的 | 实际含义 |
|------|-----------------|-----------------------|
| Recurrence（循环） | "RNN是顺序的" | 步骤`t`依赖于步骤`t-1`的计算，强制沿时间轴串行执行。 |
| Serial depth（串行深度） | "图有多深" | 依赖操作的最长链；即使在无限硬件上也限制了墙钟时间。 |
| Attention（注意力） | "让词元互相查看" | 加权和`sum_j a_ij v_j`，其中`a_ij`来自位置i和j之间的相似度得分。 |
| Context window（上下文窗口） | "模型能看到多少" | 注意力层可以接收作为输入的位置数量；二次内存成本在此处扩展。 |
| Inductive bias（归纳偏置） | "架构内置的假设" | 关于数据样子的先验；CNN假设平移不变性，RNN假设近因性。 |
| State-space model（状态空间模型） | "背后有代数的RNN" | 通过结构化状态空间矩阵实现并行训练的循环参数化。 |
| Quadratic bottleneck（二次瓶颈） | "为什么上下文这么贵" | 注意力内存 = 序列长度的`O(N²)`；Flash Attention隐藏了常数，而不是缩放比例。 |

## 延伸阅读

- [Vaswani et al. (2017). Attention Is All You Need](https://arxiv.org/abs/1706.03762) — 在主流NLP中终结了循环的论文。
- [Bahdanau, Cho, Bengio (2014). Neural MT by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) — attention诞生之处，附加在RNN上。
- [Hochreiter, Schmidhuber (1997). Long Short-Term Memory](https://www.bioinf.jku.at/publications/older/2604.pdf) — 原始的LSTM论文，供参考。
- [Gu, Dao (2023). Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) — 现代循环架构对transformer的回应。



---

# 07-transformers-deep-dive/02-self-attention-from-scratch

# 从头实现Self-Attention

> Attention是一个查找表，每个单词都在问"谁对我重要？"——然后学习答案。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段3（深度学习核心），阶段5第10课（序列到序列）
**时间：** ~90分钟

## 学习目标

- 仅使用NumPy从头实现缩放点积self-attention，包括query/key/value投影和softmax加权和
- 构建一个多头注意力层，拆分多头、并行计算注意力并拼接结果
- 追踪注意力矩阵如何捕捉词元之间的关系，并解释为什么通过sqrt(d_k)缩放可以防止softmax饱和
- 应用因果掩码将双向注意力转换为自回归（解码器风格）注意力

## 问题背景

RNN一次处理一个词元的序列。到第50个词元时，来自第1个词元的信息已经被挤压经过了50个压缩步骤。长距离依赖被压缩成一个固定大小的隐藏状态——这是一个无论多少LSTM门控都无法完全解决的瓶颈。

2014年的Bahdanau attention论文展示了修复方法：让解码器回看每一个编码器位置，并决定哪些位置对当前步骤重要。但它仍然是附加在RNN上的。2017年的"Attention Is All You Need"论文提出了一个更尖锐的问题：如果注意力是*唯一*的机制呢？没有循环。没有卷积。只有注意力。

Self-attention让序列中的每个位置在单个并行步骤中关注每个其他位置。这就是transformer快速、可扩展且占主导地位的原因。

## 核心概念

### 数据库查找类比

将attention视为一种软性数据库查找：

```
传统数据库：
  查询："法国的首都"  -->  精确匹配  -->  "巴黎"

Attention：
  查询："法国的首都"  -->  与所有KEY的相似度  -->  所有VALUE的加权混合
```

每个词元生成三个向量：
- **Query (Q)**："我在找什么？"
- **Key (K)**："我包含什么？"
- **Value (V)**："如果被选中，我提供什么信息？"

query和所有keys之间的点积产生注意力得分。高分意味着"这个key匹配我的query"。这些得分对values进行加权。输出是values的加权和。

### Q、K、V计算

每个词元嵌入通过三个学习的权重矩阵进行投影：

```
输入嵌入（n个词元的序列，每个d维）：

  X = [x1, x2, x3, ..., xn]       shape: (n, d)

三个权重矩阵：

  Wq  shape: (d, dk)
  Wk  shape: (d, dk)
  Wv  shape: (d, dv)

投影：

  Q = X @ Wq    shape: (n, dk)      每个词元的query
  K = X @ Wk    shape: (n, dk)      每个词元的key
  V = X @ Wv    shape: (n, dv)      每个词元的value
```

可视化，对于一个词元：

```
             Wq
  x_i ------[*]------> q_i    "我在找什么？"
       |
       |     Wk
       +----[*]------> k_i    "我包含什么？"
       |
       |     Wv
       +----[*]------> v_i    "我提供什么？"
```

### 注意力矩阵

一旦你有了所有词元的Q、K、V，注意力得分就形成了一个矩阵：

```
Scores = Q @ K^T    shape: (n, n)

              k1    k2    k3    k4    k5
        +-----+-----+-----+-----+-----+
   q1   | 2.1 | 0.3 | 0.1 | 0.8 | 0.2 |   <- q1关注每个key的程度
        +-----+-----+-----+-----+-----+
   q2   | 0.4 | 1.9 | 0.7 | 0.1 | 0.3 |
        +-----+-----+-----+-----+-----+
   q3   | 0.2 | 0.6 | 2.3 | 0.5 | 0.1 |
        +-----+-----+-----+-----+-----+
   q4   | 0.9 | 0.1 | 0.4 | 1.7 | 0.6 |
        +-----+-----+-----+-----+-----+
   q5   | 0.1 | 0.3 | 0.2 | 0.5 | 2.0 |
        +-----+-----+-----+-----+-----+

每一行：一个词元对整个序列的注意力
```

### 为什么要缩放？

点积随维度dk增长。如果dk = 64，点积可能在几十的范围内，将softmax推入梯度消失的区域。解决方法：除以sqrt(dk)。

```
Scaled scores = (Q @ K^T) / sqrt(dk)
```

这使值保持在softmax产生有用梯度的范围内。

### Softmax将得分转换为权重

Softmax将原始得分转换为每一行的概率分布：

```
q1的原始得分：   [2.1, 0.3, 0.1, 0.8, 0.2]
                            |
                         softmax
                            |
注意力权重：   [0.52, 0.09, 0.07, 0.14, 0.08]   (求和约为~1.0)
```

现在每个词元都有一组权重，表示它关注每个其他词元的程度。

### Value的加权和

每个词元的最终输出是所有value向量的加权和：

```
output_i = sum( attention_weight[i][j] * v_j  for all j )

对于词元1：
  output_1 = 0.52 * v1 + 0.09 * v2 + 0.07 * v3 + 0.14 * v4 + 0.08 * v5
```

### 完整流程

```
                    +-------+
  X (输入)  ----->|  @ Wq  |-----> Q
                    +-------+
                    +-------+
  X (输入)  ----->|  @ Wk  |-----> K
                    +-------+                     +----------+
                    +-------+                     |          |
  X (输入)  ----->|  @ Wv  |-----> V ---------->| weighted |----> 输出
                    +-------+          ^          |   sum    |
                                       |          +----------+
                              +--------+--------+
                              |    softmax      |
                              +---------+-------+
                                        ^
                              +---------+-------+
                              | Q @ K^T / sqrt  |
                              +-----------------+
```

一行公式：

```
Attention(Q, K, V) = softmax( Q @ K^T / sqrt(dk) ) @ V
```

## 动手实践

### 第1步：从头实现Softmax

Softmax将原始logits转换为概率。减去最大值以保证数值稳定性。

```python
import numpy as np  # 导入NumPy数值计算库

def softmax(x):  # 实现softmax函数，将logits转换为概率分布
    shifted = x - np.max(x, axis=-1, keepdims=True)  # 减去最大值以提高数值稳定性
    exp_x = np.exp(shifted)  # 对偏移后的值取指数
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)  # 归一化为概率分布

logits = np.array([2.0, 1.0, 0.1])  # 示例logits值
print(f"logits:  {logits}")
print(f"softmax: {softmax(logits)}")
print(f"sum:     {softmax(logits).sum():.4f}")  # 验证概率之和为1
```

### 第2步：缩放点积注意力

核心函数。接收Q、K、V矩阵，返回注意力输出以及权重矩阵。

```python
def scaled_dot_product_attention(Q, K, V):
    dk = Q.shape[-1]  # 获取query的维度
    scores = Q @ K.T / np.sqrt(dk)  # 计算缩放后的注意力得分
    weights = softmax(scores)  # 通过softmax将得分转换为权重
    output = weights @ V  # 对values进行加权求和
    return output, weights  # 返回输出和注意力权重
```

### 第3步：带学习投影的Self-Attention类

一个完整的self-attention模块，包含使用Xavier风格缩放的Wq、Wk、Wv权重矩阵。

```python
class SelfAttention:
    def __init__(self, d_model, dk, dv, seed=42):
        rng = np.random.default_rng(seed)  # 使用固定种子以便结果可复现
        scale = np.sqrt(2.0 / (d_model + dk))  # Xavier风格初始化缩放因子
        self.Wq = rng.normal(0, scale, (d_model, dk))  # query投影矩阵
        self.Wk = rng.normal(0, scale, (d_model, dk))  # key投影矩阵
        scale_v = np.sqrt(2.0 / (d_model + dv))
        self.Wv = rng.normal(0, scale_v, (d_model, dv))  # value投影矩阵
        self.dk = dk

    def forward(self, X):
        Q = X @ self.Wq  # 计算query
        K = X @ self.Wk  # 计算key
        V = X @ self.Wv  # 计算value
        output, weights = scaled_dot_product_attention(Q, K, V)  # 运行缩放点积注意力
        return output, weights  # 返回输出和注意力权重
```

### 第4步：在句子上运行

为一个句子创建假嵌入并观察注意力权重。

```python
sentence = ["The", "cat", "sat", "on", "the", "mat"]  # 示例句子
n_tokens = len(sentence)  # 词元数量
d_model = 8  # 模型维度
dk = 4  # query/key维度
dv = 4  # value维度

rng = np.random.default_rng(42)  # 随机生成器
X = rng.normal(0, 1, (n_tokens, d_model))  # 随机输入嵌入

attn = SelfAttention(d_model, dk, dv, seed=42)  # 创建self-attention层
output, weights = attn.forward(X)  # 前向传播

print("Attention weights (each row: where that token looks):\n")  # 注意力权重（每行：该词元关注的位置）
print(f"{'':>6}", end="")
for token in sentence:
    print(f"{token:>6}", end="")  # 打印列标题（每个词元）
print()

for i, token in enumerate(sentence):  # 遍历每个词元作为查询
    print(f"{token:>6}", end="")  # 打印行标题（查询词元）
    for j in range(n_tokens):
        w = weights[i][j]  # 获取位置i对位置j的注意力权重
        print(f"{w:6.3f}", end="")  # 打印注意力权重值
    print()
```

### 第5步：使用ASCII热图可视化注意力

将注意力权重映射为字符以进行快速可视化。

```python
def ascii_heatmap(weights, tokens, chars=" ░▒▓█"):
    n = len(tokens)
    print(f"\n{'':>6}", end="")
    for t in tokens:
        print(f"{t:>6}", end="")
    print()

    for i in range(n):
        print(f"{tokens[i]:>6}", end="")
        for j in range(n):
            level = int(weights[i][j] * (len(chars) - 1) / weights.max())  # 根据权重映射到字符级别
            level = min(level, len(chars) - 1)  # 确保不越界
            print(f"{'  ' + chars[level] + '   '}", end="")
        print()

ascii_heatmap(weights, sentence)
```

## 使用场景

PyTorch的`nn.MultiheadAttention`所做的正是我们构建的内容，再加上多头拆分和输出投影：

```python
import torch
import torch.nn as nn

d_model = 8  # 模型维度
n_heads = 2  # 注意力头数
seq_len = 6  # 序列长度

mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, batch_first=True)  # 创建多头注意力层

X_torch = torch.randn(1, seq_len, d_model)  # 随机输入张量，形状：(批次, 序列长度, 维度)

output, attn_weights = mha(X_torch, X_torch, X_torch)  # 前向传播（self-attention）

print(f"Input shape:            {X_torch.shape}")  # 输入形状
print(f"Output shape:           {output.shape}")  # 输出形状
print(f"Attention weight shape: {attn_weights.shape}")  # 注意力权重形状
print(f"\nAttn weights (averaged over heads):")
print(attn_weights[0].detach().numpy().round(3))  # 打印平均后的注意力权重
```

关键区别：多头注意力并行运行多个注意力函数，每个函数有自己的Q、K、V投影，大小为dk = d_model / n_heads，然后拼接结果。这让模型能够同时关注不同类型的关系。

## 交付

本课产出：
- `outputs/prompt-attention-explainer.md` — 一个通过数据库查找类比解释attention的提示词

## 关键术语

| 术语 | 人们说的 | 实际含义 |
|------|----------------|----------------------|
| Query (Q) | "问题向量" | 输入的已学习投影，代表该词元正在寻找什么信息 |
| Key (K) | "标签向量" | 已学习投影，代表该词元包含什么信息，与queries匹配 |
| Value (V) | "内容向量" | 携带实际信息的已学习投影，基于注意力得分进行聚合 |
| Scaled dot-product attention | "注意力公式" | softmax(QK^T / sqrt(dk)) @ V - 缩放防止了高维下的softmax饱和 |
| Self-attention | "词元查看自己和他人" | Q、K、V都来自同一序列的注意力，让每个位置关注每个其他位置 |
| Attention weights | "关注程度" | 位置上的概率分布，由对缩放后点积进行softmax产生 |
| Multi-head attention | "并行注意力" | 使用不同投影运行多个注意力函数，然后拼接结果以获得更丰富的表示 |

## 延伸阅读

- [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762) - 原始transformer论文
- [The Illustrated Transformer (Jay Alammar)](https://jalammar.github.io/illustrated-transformer/) - 完整架构的最佳可视化讲解
- [The Annotated Transformer (Harvard NLP)](https://nlp.seas.harvard.edu/annotated-transformer/) - 逐行的PyTorch实现及解释



---

# 07-transformers-deep-dive/03-multi-head-attention

# 多头注意力

> 一个注意力头一次学习一种关系。八个头学习八种。头是免费的。多用一些。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段7·02（从头实现Self-Attention）
**时间：** ~75分钟

## 问题背景

单个self-attention头计算一个注意力矩阵。该矩阵捕捉一种关系——通常是最小化训练信号损失的那种关系。如果你的数据同时包含主谓一致、共指消解、长程话语和句法组块，单个头会将它们混合到单个softmax分布中，丢失一半信号。

2017年Vaswani论文的修复方法：并行运行多个注意力函数，每个函数有自己的Q、K、V投影，并拼接输出。每个头在维度为`d_model / n_heads`的更小子空间中操作。总参数量保持不变。表达能力提升。

多头注意力是2026年每个transformer默认采用的。唯一的争论点在于*多少个*头以及key和value是否共享投影（Grouped-Query Attention、Multi-Query Attention、Multi-head Latent Attention）。

## 核心概念

![多头注意力拆分、注意力计算、拼接](../assets/multi-head-attention.svg)

**拆分。** 取形状为`(N, d_model)`的`X`。投影到Q、K、V，每个形状为`(N, d_model)`。重塑为`(N, n_heads, d_head)`，其中`d_head = d_model / n_heads`。转置为`(n_heads, N, d_head)`。

**并行注意力。** 在每个头内运行缩放点积注意力。每个头产生`(N, d_head)`。这些头在嵌入的不同子空间中操作，在注意力计算期间彼此不通信。

**拼接和投影。** 将头堆叠回`(N, d_model)`并乘以一个已学习的输出矩阵`W_o`，形状为`(d_model, d_model)`。`W_o`是头进行混合的地方。

**为什么有效。** 每个头可以专门化而无需与其它头竞争表示预算。2019–2024年的探测研究显示了不同的头角色：位置头、关注前一个词元的头、复制头、命名实体头、归纳头（这是上下文学习的基础）。

**2026年的变体系列：**

| 变体 | Q头数 | K/V头数 | 使用者 |
|---------|---------|-----------|---------|
| Multi-head (MHA) | N | N | GPT-2, BERT, T5 |
| Multi-query (MQA) | N | 1 | PaLM, Falcon |
| Grouped-query (GQA) | N | G (例如 N/8) | Llama 2 70B, Llama 3+, Qwen 2+, Mistral |
| Multi-head latent (MLA) | N | 压缩为低秩 | DeepSeek-V2, V3 |

GQA是现代默认选择，因为它将KV缓存内存减少`N/G`倍，同时保持几乎完全相同的质量。MLA更进一步，将K/V压缩到潜在空间中，然后在计算时投影回来——消耗FLOPs，但节省更多内存。

## 动手实践

### 第1步：从已有的单头注意力中拆分出头

将第02课的`SelfAttention`包装在一对split/concat操作中。见`code/main.py`中的numpy实现；逻辑如下：

```python
def split_heads(X, n_heads):
    n, d = X.shape  # 获取序列长度和维度
    d_head = d // n_heads  # 每个头的维度
    return X.reshape(n, n_heads, d_head).transpose(1, 0, 2)  # (heads, n, d_head)

def combine_heads(H):
    h, n, d_head = H.shape  # (头数, 序列长度, 每头维度)
    return H.transpose(1, 0, 2).reshape(n, h * d_head)  # 拼接回 (n, d_model)
```

一次重塑和一次转置。没有循环。这正是PyTorch在`nn.MultiheadAttention`底层所做的。

### 第2步：对每个头运行缩放点积注意力

每个头获取自己的Q、K、V切片。注意力变成批处理矩阵乘法：

```python
def mha_forward(X, W_q, W_k, W_v, W_o, n_heads):
    Q = X @ W_q  # 计算query
    K = X @ W_k  # 计算key
    V = X @ W_v  # 计算value
    Qh = split_heads(Q, n_heads)          # (heads, n, d_head)
    Kh = split_heads(K, n_heads)          # (heads, n, d_head)
    Vh = split_heads(V, n_heads)          # (heads, n, d_head)
    scores = Qh @ Kh.transpose(0, 2, 1) / np.sqrt(Qh.shape[-1])  # 缩放点积
    weights = softmax(scores, axis=-1)    # 对每个头分别softmax
    out = weights @ Vh                    # (heads, n, d_head)
    concat = combine_heads(out)           # 拼接所有头的输出
    return concat @ W_o, weights          # 输出投影
```

在真实硬件上，`Qh @ Kh.transpose(...)`是一个`bmm`。GPU看到的是一个形状为`(heads, N, d_head) × (heads, d_head, N) -> (heads, N, N)`的批处理矩阵乘法。增加头数几乎是免费的。

### 第3步：Grouped-Query Attention变体

只有key和value投影发生变化。Q有`n_heads`个组；K和V有`n_kv_heads < n_heads`个组并被重复以匹配：

```python
def gqa_project(X, W, n_kv_heads, n_heads):
    kv = split_heads(X @ W, n_kv_heads)         # (kv_heads, n, d_head)
    repeat = n_heads // n_kv_heads  # 重复次数
    return np.repeat(kv, repeat, axis=0)         # (n_heads, n, d_head)
```

在推理时，这节省了内存，因为只有`n_kv_heads`份副本存在于KV缓存中，而不是`n_heads`份。Llama 3 70B使用64个query头和8个KV头——缓存缩小了8倍。

### 第4步：探测每个头学到了什么

在包含4个头的短句子上运行MHA。对每个头，打印`(N, N)`注意力矩阵。即使使用随机初始化，你也会看到不同的头挑选出不同的结构——这既是信号作用的结果，也是子空间中旋转对称性的体现。

## 使用场景

在PyTorch中，一行代码：

```python
import torch.nn as nn

mha = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)  # 创建多头注意力
```

截至PyTorch 2.5+的GQA：

```python
from torch.nn.functional import scaled_dot_product_attention

# scaled_dot_product_attention在CUDA上自动调度Flash Attention。
# 对于GQA，传入形状为(B, n_heads, N, d_head)的Q和形状为
# (B, n_kv_heads, N, d_head)的K、V。PyTorch处理重复操作。
out = scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
```

**多少个头？** 2026年生产模型的经验法则：

| 模型规模 | d_model | n_heads | d_head |
|------------|---------|---------|--------|
| Small (~125M) | 768 | 12 | 64 |
| Base (~350M) | 1024 | 16 | 64 |
| Large (~1B) | 2048 | 16 | 128 |
| Frontier (~70B) | 8192 | 64 | 128 |

`d_head`几乎总是取值为64或128。它是一个头能"看到"的单位。低于32时，头开始与缩放因子`sqrt(d_head)`斗争；超过256时，你会失去"多个小专家"的收益。

## 交付

见`outputs/skill-mha-configurator.md`。该技能根据参数预算、序列长度和部署目标，为新的transformer推荐头数、kv头数和投影策略。

## 关键术语

| 术语 | 人们说的 | 实际含义 |
|------|-----------------|-----------------------|
| Head（头） | "单个注意力电路" | 维度为`d_head = d_model / n_heads`的一个Q/K/V投影，具有自己的注意力矩阵。 |
| d_head | "头维度" | 每个头的隐藏宽度；在生产中几乎总是64或128。 |
| Split / combine | "重塑技巧" | 在注意力前后进行`(N, d_model) ↔ (n_heads, N, d_head)`的重塑+转置。 |
| W_o | "输出投影" | 拼接头后应用的`(d_model, d_model)`矩阵；头在这里进行混合。 |
| MQA | "一个KV头" | Multi-Query Attention：单个共享K/V投影。最小的KV缓存，一些质量损失。 |
| GQA | "Llama 2以来的默认" | Grouped-Query Attention，其中`n_kv_heads < n_heads`；重复以匹配Q。 |
| MLA | "DeepSeek的技巧" | Multi-head Latent Attention：K/V压缩为低秩潜在表示，在注意力计算时解压缩。 |
| Induction head | "上下文学习背后的电路" | 一对检测先前出现并复制后续内容的头。 |

## 延伸阅读

- [Vaswani et al. (2017). Attention Is All You Need §3.2.2](https://arxiv.org/abs/1706.03762) — 原始多头规范。
- [Shazeer (2019). Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) — MQA论文。
- [Ainslie et al. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) — 如何在训练后将MHA转换为GQA。
- [DeepSeek-AI (2024). DeepSeek-V2 Technical Report](https://arxiv.org/abs/2405.04434) — MLA以及为什么它在缓存内存上击败MHA/GQA。
- [Olsson et al. (2022). In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) — 从头实际功能的机制性分析。



---

# 07-transformers-deep-dive/04-positional-encoding

# 位置编码——Sinusoidal、RoPE、ALiBi

> Attention是排列不变的。"The cat sat on the mat"和"mat the on sat cat the"在没有位置信号的情况下产生相同的输出。三种算法解决了这个问题——每种算法对"位置"的含义做出了不同的赌注。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段7·02（Self-Attention），阶段7·03（多头注意力）
**时间：** ~45分钟

## 问题背景

缩放点积注意力是顺序盲的。注意力矩阵`softmax(Q K^T / √d) V`是通过成对相似度计算的。打乱`X`的行，输出的行也会以相同方式被打乱。注意力内部没有任何东西关心位置。

在词袋模型中这不是bug。但对于语言、代码、音频、视频——任何顺序承载意义的东西——这是致命的。

修复方法是以某种方式将位置注入嵌入中。三个时代的答案：

1. **Absolute sinusoidal**（Vaswani 2017）。将位置的`sin/cos`添加到嵌入中。简单，无需学习，在训练长度之外的外推效果差。
2. **RoPE — Rotary Position Embeddings**（Su 2021）。将Q和K向量旋转一个与位置成比例的角度。直接在点积中编码*相对*位置。2026年占主导地位。
3. **ALiBi — Attention with Linear Biases**（Press 2022）。完全跳过嵌入；根据距离向注意力得分添加每头线性惩罚。优秀的长距离外推能力。

截至2026年，几乎所有前沿开源模型都使用RoPE：Llama 2/3/4、Qwen 2/3、Mistral、Mixtral、DeepSeek-V3、Kimi。少数长上下文模型使用ALiBi或其现代变体。Absolute sinusoidal已成为历史。

## 核心概念

![Sinusoidal绝对位置 vs RoPE旋转 vs ALiBi距离偏置](../assets/positional-encoding.svg)

### Absolute sinusoidal

预计算一个形状为`(max_len, d_model)`的固定矩阵`PE`：

```
PE[pos, 2i]   = sin(pos / 10000^(2i / d_model))
PE[pos, 2i+1] = cos(pos / 10000^(2i / d_model))
```

然后在注意力之前执行`X' = X + PE[:N]`。每个维度是不同频率的正弦波。模型学会从相位模式中读取位置。在`max_len`之外失败：当模型只见过位置0–2047时，它不知道位置2048会发生什么。

### RoPE

旋转Q和K向量（而非嵌入）。对于一对维度`(2i, 2i+1)`：

```
[q'_2i    ]   [ cos(pos·θ_i)  -sin(pos·θ_i) ] [q_2i   ]
[q'_2i+1  ] = [ sin(pos·θ_i)   cos(pos·θ_i) ] [q_2i+1 ]

θ_i = base^(-2i / d_head),  base = 10000 默认
```

对位置`pos_k`的key应用相同的旋转。点积`q'_m · k'_n`变成仅关于`(m - n)`的函数。也就是说：**注意力得分仅取决于相对距离**，尽管旋转是基于绝对位置进行的。巧妙技巧。

扩展RoPE：可以缩放`base`（NTK-aware、YaRN、LongRoPE）以在不重新训练的情况下外推到更长的上下文。Llama 3通过这种方式从8K扩展到128K上下文。

### ALiBi

跳过嵌入技巧。直接偏置注意力得分：

```
attn_score[i, j] = (q_i · k_j) / √d  -  m_h · |i - j|
```

其中`m_h`是与头相关的斜率（例如`1 / 2^(8·h/H)`）。更近的词元得到提升；远的词元受到惩罚。没有训练成本。论文显示长度外推能力优于sinusoidal，并在原始训练长度上与RoPE相当。

### 2026年如何选择

| 变体 | 外推能力 | 训练成本 | 使用者 |
|---------|---------------|---------------|---------|
| Absolute sinusoidal | 差 | 免费 | 原始transformer，早期BERT |
| Learned absolute | 无 | 很小 | GPT-2, GPT-3 |
| RoPE | 好（带缩放） | 免费 | Llama 2/3/4, Qwen 2/3, Mistral, DeepSeek-V3, Kimi |
| RoPE + YaRN | 优秀 | 微调阶段 | Qwen2-1M, Llama 3.1 128K |
| ALiBi | 优秀 | 免费 | BLOOM, MPT, Baichuan |

RoPE胜出是因为它无需改变架构就能融入注意力、编码相对位置，并且其`base`超参数为长上下文微调提供了一个干净的调节旋钮。

## 动手实践

### 第1步：sinusoidal编码

见`code/main.py`。4行计算：

```python
def sinusoidal(N, d):
    pe = [[0.0] * d for _ in range(N)]  # 初始化位置编码矩阵
    for pos in range(N):  # 遍历每个位置
        for i in range(d // 2):  # 遍历每一对维度
            theta = pos / (10000 ** (2 * i / d))  # 计算角度
            pe[pos][2 * i]     = math.sin(theta)  # 偶数维度使用sin
            pe[pos][2 * i + 1] = math.cos(theta)  # 奇数维度使用cos
    return pe
```

将其添加到第一个注意力层之前的嵌入矩阵中。

### 第2步：对Q、K应用RoPE

RoPE在原位对Q和K进行操作。对于每一对维度：

```python
def apply_rope(x, pos, base=10000):
    d = len(x)  # 向量维度
    out = list(x)  # 复制输入
    for i in range(d // 2):  # 遍历每一对维度
        theta = pos / (base ** (2 * i / d))  # 计算旋转角度
        c, s = math.cos(theta), math.sin(theta)  # 余弦和正弦值
        a, b = x[2 * i], x[2 * i + 1]  # 获取当前对的值
        out[2 * i]     = a * c - b * s  # 旋转后的第一个维度
        out[2 * i + 1] = a * s + b * c  # 旋转后的第二个维度
    return out
```

关键：对位置`m`的Q和位置`n`的K应用相同的函数。它们的点积在每个坐标对上获得一个`cos((m-n)·θ_i)`因子。Attention免费学习相对位置。

### 第3步：ALiBi斜率和偏置

```python
def alibi_bias(n_heads, seq_len):
    # slope_h = 2 ** (-8 * h / n_heads) for h = 1..n_heads
    slopes = [2 ** (-8 * (h + 1) / n_heads) for h in range(n_heads)]  # 每个头的斜率
    bias = []
    for m in slopes:
        row = [[-m * abs(i - j) for j in range(seq_len)] for i in range(seq_len)]  # 距离惩罚
        bias.append(row)
    return bias  # 在softmax之前添加到注意力得分中
```

将`bias[h]`添加到头`h`的`(seq_len, seq_len)`注意力得分矩阵中，然后进行softmax。

### 第4步：验证RoPE的相对距离性质

选择两个随机向量`a, b`。用`(pos_a, pos_b)`旋转，然后用`(pos_a + k, pos_b + k)`旋转。两个点积必须在浮点误差范围内匹配。这个性质就是RoPE的全部意义所在——它对绝对偏移不变，只有相对差距重要。

## 使用场景

PyTorch 2.5+在`torch.nn.functional`中提供了RoPE工具。大多数生产代码使用`flash_attn`或`xformers`，其中RoPE应用在注意力内核内部。

```python
from transformers import AutoModel
model = AutoModel.from_pretrained("meta-llama/Llama-3.2-3B")
# model.config.rope_scaling → {"type": "yarn", "factor": 32.0, "original_max_position_embeddings": 8192}
```

**2026年的长上下文技巧：**

- **NTK-aware插值。** 当从4K扩展到16K+时，将`base`重新缩放为`base * (scale_factor)^(d/(d-2))`。
- **YaRN。** 更智能的插值，在长上下文中保持注意力熵。Llama 3.1 128K使用它。
- **LongRoPE。** 微软2024年的方法，使用进化搜索为每个维度选择缩放因子。Phi-3-Long使用它。
- **位置插值+微调。** 只需按扩展因子缩小位置，并在1–5B词元上进行微调。效果出奇地好。

## 交付

见`outputs/skill-positional-encoding-picker.md`。该技能根据目标上下文长度、外推需求和训练预算为新模型选择编码策略。

## 关键术语

| 术语 | 人们说的 | 实际含义 |
|------|-----------------|-----------------------|
| Positional encoding（位置编码） | "告诉attention关于顺序的信息" | 添加到嵌入或注意力中的任何编码位置的信号。 |
| Sinusoidal | "原始的" | 以几何频率添加到嵌入中的`sin/cos`；不能外推。 |
| RoPE | "旋转嵌入" | 按位置相关角度旋转Q、K；点积编码相对距离。 |
| ALiBi | "线性偏置技巧" | 向注意力得分添加`-m·|i-j|`；无需嵌入，外推能力强。 |
| base | "RoPE的旋钮" | RoPE中的频率缩放器；增加它以在推理时扩展上下文。 |
| NTK-aware | "RoPE缩放技巧" | 重新缩放`base`使得高频维度在上下文扩展时不被压缩。 |
| YaRN | "花哨的那个" | 逐维度插值+外推，保持注意力熵。 |
| Extrapolation（外推） | "超出训练长度后仍有效" | 位置方案能否在超过训练时所见`max_len`的情况下提供正确输出。 |

## 延伸阅读

- [Vaswani et al. (2017). Attention Is All You Need §3.5](https://arxiv.org/abs/1706.03762) — 原始sinusoidal。
- [Su et al. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) — RoPE论文。
- [Press, Smith, Lewis (2021). Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409) — ALiBi。
- [Peng et al. (2023). YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071) — 最先进的RoPE缩放。
- [Chen et al. (2023). Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595) — Meta的Llama 2长上下文论文。
- [Ding et al. (2024). LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens](https://arxiv.org/abs/2402.13753) — Phi-3-Long使用的微软方法，在用法部分被引用。
- [HuggingFace Transformers — `modeling_rope_utils.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py) — 生产级实现的每种RoPE缩放方案（默认、线性、动态、YaRN、LongRoPE、Llama-3）。



---

# 07-transformers-deep-dive/05-full-transformer

# 完整Transformer——编码器+解码器

> Attention是明星。其他一切——残差连接、归一化、前馈网络、交叉注意力——是让你能够深层堆叠的脚手架。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段7·02（Self-Attention），阶段7·03（多头注意力），阶段7·04（位置编码）
**时间：** ~75分钟

## 问题背景

单个注意力层是特征提取器，不是模型。每层一次矩阵乘法对语言来说容量不够。你需要深度——而没有正确的管道，深度就会出问题。

2017年Vaswani论文打包了六项设计决策，将一个注意力层变成了可堆叠的模块。自那以后的每个transformer——仅编码器（BERT）、仅解码器（GPT）、编码器-解码器（T5）——都继承了相同的骨架。2026年，这些模块已经被改进（RMSNorm、SwiGLU、pre-norm、RoPE），但骨架是相同的。

本课讲解骨架。后续课程对其进行专门化——06讲编码器，07讲解码器，08讲编码器-解码器。

## 核心概念

![编码器和解码器模块内部，连接起来](../assets/full-transformer.svg)

### 六个部分

1. **嵌入+位置信号。** 词元→向量。通过RoPE（现代）或sinusoidal（经典）注入位置。
2. **Self-attention。** 每个位置关注每个其他位置。在解码器中带掩码。
3. **前馈网络（FFN）。** 位置独立的两层MLP：`W_2 · activation(W_1 · x)`。默认扩展比4×。
4. **残差连接。** `x + sublayer(x)`。没有这个，梯度在约6层之后就会消失。
5. **层归一化。** `LayerNorm`或`RMSNorm`（现代）。稳定残差流。
6. **交叉注意力（仅解码器）。** 查询来自解码器，key和value来自编码器输出。

### 编码器模块（由BERT、T5编码器使用）

```
x → LN → MHA(self) → + → LN → FFN → + → out
                     ^              ^
                     |              |
                     └── 残差连接 ──┘
```

编码器是双向的。没有掩码。所有位置看见所有位置。

### 解码器模块（由GPT、T5解码器使用）

```
x → LN → MHA(masked self) → + → LN → MHA(cross to encoder) → + → LN → FFN → + → out
```

解码器每个模块有三个子层。中间的那个——交叉注意力——是信息从编码器流向解码器的唯一地方。在纯解码器架构（GPT）中，省略了交叉注意力，你只有掩蔽的self-attention + FFN。

### Pre-norm vs post-norm

原始论文：`x + sublayer(LN(x))` vs `LN(x + sublayer(x))`。Post-norm在2019年左右失宠——在没有仔细预热的条件下更难深度训练。Pre-norm（`LN`在子层*之前*）是2026年的默认选择：Llama、Qwen、GPT-3+、Mistral都使用它。

### 2026年现代化模块

Vaswani 2017提供了LayerNorm + ReLU。现代堆栈替换了两者。生产模块的实际样子：

| 组件 | 2017 | 2026 |
|-----------|------|------|
| 归一化 | LayerNorm | RMSNorm |
| FFN激活函数 | ReLU | SwiGLU |
| FFN扩展 | 4× | 2.6×（SwiGLU使用三个矩阵，总参数匹配） |
| 位置 | Sinusoidal绝对位置 | RoPE |
| 注意力 | 完整MHA | GQA（或MLA） |
| 偏置项 | 有 | 无 |

RMSNorm去掉了LayerNorm的均值中心化（少一次减法），节省了计算量，并且经验上至少同样稳定。SwiGLU（`Swish(W1 x) ⊙ W3 x`）在Llama、PaLM和Qwen论文中一致地优于ReLU/GELU FFN约0.5个ppl点。

### 参数计数

对于一个具有`d_model = d`和FFN扩展`r`的模块：

- MHA：`4 · d²`（Q、K、V、O投影）
- FFN（SwiGLU）：`3 · d · (r · d)` ≈ `3rd²`
- 归一化：可忽略

在`d = 4096, r = 2.6, layers = 32`时（大致相当于Llama 3 8B），总计：`32 · (4·4096² + 3·2.6·4096²) ≈ 32 · (16 + 32) M = ~1.5B参数每层 × 32 ≈ 7B`（加上嵌入和输出头）。与公布的数值匹配。

## 动手实践

### 第1步：构建模块

使用第03课中的小型`Matrix`类（已复制到本文件以保持独立）：

- `layer_norm(x, eps=1e-5)` — 减去均值，除以标准差。
- `rms_norm(x, eps=1e-6)` — 除以RMS。没有均值减法。
- `gelu(x)`和`silu(x) * W3 x`（SwiGLU）。
- `ffn_swiglu(x, W1, W2, W3)`。
- `encoder_block(x, params)`和`decoder_block(x, enc_out, params)`。

见`code/main.py`的完整接线。

### 第2步：连接2层编码器和2层解码器

堆叠它们。将编码器输出传入每个解码器交叉注意力。在输出投影之前添加一个最终的LN。

```python
def encode(tokens, params):
    x = embed(tokens, params.emb) + sinusoidal(len(tokens), params.d)  # 嵌入 + 位置编码
    for block in params.encoder_blocks:  # 逐层通过编码器
        x = encoder_block(x, block)
    return x

def decode(target_tokens, encoder_out, params):
    x = embed(target_tokens, params.emb) + sinusoidal(len(target_tokens), params.d)  # 嵌入 + 位置编码
    for block in params.decoder_blocks:  # 逐层通过解码器
        x = decoder_block(x, encoder_out, block)
    return x
```

### 第3步：在玩具示例上运行前向传播

输入一个6词元的源序列和一个5词元的目标序列。验证输出形状为`(5, vocab)`。不训练——本课关注架构，而非损失。

### 第4步：替换为RMSNorm + SwiGLU

将LayerNorm和ReLU-FFN替换为RMSNorm和SwiGLU。确认形状仍然匹配。这是通过一次函数替换进行的2026年现代化。

## 使用场景

PyTorch/TF参考实现：`nn.TransformerEncoderLayer`、`nn.TransformerDecoderLayer`。但大多数2026年生产代码自己编写模块，因为：

- Flash Attention在注意力内部调用，而非通过`nn.MultiheadAttention`。
- GQA / MLA不在stdlib参考中。
- RoPE、RMSNorm、SwiGLU不是PyTorch默认值。

HF `transformers`有干净的参考模块，你应该阅读：`modeling_llama.py`是2026年规范的仅解码器模块。大约500行，值得完整走一遍。

**编码器 vs 解码器 vs 编码器-解码器——何时选择：**

| 需求 | 选择 | 示例 |
|------|------|---------|
| 分类、嵌入、文本问答 | 仅编码器 | BERT, DeBERTa, ModernBERT |
| 文本生成、聊天、代码、推理 | 仅解码器 | GPT, Llama, Claude, Qwen |
| 结构化输入→结构化输出（翻译、摘要） | 编码器-解码器 | T5, BART, Whisper |

仅解码器在语言领域胜出，因为它扩展得最干净，同时处理理解和生成。当输入具有清晰的"源序列"身份（翻译、语音识别、结构化任务）时，编码器-解码器仍然是最好的选择。

## 交付

见`outputs/skill-transformer-block-reviewer.md`。该技能对照2026年默认值审查新的transformer模块实现，并标记缺失的部分（pre-norm、RoPE、RMSNorm、GQA、FFN扩展比）。

## 关键术语

| 术语 | 人们说的 | 实际含义 |
|------|-----------------|-----------------------|
| Block（模块） | "一个transformer层" | norm + attention + norm + FFN的堆叠，包裹在残差连接中。 |
| Residual（残差连接） | "跳跃连接" | `x + f(x)`输出；使梯度能够在深层堆叠中流动。 |
| Pre-norm | "在前面归一化，而不是后面" | 现代做法：`x + sublayer(LN(x))`。无需预热技巧即可训练更深。 |
| RMSNorm | "没有均值的LayerNorm" | 除以RMS；少一个操作，相同的经验稳定性。 |
| SwiGLU | "大家都切换到的FFN" | `Swish(W1 x) ⊙ W3 x → W2`。在LM ppl上优于ReLU/GELU。 |
| Cross-attention（交叉注意力） | "解码器如何看到编码器" | Q来自解码器、K/V来自编码器输出的MHA。 |
| FFN expansion（FFN扩展） | "中间MLP有多宽" | 隐藏层大小与d_model之比，通常为4（LayerNorm）或2.6（SwiGLU）。 |
| Bias-free（无偏置） | "去掉+b项" | 现代堆栈在linear层中省略偏置；略有ppl改善，模型更小。 |

## 延伸阅读

- [Vaswani et al. (2017). Attention Is All You Need](https://arxiv.org/abs/1706.03762) — 原始模块规范。
- [Xiong et al. (2020). On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) — 为什么pre-norm在深层优于post-norm。
- [Zhang, Sennrich (2019). Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) — RMSNorm。
- [Shazeer (2020). GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) — SwiGLU论文。
- [HuggingFace `modeling_llama.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py) — 规范的2026年仅解码器模块。



---

# 07-transformers-deep-dive/06-bert-masked-language-modeling

# BERT——掩码语言建模

> GPT预测下一个单词。BERT预测一个缺失的单词。一句话的区别——以及整整五年一切嵌入形状的发展。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段7·05（完整Transformer），阶段5·02（文本表示）
**时间：** ~45分钟

## 问题背景

2018年，每个NLP任务——情感分析、NER、问答、文本蕴涵——都在自己的标注数据上从头训练自己的模型。没有预训练的"理解英语"的检查点可以微调。ELMo（2018）展示了你可以用双向LSTM预训练上下文嵌入；它有所帮助，但没有泛化。

BERT（Devlin et al. 2018）问道：如果我们拿一个transformer编码器，在互联网上的每个句子上训练它，并强迫它从两侧的上下文中预测缺失的单词，会怎样？然后你在你的下游任务上微调一个头。参数效率是一场启示。

结果：在18个月内，BERT及其变体（RoBERTa、ALBERT、ELECTRA）主导了当时存在的每一个NLP排行榜。到2020年，地球上的每个搜索引擎、内容审核流程和语义搜索系统内部都有一个BERT。

2026年，仅编码器模型仍然是分类、检索和结构化提取的正确工具——它们每个词元的运行速度比解码器快5–10倍，它们的嵌入是每个现代检索栈的骨干。ModernBERT（2024年12月）通过Flash Attention + RoPE + GeGLU将架构推进到8K上下文。

## 核心概念

![掩码语言建模：选择词元，掩蔽它们，预测原始词元](../assets/bert-mlm.svg)

### 训练信号

取一个句子：`the quick brown fox jumps over the lazy dog`。

随机掩蔽15%的词元：

```
输入：  the [MASK] brown fox jumps [MASK] the lazy dog
目标：  the  quick brown fox jumps  over  the lazy dog
```

训练模型在掩蔽位置预测原始词元。因为编码器是双向的，预测位置1的`[MASK]`可以使用位置2+的`brown fox jumps`。这是GPT做不到的事情。

### BERT掩码规则

在选定用于预测的15%词元中：

- 80%被替换为`[MASK]`。
- 10%被替换为一个随机词元。
- 10%保持不变。

为什么不是始终使用`[MASK]`？因为`[MASK]`在推理时从不出现。训练模型期望100%的掩蔽位置都是`[MASK]`会在预训练和微调之间造成分布偏移。10%随机 + 10%不变使模型保持诚实。

### 下一句预测（NSP）——以及为什么被抛弃

原始BERT还在NSP上进行了训练：给定两个句子A和B，预测B是否紧接在A之后。RoBERTa（2019）通过消融实验表明NSP有害无益。现代编码器跳过了它。

### 2026年的变化：ModernBERT

2024年ModernBERT论文使用2026年原语重建了模块：

| 组件 | 原始BERT（2018） | ModernBERT（2024） |
|-----------|----------------------|-------------------|
| 位置编码 | 学习的绝对位置 | RoPE |
| 激活函数 | GELU | GeGLU |
| 归一化 | LayerNorm | Pre-norm RMSNorm |
| 注意力 | 完整密集 | 交替局部（128）+ 全局 |
| 上下文长度 | 512 | 8192 |
| 分词器 | WordPiece | BPE |

与2018年堆栈不同，它原生支持Flash Attention。在序列长度8K时，推理速度比DeBERTa-v3快2–3倍，且GLUE得分更高。

### 2026年仍然选择编码器的用例

| 任务 | 为什么编码器优于解码器 |
|------|---------------------------|
| 检索/语义搜索嵌入 | 双向上下文 = 每个词元更好的嵌入质量 |
| 分类（情感、意图、毒性） | 一次前向传播；无生成开销 |
| NER / 词元标注 | 逐位置输出，原生双向 |
| 零样本文本蕴涵（NLI） | 编码器顶部的分类器头 |
| RAG的重排序器 | 交叉编码器评分，比LLM重排序器快10倍 |

## 动手实践

### 第1步：掩码逻辑

见`code/main.py`。函数`create_mlm_batch`接收一个词元ID列表、词汇表大小和掩码概率。返回输入ID（应用了掩码）和标签（仅在掩蔽位置，其他位置为-100——PyTorch的忽略索引约定）。

```python
def create_mlm_batch(tokens, vocab_size, mask_prob=0.15, rng=None):
    input_ids = list(tokens)  # 复制输入词元
    labels = [-100] * len(tokens)  # 初始化标签，-100表示忽略
    for i, t in enumerate(tokens):  # 遍历每个词元
        if rng.random() < mask_prob:  # 以15%的概率选择词元
            labels[i] = t  # 记录原始词元作为标签
            r = rng.random()
            if r < 0.8:  # 80%替换为[MASK]
                input_ids[i] = MASK_ID
            elif r < 0.9:  # 10%替换为随机词元
                input_ids[i] = rng.randrange(vocab_size)
            # 否则：保留原始词元（10%）
    return input_ids, labels
```

### 第2步：在小语料库上运行MLM预测

训练一个2层编码器 + MLM头，词汇表20个单词，200个句子。没有梯度——我们做前向传播的合理性检查。完整训练需要PyTorch。

### 第3步：比较掩码类型

展示三路规则如何在不需要`[MASK]`的情况下保持模型可用。在未掩码句子和掩码句子上进行预测。两者都应产生合理的词元分布，因为模型在训练中见过这两种模式。

### 第4步：微调头

将MLM头替换为玩具情感数据集上的分类头。只有头进行训练；编码器被冻结。这是每个BERT应用程序遵循的模式。

## 使用场景

```python
from transformers import AutoModel, AutoTokenizer  # 导入HuggingFace模型和分词器

tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")  # 加载分词器
model = AutoModel.from_pretrained("answerdotai/ModernBERT-base")  # 加载ModernBERT模型

text = "Attention is all you need."
inputs = tok(text, return_tensors="pt")  # 分词并转为PyTorch张量
out = model(**inputs).last_hidden_state   # (1, N, 768) 获取最后一层隐藏状态
```

**嵌入模型是微调后的BERT。** `sentence-transformers`模型如`all-MiniLM-L6-v2`是使用对比损失训练的BERT。编码器相同。损失改变了。

**交叉编码器重排序器也是微调后的BERT。** 在`[CLS] query [SEP] doc [SEP]`上的对分类。查询和文档之间的双向注意力正是交叉编码器相对于双编码器质量优势的来源。

**2026年何时不选择BERT。** 任何生成式任务。编码器没有合理的方式来自回归地生成词元。此外：任何低于1B参数的任务，其中小型解码器可以以更大的灵活性匹配质量（Phi-3-Mini、Qwen2-1.5B）。

## 交付

见`outputs/skill-bert-finetuner.md`。该技能为新的分类或提取任务规划BERT微调范围（骨干选择、头规格、数据、评估、停止条件）。

## 关键术语

| 术语 | 人们说的 | 实际含义 |
|------|-----------------|-----------------------|
| MLM | "掩码语言建模" | 训练信号：随机将15%的词元替换为`[MASK]`，预测原始词元。 |
| Bidirectional（双向） | "双向查看" | 编码器注意力没有因果掩码——每个位置看到每个其他位置。 |
| `[CLS]` | "池化词元" | 预置在每个序列前的特殊词元；其最终嵌入用作句子级表示。 |
| `[SEP]` | "分段分隔符" | 分隔配对序列（例如查询/文档、句子A/B）。 |
| NSP | "下一句预测" | BERT的第二个预训练任务；在RoBERTa中被证明无用，2019年后被弃用。 |
| Fine-tuning（微调） | "适应任务" | 保持编码器大部分冻结；在顶部为下游任务训练一个小头。 |
| Cross-encoder（交叉编码器） | "重排序器" | 将查询和文档都作为输入，输出相关性得分的BERT。 |
| ModernBERT | "2024刷新" | 使用RoPE、RMSNorm、GeGLU、交替局部/全局注意力、8K上下文重建的编码器。 |

## 延伸阅读

- [Devlin et al. (2018). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805) — 原始论文。
- [Liu et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692) — 如何正确训练BERT；取消了NSP。
- [Clark et al. (2020). ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators](https://arxiv.org/abs/2003.10555) — 在相同计算量下，替换词元检测优于MLM。
- [Warner et al. (2024). Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder](https://arxiv.org/abs/2412.13663) — ModernBERT论文。
- [HuggingFace `modeling_bert.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/bert/modeling_bert.py) — 规范编码器参考。



---

# 07-transformers-deep-dive/07-gpt-causal-language-modeling

# GPT——因果语言建模

> BERT看到两侧。GPT只看到过去。三角形掩码是现代AI中最重要的一行代码。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段7·02（Self-Attention），阶段7·05（完整Transformer），阶段7·06（BERT）
**时间：** ~75分钟

## 问题背景

语言模型回答一个问题：给定前`t-1`个词元，第`t`个词元上的概率分布是什么？在这个信号上训练——下一个词元预测——你就得到一个可以逐个词元生成任意文本的模型。

为了在一个完整序列上端到端并行训练，每个位置的预测必须仅依赖于更早的位置。否则模型会通过查看答案来简单地作弊。

因果掩码实现了这一点。它是一个上三角矩阵，填充了`-inf`值，在softmax之前添加到注意力得分中。经过softmax后，这些位置变为0。每个位置只能关注到自己和更早的位置。因为你一次性将其应用于整个序列，所以你在一次前向传播中获得N个并行的下一个词元预测。

GPT-1（2018）、GPT-2（2019）、GPT-3（2020）、GPT-4（2023）、GPT-5（2024）、Claude、Llama、Qwen、Mistral、DeepSeek、Kimi——它们都是仅解码器因果transformer，具有相同的内核循环。只是更大、数据更好、RLHF更好。

## 核心概念

![因果掩码创建三角形注意力矩阵](../assets/causal-attention.svg)

### 掩码

给定长度为`N`的序列，构建一个`N × N`矩阵：

```
M[i, j] = 0       if j <= i
M[i, j] = -inf    if j > i
```

在softmax之前将`M`添加到原始注意力得分中。`exp(-inf) = 0`，因此掩蔽位置贡献零权重。注意力矩阵的每一行是仅对之前位置的概率分布。

实现成本：一次`torch.tril()`调用。计算时间：纳秒级。对领域的影响：一切。

### 并行训练，串行推理

训练：一次性前向传播整个`(N, d_model)`序列，计算N个交叉熵损失（每个位置一个），求和，反向传播。沿序列并行。这就是为什么GPT训练可扩展——你在一次GPU前向传播中处理批次中的1M个词元。

推理：你逐个词元生成。输入`[t1, t2, t3]`，得到`t4`。输入`[t1, t2, t3, t4]`，得到`t5`。输入`[t1, t2, t3, t4, t5]`，得到`t6`。KV缓存（第12课）保存了`t1…tn`的隐藏状态，这样你就不必在每一步重新计算它们。但推理时的串行深度 = 输出长度。这就是自回归税，也是为什么解码是每个LLM的延迟瓶颈。

### 损失——移位一位

给定词元`[t1, t2, t3, t4]`：

- 输入：`[t1, t2, t3]`
- 目标：`[t2, t3, t4]`

对于每个位置`i`，计算`-log P(target_i | inputs[:i+1])`。求和。这是整个序列的交叉熵。

你听说过的每个transformer LM都在这个损失上训练。预训练、微调、SFT——相同的损失，不同的数据。

### 解码策略

训练之后，采样选择比人们想象的更重要。

| 方法 | 作用 | 何时使用 |
|--------|--------------|-------------|
| Greedy（贪婪） | 每一步取argmax | 确定性任务，代码补全 |
| Temperature（温度） | 将logits除以T，采样 | 创意任务，T越高=多样性越大 |
| Top-k | 仅从top-k个词元中采样 | 消除低概率尾部 |
| Top-p（核采样） | 从累积概率≥p的最小集合中采样 | 2020+默认；适应分布形状 |
| Min-p | 保留`p > min_p * max_p`的词元 | 2024+；比top-p更好地拒绝长尾 |
| Speculative decoding | 草稿模型提出N个词元，大模型验证 | 相同质量下2–3倍延迟降低 |

在2026年，min-p + 温度0.7是开源权重模型的合理默认值。Speculative decoding是任何生产推理栈的基本要求。

### "GPT配方"成功的原因

1. **仅解码器。** 无编码器开销。每层一次attention + FFN。
2. **扩展。** 124M → 1.5B → 175B → 万亿级。Chinchilla缩放法则（第13课）告诉你如何分配计算量。
3. **上下文学习。** 约6B–13B时涌现。模型可以在不微调的情况下遵循少样本示例。
4. **RLHF。** 对人类偏好的后训练将原始预训练文本转化为聊天助手。
5. **Pre-norm + RoPE + SwiGLU。** 大规模下的稳定训练。

自GPT-2以来，核心架构没有太大变化。所有有趣的事情都发生在数据、规模和后训练方面。

## 动手实践

### 第1步：因果掩码

见`code/main.py`。一行代码：

```python
def causal_mask(n):
    return [[0.0 if j <= i else float("-inf") for j in range(n)] for i in range(n)]
```

在softmax之前将其添加到注意力得分中。这就是整个机制。

### 第2步：一个2层GPT风格模型

堆叠两个解码器模块（掩蔽的self-attention + FFN，无交叉注意力）。添加词元嵌入、位置编码和解嵌入（与词元嵌入矩阵共享——这是自GPT-2以来的标准技巧）。

### 第3步：端到端的下一词元预测

在20词元的玩具词汇表上，在每个位置产生logits。计算与移位一位目标的交叉熵损失。没有梯度——这是前向传播的合理性检查。

### 第4步：采样

实现贪婪、温度、top-k、top-p、min-p。在固定提示上运行每种方法并比较输出。一个采样函数只需10行。

## 使用场景

PyTorch，2026年惯用法：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer  # 导入因果LM和分词器
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")  # 加载模型
tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")  # 加载分词器

prompt = "Attention is all you need because"  # 输入提示
inputs = tok(prompt, return_tensors="pt")  # 分词并转为PyTorch张量
out = model.generate(  # 自回归生成
    **inputs,
    max_new_tokens=64,  # 最大生成词元数
    temperature=0.7,  # 温度参数
    top_p=0.9,  # 核采样参数
    do_sample=True,  # 启用采样
)
print(tok.decode(out[0]))  # 解码并打印输出

在底层，`generate()`运行前向传播，获取最终位置的logits，采样下一个词元，追加，然后重复。每个生产级LLM推理栈（vLLM、TensorRT-LLM、llama.cpp、Ollama、MLX）都实现了相同的循环，并进行了大量优化——批处理预填充、连续批处理、KV缓存分页、speculative decoding。

**GPT vs BERT，各一行：** GPT预测`P(x_t | x_{<t})`。BERT预测`P(x_masked | x_unmasked)`。损失决定了模型是否可以生成。

## 交付

见`outputs/skill-sampling-tuner.md`。该技能为新的生成任务选择采样参数，并标记何时需要确定性解码。

## 关键术语

| 术语 | 人们说的 | 实际含义 |
|------|-----------------|-----------------------|
| Causal mask（因果掩码） | "三角形" | 上三角`-inf`矩阵，添加到注意力得分中，使得位置`i`只能看到位置`≤ i`。 |
| Next-token prediction（下一个词元预测） | "损失" | 在每个位置上，模型分布与真实下一个词元的交叉熵。 |
| Autoregressive（自回归） | "一次生成一个" | 将输出作为输入反馈；仅在训练时并行，生成时不行。 |
| Logits | "softmax之前的得分" | LM头在softmax之前的原始输出；采样在这些输出上进行。 |
| Temperature（温度） | "创造力旋钮" | 将logits除以T；T→0 = 贪婪，T→∞ = 均匀。 |
| Top-p | "核采样" | 将分布截断为求和≥p的最小集合；从剩余部分中采样。 |
| Min-p | "比top-p更好" | 保留`p ≥ min_p × max_p`的词元；根据分布的尖锐程度调整截止点。 |
| Speculative decoding | "草稿+验证" | 廉价模型提出N个词元；大模型并行验证。 |
| Teacher forcing | "训练技巧" | 在训练期间，输入真实的先前词元，而不是模型的预测。每个seq2seq LM的标准做法。 |

## 延伸阅读

- [Radford et al. (2018). Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) — GPT-1。
- [Radford et al. (2019). Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — GPT-2。
- [Brown et al. (2020). Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) — GPT-3和上下文学习。
- [Leviathan, Kalman, Matias (2023). Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) — spec解码论文。
- [HuggingFace `modeling_llama.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py) — 规范因果LM参考代码。



---

# 07-transformers-deep-dive/08-t5-bart-encoder-decoder

# T5、BART——编码器-解码器模型

> 编码器理解。解码器生成。把它们放回一起，你就得到了一个为输入→输出任务构建的模型：翻译、摘要、改写、转录。

**类型：** 学习
**语言：** Python
**前置知识：** 阶段7·05（完整Transformer），阶段7·06（BERT），阶段7·07（GPT）
**时间：** ~45分钟

## 问题背景

仅解码器的GPT和仅编码器的BERT各自为不同的目标精简了2017年的架构。但许多任务天然就是输入-输出的：

- 翻译：英语→法语。
- 摘要：5,000词元的文章→200词元的摘要。
- 语音识别：音频词元→文本词元。
- 结构化提取：散文→JSON。

对于这些任务，编码器-解码器是最合适的。编码器产生源的密集表示。解码器生成输出，在每一步交叉关注该表示。训练是输出端的移位一位。与GPT相同的损失，只是以编码器输出为条件。

两篇论文定义了现代剧本：

1. **T5**（Raffel et al. 2019）。"Text-to-Text Transfer Transformer。"每个NLP任务被重新定义为文本输入、文本输出。单一架构、单一词汇表、单一损失。在掩蔽跨度预测（在输入中破坏跨度，在输出中解码它们）上预训练。
2. **BART**（Lewis et al. 2019）。"Bidirectional and Auto-Regressive Transformer。"去噪自编码器：以多种方式破坏输入（打乱、掩蔽、删除、旋转），要求解码器重建原始内容。

2026年，编码器-解码器格式在输入结构重要的地方仍然存在：

- Whisper（语音→文本）。
- Google的翻译栈。
- 一些具有独特上下文和编辑结构的代码补全/修复模型。
- Flan-T5及其变体用于结构化推理任务。

仅解码器赢得了聚光灯，但编码器-解码器从未消失。

## 核心概念

![带有交叉注意力的编码器-解码器](../assets/encoder-decoder.svg)

### 前向循环

```
源词元 ─▶ 编码器 ─▶ (N_src, d_model)  ──┐
                                          │
目标词元 ─▶ 解码器模块                    │
            ├─▶ 带掩码的self-attention    │
            ├─▶ 交叉注意力 ◀──────────────┘
            └─▶ FFN
           ↓
         下一个词元logits
```

关键：编码器每个输入运行一次。解码器自回归运行，但在每一步交叉关注*相同的*编码器输出。缓存编码器输出对于长输入来说是一个免费的加速。

### T5预训练——跨度破坏

随机选择输入的跨度（平均长度3个词元，总计15%）。用唯一哨兵替换每个跨度：`<extra_id_0>`、`<extra_id_1>`等。解码器只输出带有哨兵前缀的被破坏跨度：

```
源：      The quick <extra_id_0> fox jumps <extra_id_1> dog
目标：    <extra_id_0> brown <extra_id_1> over the lazy
```

比预测整个序列更廉价的信号。在T5论文的消融实验中，与MLM（BERT）和前缀LM（UniLM）相比具有竞争力。

### BART预训练——多噪声去噪

BART尝试五种噪声函数：

1. 词元掩蔽。
2. 词元删除。
3. 文本填充（掩蔽一个跨度，解码器插入正确的长度）。
4. 句子排列。
5. 文档旋转。

文本填充 + 句子排列的组合产生了最佳下游数据。解码器始终重建原始内容。BART的输出是整个序列，而不仅仅是被破坏的跨度——因此预训练计算量高于T5。

### 推理

与GPT相同的自回归生成。适用贪婪/束搜索/top-p采样。束搜索（宽度4–5）是翻译和摘要的标准，因为输出分布比聊天更窄。

### 2026年如何选择各变体

| 任务 | 编码器-解码器？ | 原因 |
|------|------------------|-----|
| 翻译 | 通常是 | 清晰的源序列；固定输出分布；束搜索有效 |
| 语音转文本 | 是（Whisper） | 输入模态与输出不同；编码器塑造音频特征 |
| 聊天/推理 | 否，仅解码器 | 没有持续的"输入"—对话本身就是序列 |
| 代码补全 | 通常否 | 仅解码器与长上下文胜出；代码模型如Qwen 2.5 Coder是仅解码器 |
| 摘要 | 两者均可 | BART、PEGASUS击败了早期的仅解码器基线；现代仅解码器LLM与其相当 |
| 结构化提取 | 两者均可 | T5很干净，因为"文本→文本"能吸收任何输出格式 |

自~2022年以来的趋势：仅解码器接管了编码器-解码器曾经拥有的任务，因为（a）经过指令微调的仅解码器LLM通过提示可以泛化到任何任务，（b）一种架构比两种更容易扩展，（c）RLHF假设了解码器。编码器-解码器在输入模态不同（语音、图像）或束搜索质量重要时仍然存在。

## 动手实践

见`code/main.py`。我们为玩具语料库实现T5风格的跨度破坏——这是本课中最有用的一件，因为它出现在自那以后的每个编码器-解码器预训练方案中。

### 第1步：跨度破坏

```python
def corrupt_spans(tokens, mask_rate=0.15, mean_span=3.0, rng=None):
    """选择总长度约为mask_rate个词元的跨度。返回(破坏的输入, 目标)。"""
    n = len(tokens)  # 词元数量
    n_mask = max(1, int(n * mask_rate))  # 需要掩蔽的词元数
    n_spans = max(1, int(round(n_mask / mean_span)))  # 跨度数
    ...
```

目标格式是T5约定：`<sent0> span0 <sent1> span1 ...`。破坏的输入将未改变的词元与跨度位置处的哨兵词元交错排列。

### 第2步：验证往返

给定破坏的输入和目标，重建原始句子。如果你的破坏是可逆的，前向传播就是良好定义的。这是一个合理性检查——真正的训练从不这样做，但这个测试很廉价，并且能捕捉到跨度记账中的差一错误。

### 第3步：BART噪声化

五个函数：`token_mask`、`token_delete`、`text_infill`、`sentence_permute`、`document_rotate`。组合其中两个并展示结果。

## 使用场景

HuggingFace参考：

```python
from transformers import T5ForConditionalGeneration, T5Tokenizer  # 导入T5模型和分词器
tok = T5Tokenizer.from_pretrained("google/flan-t5-base")  # 加载分词器
model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-base")  # 加载Flan-T5模型

inputs = tok("translate English to French: Attention is all you need.", return_tensors="pt")  # 分词
out = model.generate(**inputs, max_new_tokens=32)  # 使用束搜索生成
print(tok.decode(out[0], skip_special_tokens=True))  # 解码输出

T5技巧：任务名称放入输入文本。同一个模型处理数十个任务，因为每个任务都是文本输入、文本输出。2026年，这种模式已被指令微调的仅解码器模型泛化，但T5首先将其规范化。

## 交付

见`outputs/skill-seq2seq-picker.md`。该技能根据输入输出结构、延迟和质量目标，为新任务在编码器-解码器和仅解码器之间进行选择。

## 关键术语

| 术语 | 人们说的 | 实际含义 |
|------|-----------------|-----------------------|
| Encoder-decoder（编码器-解码器） | "Seq2seq transformer" | 两个堆栈：用于输入的双向编码器，用于输出的带有交叉注意力的因果解码器。 |
| Cross-attention（交叉注意力） | "源与目标对话的地方" | 解码器的Q × 编码器的K/V。编码器信息进入解码器的唯一地方。 |
| Span corruption（跨度破坏） | "T5的预训练技巧" | 用哨兵词元替换随机跨度；解码器输出跨度内容。 |
| Denoising objective（去噪目标） | "BART的游戏" | 对输入应用噪声函数，训练解码器重建干净的序列。 |
| Sentinel token（哨兵词元） | "`<extra_id_N>`占位符" | 标记源中破坏的跨度并在目标中重新标记它们的特殊词元。 |
| Flan | "指令微调的T5" | 在>1,800个任务上微调的T5；使编码器-解码器在指令遵循方面具有竞争力。 |
| Beam search（束搜索） | "解码策略" | 每一步保留top-k个部分序列；翻译/摘要的标准方法。 |
| Teacher forcing | "训练时输入" | 在训练期间，将真实的先前输出词元输入解码器，而不是采样的词元。 |

## 延伸阅读

- [Raffel et al. (2019). Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683) — T5。
- [Lewis et al. (2019). BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension](https://arxiv.org/abs/1910.13461) — BART。
- [Chung et al. (2022). Scaling Instruction-Finetuned Language Models](https://arxiv.org/abs/2210.11416) — Flan-T5。
- [Radford et al. (2022). Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356) — Whisper，2026年规范的编码器-解码器。
- [HuggingFace `modeling_t5.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/t5/modeling_t5.py) — 参考实现。



---

# 07-transformers-deep-dive/09-vision-transformers

# Vision Transformers (ViT)

> 图像是补丁的网格。句子是词元的网格。同一个transformer处理两者。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段7·05（完整Transformer），阶段4·03（CNN），阶段4·14（Vision Transformers介绍）
**时间：** ~45分钟

## 问题背景

2020年之前，计算机视觉意味着卷积。ImageNet、COCO和检测基准上的每个SOTA都使用CNN骨干。Transformer是为语言准备的。

Dosovitskiy et al.（2020）——"An Image is Worth 16x16 Words"——展示了你可以完全去掉卷积。将图像切片为固定大小的补丁，将每个补丁线性投影到嵌入中，将序列输入普通的transformer编码器。在足够的规模（ImageNet-21k预训练或更大）下，ViT达到或超过基于ResNet的模型。

ViT是2026年更广泛模式的开始：一种架构，多种模态。Whisper将音频词元化。ViT将图像词元化。机器人学中有动作词元。视频中有像素词元。Transformer不在乎——给它一个序列，它就能学习。

到2026年，ViT及其后代（DeiT、Swin、DINOv2、ViT-22B、SAM 3）拥有大部分视觉领域。CNN在边缘设备和延迟敏感任务上仍然胜出。其他所有地方都在栈中某处有一个ViT。

## 核心概念

![图像→补丁→词元→transformer](../assets/vit.svg)

### 第1步——分块

将`H × W × C`图像分割为`N × (P·P·C)`的扁平补丁序列。典型设置：`224 × 224`图像，`16 × 16`补丁→每个768值的196个补丁。

```
图像 (224, 224, 3) → 14 × 14 网格的 16x16x3 补丁 → 196 个长度为 768 的向量
```

补丁大小是杠杆。更小的补丁=更多词元，更好分辨率，二次注意力成本。更大的补丁=更粗糙，更便宜。

### 第2步——线性嵌入

一个学习的矩阵将每个扁平补丁投影到`d_model`。等价于卷积核大小`P`且步长`P`的卷积。在PyTorch中，这实际上就是`nn.Conv2d(C, d_model, kernel_size=P, stride=P)`——一个2行实现。

### 第3步——前置`[CLS]`词元，添加位置嵌入

- 前置一个可学习的`[CLS]`词元。其最终隐藏状态是用于分类的图像表示。
- 添加可学习的位置嵌入（ViT原始版）或2D sinusoidal（后来的变体）。
- 在2024+，RoPE扩展到2D用于位置，有时没有显式嵌入。

### 第4步——标准transformer编码器

堆叠L个模块：`LayerNorm → Self-Attention → + → LayerNorm → MLP → +`。与BERT相同。没有视觉特定层。这是论文的教学要点。

### 第5步——输出头

用于分类：取`[CLS]`隐藏状态→线性→softmax。对于DINOv2或SAM，丢弃`[CLS]`，直接使用补丁嵌入。

### 重要的变体

| 模型 | 年份 | 变化 |
|-------|------|--------|
| ViT | 2020 | 原始版本。固定补丁大小，完整的全局注意力。 |
| DeiT | 2021 | 蒸馏；仅在ImageNet-1k上可训练。 |
| Swin | 2021 | 具有移位窗口的分层结构。固定了次二次成本。 |
| DINOv2 | 2023 | 自监督（无标签）。最好的通用视觉特征。 |
| ViT-22B | 2023 | 22B参数；缩放法则适用。 |
| SigLIP | 2023 | ViT + 语言配对，sigmoid对比损失。 |
| SAM 3 | 2025 | 分割一切；ViT-Large + 可提示的掩码解码器。 |

### 为什么花了些时间

ViT需要*大量*数据才能匹配CNN，因为它没有CNN的归纳偏置（平移不变性、局部性）。如果没有>1亿张标记图像或强大的自监督预训练，CNN在相同计算量下仍然胜出。DeiT在2021年用蒸馏技巧解决了这个问题；DINOv2在2023年用自监督永久解决了这个问题。

## 动手实践

见`code/main.py`。纯stdlib的分块+线性嵌入+合理性检查。没有训练——任何实际规模的ViT都需要PyTorch和数小时的GPU时间。

### 第1步：假图像

一个24 × 24 RGB图像，表示为`(R, G, B)`元组的行列表。我们使用6×6补丁→16个补丁，每个108维嵌入向量。

### 第2步：分块

```python
def patchify(image, P):
    H = len(image)  # 图像高度
    W = len(image[0])  # 图像宽度
    patches = []  # 补丁列表
    for i in range(0, H, P):  # 按行遍历
        for j in range(0, W, P):  # 按列遍历
            patch = []  # 当前补丁
            for di in range(P):  # 补丁内行
                for dj in range(P):  # 补丁内列
                    patch.extend(image[i + di][j + dj])  # 展平像素值
            patches.append(patch)  # 添加到补丁列表
    return patches
```

光栅顺序：按行主序遍历网格。每个ViT都使用这种顺序。

### 第3步：线性嵌入

将每个扁平补丁乘以随机`(patch_flat_size, d_model)`矩阵。验证在前置`[CLS]`后输出形状为`(N_patches + 1, d_model)`。

### 第4步：计算实际ViT的参数数量

打印ViT-Base的参数数量：12层，12头，d=768，patch=16。与ResNet-50（~25M）比较。ViT-Base约为~86M。ViT-Large约为~307M。ViT-Huge约为~632M。

## 使用场景

```python
from transformers import ViTImageProcessor, ViTModel  # 导入ViT图像处理器和模型
import torch
from PIL import Image  # 导入PIL图像处理库

processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")  # 加载图像处理器
model = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")  # 加载ViT模型

img = Image.open("cat.jpg")  # 打开图像
inputs = processor(img, return_tensors="pt")  # 预处理：调整大小、归一化、分块
out = model(**inputs).last_hidden_state   # (1, 197, 768): [CLS] + 196 patches
cls_emb = out[:, 0]                       # 取[CLS]词元作为图像表示

**DINOv2嵌入是2026年图像特征的默认选择。** 冻结骨干，训练一个小头。适用于分类、检索、检测、字幕生成。Meta的DINOv2检查点在每个非文本视觉任务上都优于CLIP。

**补丁大小选择。** 小型模型使用16×16（ViT-B/16）。密集预测（分割）使用8×8或14×14（SAM、DINOv2）。非常大的模型使用14×14。

## 交付

见`outputs/skill-vit-configurator.md`。该技能根据数据集大小、分辨率和计算预算为新的视觉任务选择ViT变体和补丁大小。

## 关键术语

| 术语 | 人们说的 | 实际含义 |
|------|-----------------|-----------------------|
| Patch（补丁） | "视觉transformer的词元" | 图像中`P × P × C`区域的扁平像素值向量。 |
| Patchify（分块） | "切割+展平" | 将图像切成不重叠的补丁，将每个补丁展平为向量。 |
| `[CLS]` token（`[CLS]`词元） | "图像摘要" | 前置的可学习词元；其最终嵌入是图像表示。 |
| Inductive bias（归纳偏置） | "模型假设了什么" | ViT比CNN更少的先验；需要更多数据来弥补差距。 |
| DINOv2 | "自监督ViT" | 使用图像增强+动量教师在没有标签的情况下训练。2026年最好的通用图像特征。 |
| SigLIP | "CLIP的继任者" | 使用sigmoid对比损失训练的ViT + 文本编码器；在相同计算量下优于CLIP。 |
| Swin | "窗口化ViT" | 具有局部注意力+移位窗口的分层ViT；次二次复杂度。 |
| Register tokens（寄存器词元） | "2023年的技巧" | 一些额外的可学习词元，吸收注意力汇；改善DINOv2特征。 |

## 延伸阅读

- [Dosovitskiy et al. (2020). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) — ViT论文。
- [Touvron et al. (2021). Training data-efficient image transformers & distillation through attention](https://arxiv.org/abs/2012.12877) — DeiT。
- [Liu et al. (2021). Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030) — Swin。
- [Oquab et al. (2023). DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193) — DINOv2。
- [Darcet et al. (2023). Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588) — DINOv2的寄存器词元修复。



---

# 07-transformers-deep-dive/10-audio-transformers-whisper

# 音频Transformer——Whisper架构

> 音频是频率随时间变化的图像。Whisper是一个吃梅尔频谱图并说出文本的ViT。

**类型：** 学习
**语言：** Python
**前置知识：** 阶段7·05（完整Transformer），阶段7·08（编码器-解码器），阶段7·09（ViT）
**时间：** ~45分钟

## 问题背景

在Whisper（OpenAI，Radford et al. 2022）之前，最先进的自动语音识别（ASR）意味着wav2vec 2.0和HuBERT——自监督特征提取器加上微调头。高质量，昂贵的数据管道，领域脆弱。多语言语音识别需要为每个语系单独训练模型。

Whisper做出了三个赌注：

1. **在所有数据上训练。** 从互联网上抓取的680,000小时弱标注音频，涵盖97种语言。没有干净的学术语料库。没有音素标签。
2. **多任务单模型。** 一个解码器通过任务词元在转录、翻译、语音活动检测、语言ID和时间戳上联合训练。
3. **标准编码器-解码器transformer。** 编码器使用log-mel频谱图。解码器自回归生成文本词元。没有声码器，没有CTC，没有HMM。

结果：Whisper large-v3在口音、噪声和零干净标注数据的语言上都很鲁棒。它是2026年每个开源语音助手和大多数商业语音助手的默认语音前端。

## 核心概念

![Whisper流水线：音频→mel→编码器→解码器→文本](../assets/whisper.svg)

### 第1步——重采样+加窗

16 kHz音频。裁剪/填充到30秒。计算log-mel频谱图：80个mel频率槽，10 ms步长→约3,000帧×80个特征。这是Whisper看到的"输入图像"。

### 第2步——卷积茎

两个Conv1D层，核3，步长2，将3,000帧减少到1,500。在不增加大量参数的情况下将序列长度减半。

### 第3步——编码器

一个24层（large版本）的transformer编码器，处理1,500个时间步。Sinusoidal位置编码，self-attention，GELU FFN。产生1,500 × 1,280的隐藏状态。

### 第4步——解码器

一个24层transformer解码器。它自回归地从BPE词汇表生成词元，该词汇表是GPT-2词汇表加上一些音频特定的特殊词元的超集。

### 第5步——任务词元

解码器提示以控制词元开头，告诉模型要做什么：

```
<|startoftranscript|>  <|en|>  <|transcribe|>  <|0.00|>
```

或

```
<|startoftranscript|>  <|fr|>  <|translate|>   <|0.00|>
```

模型在这个约定上训练。通过前缀控制任务。这是2026年指令微调在语音领域的等价物。

### 第6步——输出

束搜索（宽度5），带有对数概率阈值。当`<|notimestamps|>`词元不存在时，每0.02秒预测一次时间戳。

### Whisper各尺寸

| 模型 | 参数 | 层数 | d_model | 头数 | VRAM (fp16) |
|-------|--------|--------|---------|-------|-------------|
| Tiny | 39M | 4 | 384 | 6 | ~1 GB |
| Base | 74M | 6 | 512 | 8 | ~1 GB |
| Small | 244M | 12 | 768 | 12 | ~2 GB |
| Medium | 769M | 24 | 1024 | 16 | ~5 GB |
| Large | 1550M | 32 | 1280 | 20 | ~10 GB |
| Large-v3 | 1550M | 32 | 1280 | 20 | ~10 GB |
| Large-v3-turbo | 809M | 32 | 1280 | 20 | ~6 GB（4层解码器） |

Large-v3-turbo（2024）将解码器从32层减少到4层。解码速度快8倍，WER回归<1点。这种解码速度的解锁是为什么Whisper-turbo是2026年实时语音代理的默认选择。

### Whisper不做的事

- 无说话人日志（谁在说话）。需要配合pyannote使用。
- 无原生实时流式传输——30秒窗口是固定的。现代封装（`faster-whisper`、`WhisperX`）通过VAD+重叠实现流式传输。
- 无超过30秒的长格式上下文，需要外部分块。在实践中效果良好，因为人类语音很少需要长距离上下文进行转录。

### 2026年格局

| 任务 | 模型 | 备注 |
|------|-------|-------|
| 英语ASR | Whisper-turbo, Moonshine | Moonshine在边缘设备上快4倍 |
| 多语言ASR | Whisper-large-v3 | 97种语言 |
| 流式ASR | faster-whisper + VAD | 可实现150 ms延迟目标 |
| TTS | Piper, XTTS-v2, Kokoro | 编码器-解码器模式，但Whisper形状 |
| 音频+语言 | AudioLM, SeamlessM4T | 一个transformer中的文本词元+音频词元 |

## 动手实践

见`code/main.py`。我们不训练Whisper——我们构建log-mel频谱图流水线+任务词元提示格式化器。这些是你在生产中实际接触的部分。

### 第1步：合成音频

生成1秒440 Hz的正弦波，16 kHz采样率。16,000个样本。

### 第2步：Log-mel频谱图（简化版）

完整的mel频谱图需要FFT。我们做一个简化的帧+每帧能量版本，展示流水线而不需要`librosa`：

```python
def frame_signal(x, frame_size=400, hop=160):
    frames = []  # 帧列表
    for start in range(0, len(x) - frame_size + 1, hop):  # 以hop步长滑动窗口
        frames.append(x[start:start + frame_size])  # 提取当前帧
    return frames
```

帧=25 ms，步长=10 ms。与Whisper的加窗匹配。每帧能量在教学中代表mel频率槽。

### 第3步：填充到30秒

Whisper始终处理30秒的块。将频谱图填充（或裁剪）到3,000帧。

### 第4步：构建提示词元

```python
def whisper_prompt(lang="en", task="transcribe", timestamps=True):
    tokens = ["<|startoftranscript|>", f"<|{lang}|>", f"<|{task}|>"]  # 起始词元
    if not timestamps:  # 如果不需要时间戳
        tokens.append("<|notimestamps|>")  # 添加无时间戳词元
    return tokens
```

这就是整个任务控制接口。一个4词元的前缀。

## 使用场景

```python
import whisper  # 导入Whisper ASR库
model = whisper.load_model("large-v3-turbo")  # 加载Whisper模型
result = model.transcribe("meeting.wav", language="en", task="transcribe")  # 转录音频文件
print(result["text"])  # 打印文本
print(result["segments"][0]["start"], result["segments"][0]["end"])  # 打印时间戳

更快，OpenAI兼容：

```python
from faster_whisper import WhisperModel  # 导入faster-whisper（CTranslate2加速版）
model = WhisperModel("large-v3-turbo", compute_type="int8_float16")  # 加载量化模型，使用INT8+FP16混合精度
segments, info = model.transcribe("meeting.wav", vad_filter=True)  # 带VAD的转录
for s in segments:  # 遍历每个转录片段
    print(f"{s.start:.2f} - {s.end:.2f}: {s.text}")  # 打印分段文本

**2026年何时选择Whisper：**

- 用一个模型进行多语言ASR。
- 噪声、多样化音频的鲁棒转录。
- 研究/原型ASR——最快的起点。

**何时选择其他方案：**

- 边缘设备上的超低延迟流式传输——Moonshine在相同质量下击败Whisper。
- 需要<200 ms的实时对话AI——专用流式ASR。
- 说话人日志——Whisper不做这个；需要配合pyannote。

## 交付

见`outputs/skill-asr-configurator.md`。该技能为新的语音应用选择ASR模型、解码参数和预处理流水线。

## 关键术语

| 术语 | 人们说的 | 实际含义 |
|------|-----------------|-----------------------|
| Mel spectrogram（梅尔频谱图） | "音频图像" | 2D表示：一个轴上的频率槽，另一个轴上的时间帧；每个单元格的对数能量。 |
| Log-mel | "Whisper看到的" | 通过对数处理的梅尔频谱图；近似人类对响度的感知。 |
| Frame（帧） | "一个时间切片" | 25 ms的样本窗口；以10 ms步长重叠。 |
| Task token（任务词元） | "语音的提示前缀" | 解码器提示中的特殊词元，如`<|transcribe|>` / `<|translate|>`。 |
| Voice activity detection（VAD） | "找到语音" | 在ASR之前去除静音的网关；大幅降低成本。 |
| CTC | "连接主义时间分类" | 经典ASR损失，用于无对齐训练；Whisper不使用它。 |
| Whisper-turbo | "小解码器，完整编码器" | large-v3编码器+4层解码器；解码速度快8倍。 |
| Faster-whisper | "生产级封装" | CTranslate2重实现；int8量化；比OpenAI参考实现快4倍。 |

## 延伸阅读

- [Radford et al. (2022). Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356) — Whisper论文。
- [OpenAI Whisper repo](https://github.com/openai/whisper) — 参考代码+模型权重。阅读`whisper/model.py`以在约400行中自上而下地看到Conv1D茎+编码器+解码器。
- [OpenAI Whisper — `whisper/decoding.py`](https://github.com/openai/whisper/blob/main/whisper/decoding.py) — 第5-6步中描述的束搜索+任务词元逻辑在此处；500行，完全可读。
- [Baevski et al. (2020). wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations](https://arxiv.org/abs/2006.11477) — 前身；在某些设置中仍然是SOTA特征。
- [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) — 生产级封装，比参考实现快4倍。
- [Jia et al. (2024). Moonshine: Speech Recognition for Live Transcription and Voice Commands](https://arxiv.org/abs/2410.15608) — 2024年边缘友好的ASR，Whisper形状但更小。
- [HuggingFace blog — "Fine-Tune Whisper For Multilingual ASR with 🤗 Transformers"](https://huggingface.co/blog/fine-tune-whisper) — 规范微调配方，包括梅尔频谱图预处理器和词元-时间戳处理。
- [HuggingFace `modeling_whisper.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/whisper/modeling_whisper.py) — 完整实现（编码器、解码器、交叉注意力、生成），与此课架构图对应。



---

# 07-transformers-deep-dive/11-mixture-of-experts

# 混合专家模型 (MoE)

> 一个稠密70B transformer对每个词元激活每个参数。一个671B MoE每个词元只激活37B，并在每个基准测试上击败它。稀疏性是十年来最重要的扩展思想。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段7·05（完整Transformer），阶段7·07（GPT）
**时间：** ~45分钟

## 问题背景

稠密transformer在推理时的FLOPs等于其参数量（正向传播乘以2）。扩展稠密模型时，每个词元都要支付全部账单。到2024年，前沿模型遇到了计算墙：要变得明显地更智能，每个词元需要指数级更多的FLOPs。

混合专家模型打破了这种联系。将每个FFN替换为`E`个独立专家+一个路由器，每个词元选择`k`个专家。总参数 = `E × FFN_size`。每个词元的激活参数 = `k × FFN_size`。2026年的典型配置：`E=256`，`k=8`。存储随`E`扩展，计算随`k`扩展。

2026年的前沿几乎全部是MoE：DeepSeek-V3（671B总参数/37B激活）、Mixtral 8×22B、Qwen2.5-MoE、Llama 4、Kimi K2、gpt-oss。在Artificial Analysis的独立排行榜上，前10名开源模型全部是MoE。

## 核心概念

![MoE层：路由器为每个词元从E个专家中选择k个](../assets/moe.svg)

### FFN替换

稠密transformer模块：

```
h = x + attn(norm(x))
h = h + FFN(norm(h))
```

MoE模块：

```
h = x + attn(norm(x))
scores = router(norm(h))              # (N_tokens, E)
top_k = argmax_k(scores)              # 每个词元选择k个(E中的)
h = h + sum_{e in top_k}(
        gate(scores[e]) * Expert_e(norm(h))
    )
```

每个专家是一个独立的FFN（通常是SwiGLU）。路由器是一个单线性层。每个词元选择自己的`k`个专家，并获取其输出的门控混合。

### 负载均衡问题

如果路由器将90%的词元送到专家3，其他专家就会挨饿。尝试了三种修复方法：

1. **辅助负载均衡损失**（Switch Transformer、Mixtral）。添加与专家使用方差成比例的惩罚。有效，但增加了一个超参数和第二个梯度信号。
2. **专家容量+词元丢弃**（早期Switch）。每个专家最多处理`C × N/E`个词元；溢出的词元跳过该层。损害质量。
3. **无辅助损失均衡**（DeepSeek-V3）。添加一个学习的每专家偏置，偏移路由器的top-k选择。在训练损失之外更新偏置。对主目标没有惩罚。2024年的重大突破。

DeepSeek-V3的方法：每个训练步骤后，对每个专家，检查其使用率是否高于或低于目标。将偏置调整`±γ`。选择使用`scores + bias`。用于门控的专家概率是原始的`scores`，不变。将路由与表达解耦。

### 共享专家

DeepSeek-V2/V3还将专家分为*共享*和*路由*。每个词元通过所有共享专家。路由专家通过top-k选择。共享专家捕捉通用知识；路由专家专门化。V3运行1个共享专家加上top-8的256个路由专家。

### 细粒度专家

经典MoE（GShard、Switch）：每个专家宽度与完整FFN相同。`E`很小（8–64），`k`很小（1–2）。

现代细粒度MoE（DeepSeek-V3、Qwen-MoE）：每个专家更窄（1/8 FFN大小）。`E`很大（256+），`k`更大（8+）。相同的总参数，但组合扩展快得多。`C(256, 8) = 400万亿`种可能的每个词元"专家"。质量提高，延迟保持不变。

### 成本概况

每个词元，每层：

| 配置 | 每个词元激活参数 | 总参数 |
|--------|-----------------------|--------------|
| Mixtral 8×22B | ~39B | 141B |
| Llama 3 70B（稠密） | 70B | 70B |
| DeepSeek-V3 | 37B | 671B |
| Kimi K2 (MoE) | ~32B | 1T |

DeepSeek-V3在几乎每个基准测试上都击败了Llama 3 70B（稠密），同时每个词元使用的**激活FLOPs更少**。更多参数=更多知识。更多激活FLOPs=每个词元更多计算。MoE将它们解耦。

### 代价：内存

无论哪些专家被激活，所有专家都驻留在GPU上。671B模型需要约1.3 TB的fp16权重的VRAM。前沿MoE部署需要专家并行——在GPU间分片专家，在网络间路由词元。延迟由all-to-all通信主导，而不是矩阵乘法。

## 动手实践

见`code/main.py`。一个纯stdlib中的紧凑MoE层，包含：

- `n_experts=8`个SwiGLU风格的专家（每个一个线性层，用于演示）
- top-k=2路由
- softmax归一化门控权重
- 通过每专家偏置实现的无辅助损失均衡

### 第1步：路由器

```python
def route(hidden, W_router, top_k, bias):
    scores = [sum(h * w for h, w in zip(hidden, W_router[e])) for e in range(len(W_router))]  # 计算每个专家的得分
    biased = [s + b for s, b in zip(scores, bias)]  # 添加偏置
    top_idx = sorted(range(len(biased)), key=lambda i: -biased[i])[:top_k]  # 选择top-k
    # 对所选专家的原始得分进行softmax
    chosen = [scores[i] for i in top_idx]  # 获取所选专家的原始得分
    m = max(chosen)  # 找到最大值用于数值稳定性
    exps = [math.exp(c - m) for c in chosen]  # 取指数
    s = sum(exps)  # 求和
    gates = [e / s for e in exps]  # 归一化为概率
    return top_idx, gates
```

偏置影响选择，不影响门控权重。这是DeepSeek-V3的技巧——偏置纠正负载不均衡而不影响模型的预测。

### 第2步：将100个词元通过路由器运行

跟踪哪些专家被触发的频率。没有偏置时，使用是偏斜的。使用偏置更新循环（对过度使用的专家`-γ`，对使用不足的专家`+γ`），使用率在几次迭代后收敛到均匀分布。

### 第3步：参数计数比较

打印MoE配置的"稠密等价"参数。DeepSeek-V3形状：256路由+1共享，8个激活，d_model=7168。总参数数量惊人。激活参数数量是稠密Llama 3 70B的七分之一。

## 使用场景

HuggingFace加载：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer  # 导入HuggingFace工具
model = AutoModelForCausalLM.from_pretrained("mistralai/Mixtral-8x22B-v0.1")  # 加载Mixtral MoE模型
```

2026年生产推理：vLLM原生支持MoE路由。SGLang具有最快的专家并行路径。两者都自动处理top-k选择和专家并行。

**何时选择MoE：**
- 你希望以更低的每个词元推理成本获得前沿质量。
- 你有VRAM/专家并行基础设施。
- 你的工作负载是词元密集型（聊天、代码）而非上下文密集型（长文档）。

**何时不选择MoE：**
- 边缘部署——你为任何激活FLOP支付全部存储成本。
- 延迟关键的单用户服务——专家路由增加开销。
- 小型模型（<7B）——MoE的质量优势只在超过某个计算阈值（约6B激活参数）时出现。

## 交付

见`outputs/skill-moe-configurator.md`。该技能根据参数预算、训练词元和部署目标，为新的MoE选择E、k和共享专家布局。

## 关键术语

| 术语 | 人们说的 | 实际含义 |
|------|-----------------|-----------------------|
| Expert（专家） | "众多FFN之一" | 独立的前馈网络；专用于FFN计算稀疏切片的参数。 |
| Router（路由器） | "门控" | 一个极小的线性层，对每个词元与每个专家进行评分；top-k选择。 |
| Top-k routing | "每个词元k个激活专家" | 每个词元的FFN计算经过恰好k个专家，按门控加权。 |
| Auxiliary loss（辅助损失） | "负载均衡惩罚" | 惩罚偏斜专家使用的额外损失项。 |
| Auxiliary-loss-free（无辅助损失） | "DeepSeek-V3的技巧" | 通过在路由器选择上增加每专家偏置来均衡；无需额外梯度。 |
| Shared expert（共享专家） | "始终开启" | 每个词元都通过的额外专家；捕捉通用知识。 |
| Expert parallelism（专家并行） | "按专家分片" | 将不同专家分布到不同GPU；通过网络路由词元。 |
| Sparsity（稀疏性） | "激活参数<总参数" | 比率`k × expert_size / (E × expert_size)`；DeepSeek-V3约为37/671 ≈ 5.5%。 |

## 延伸阅读

- [Shazeer et al. (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538) — 这个想法。
- [Fedus, Zoph, Shazeer (2022). Switch Transformer: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961) — Switch，经典MoE。
- [Jiang et al. (2024). Mixtral of Experts](https://arxiv.org/abs/2401.04088) — Mixtral 8×7B。
- [DeepSeek-AI (2024). DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) — MLA + 无辅助损失MoE + MTP。
- [Wang et al. (2024). Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664) — 基于偏置均衡的论文。
- [Dai et al. (2024). DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066) — 本课路由器使用的细粒度+共享专家拆分。
- [Kim et al. (2022). DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training](https://arxiv.org/abs/2201.05596) — 原始共享专家论文。



---

# 07-transformers-deep-dive/12-kv-cache-flash-attention

# KV缓存、Flash Attention与推理优化

> 训练是并行的且受FLOP限制。推理是串行的且受内存限制。不同的瓶颈，不同的技巧。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段7·02（Self-Attention），阶段7·05（完整Transformer），阶段7·07（GPT）
**时间：** ~75分钟

## 问题背景

朴素的自动回归解码器生成`N`个词元需要`O(N²)`工作量：每一步它都要重新计算整个前缀上的注意力。对于一个4K词元的响应，这是1600万次注意力操作，其中大部分是冗余的。前缀词元的每个隐藏状态一旦计算出就是确定性的——你只需要运行新词元的查询，与之前所有内容的缓存key和value进行比较。

除此之外，注意力本身需要移动大量数据。标准注意力实体化了一个N×N得分矩阵、N×d softmax输出、N×d最终输出——对HBM的读写太多。当N≥2K时，注意力在成为FLOP瓶颈之前就已经成为内存瓶颈。经典的注意力内核将现代GPU的利用率降低4–10倍。

两个优化，均来自Dao et al.，将前沿推理从"慢"推向了"快"：

1. **KV缓存。** 存储每个前缀词元的K和V向量。每个新词元的注意力是一次查询与缓存key的比较。推理从`O(N²)`降低到每生成步`O(N)`。
2. **Flash Attention。** 分块注意力计算，使得完整的N×N矩阵从不触及HBM。整个softmax + matmul在SRAM中完成。在A100上加速2–4倍；在H100上使用FP8加速5–10倍。

到2026年，两者都已普及。每个生产推理栈（vLLM、TensorRT-LLM、SGLang、llama.cpp）都假设它们存在。每个前沿模型都启用了Flash Attention。

## 核心概念

![KV缓存增长和Flash Attention分块](../assets/kv-cache-flash-attn.svg)

### KV缓存数学

每解码器层，每词元，每头：

```
bytes_per_token_per_layer = 2 * d_head * dtype_size
                          ^
                          K 和 V
```

对于一个具有32层、32头、d_head=128、fp16的7B模型：

```
每层每词元 = 2 * 128 * 2 = 512 字节
每词元（32层）= 16 KB
每32K上下文 = 512 MB
```

对于Llama 3 70B（80层，d_head=128，GQA有8个KV头）：

```
每层每词元 = 2 * 8 * 128 * 2 = 4096 字节（4 KB）
每32K上下文 = 10.4 GB
```

那10GB就是为什么Llama 3 70B在128K上下文下，即使批次大小为1，也需要大部分40 GB的A100用于KV缓存。

**GQA是KV缓存的胜利。** 具有64个头的MHA将是32 GB。MLA压缩得更进一步。

### Flash Attention——分块技巧

标准注意力：

```
S = Q @ K^T          (HBM读取, N×N, HBM写入)
P = softmax(S)       (HBM读取, HBM写入)
O = P @ V            (HBM读取, HBM写入)
```

三次HBM往返。在H100上，HBM带宽为3 TB/s；SRAM为30 TB/s。每次HBM往返都是一种10倍减速，相比于将所有内容保持在片上。

Flash Attention：

```
for each block of Q (tile size ~128 × 128):
    load Q_tile into SRAM
    for each block of K, V:
        load K_tile, V_tile into SRAM
        compute S_tile = Q_tile @ K_tile^T     (SRAM)
        running softmax aggregation             (SRAM)
        accumulate into O_tile                  (SRAM)
    write O_tile to HBM
```

每个tile一次HBM往返。总内存占用从`O(N²)`下降到`O(N)`。反向传播从前向传播中重新计算一些值而不是存储它们——又一个内存胜利。

**数值技巧。** 运行中softmax在tile之间维护`(max, sum)`，使得最终归一化是精确的。这不是近似——Flash Attention计算与标准注意力位一致的结果（除了fp16非结合性）。

**版本演进：**

| 版本 | 年份 | 关键变化 | 在参考硬件上的加速 |
|---------|------|-----------|-------------------------------|
| Flash 1 | 2022 | 分块SRAM内核 | A100上2× |
| Flash 2 | 2023 | 更好的并行性，因果优先排序 | A100上3× |
| Flash 3 | 2024 | Hopper异步，FP8 | H100上1.5–2×（约740 TFLOPs FP16） |
| Flash 4 | 2026 | Blackwell 5阶段流水线，软件exp2 | 推理优先（最初仅前向） |

Flash 4发布时仅支持前向传播。训练仍使用Flash 3。Flash 4的GQA和varlen支持正在等待中（2026年年中）。

### Speculative decoding——另一个延迟胜利

廉价模型提出N个词元。大模型并行验证所有N个。如果验证接受了k个词元，你为k次生成支付了1次大模型前向传播的成本。典型k=3–5（代码和散文）。

2026年默认选择：
- **EAGLE 2 / Medusa。** 集成草稿头，共享验证器的隐藏状态。2–3倍加速，无质量损失。
- **使用草稿模型的Speculative decoding。** 在消费级硬件上2–4倍加速。
- **Lookahead decoding。** Jacobi迭代；不需要草稿模型。小众但免费。

### 连续批处理

经典批处理推理：等待最慢的序列完成，然后启动新批次。当短响应提前完成时浪费GPU。

连续批处理（首先在Orca中推出，现在在vLLM、TensorRT-LLM、SGLang中）：一旦旧请求完成，就将新请求交换到批次中。典型聊天工作负载5–10倍吞吐量增益。

### PagedAttention——KV缓存作为虚拟内存

vLLM的头条功能。KV缓存以16词元块分配；页表将逻辑位置映射到物理块。让你在并行样本之间共享KV（束搜索、并行采样）、为提示缓存热交换前缀，以及整理内存碎片。比朴素连续分配提升4倍吞吐量。

## 动手实践

见`code/main.py`。我们实现：

1. 一个朴素的`O(N²)`增量解码器。
2. 一个`O(N)` KV缓存解码器。
3. 一个分块softmax，模拟Flash Attention的运行中最大值算法。

### 第1步：KV缓存

```python
class KVCache:
    def __init__(self, n_layers, n_heads, d_head):
        self.K = [[[] for _ in range(n_heads)] for _ in range(n_layers)]  # 每层每头的key列表
        self.V = [[[] for _ in range(n_heads)] for _ in range(n_layers)]  # 每层每头的value列表

    def append(self, layer, head, k, v):
        self.K[layer][head].append(k)  # 追加key
        self.V[layer][head].append(v)  # 追加value

    def read(self, layer, head):
        return self.K[layer][head], self.V[layer][head]  # 读取缓存
```

简单：保持每个词元的K、V向量在每层每头的列表中增长。

### 第2步：分块softmax

```python
def tiled_softmax_dot(q, K, V, tile=4):
    """Flash-attention风格的softmax(qK^T)V，使用运行中最大值/求和。"""
    m = float("-inf")  # 当前最大值
    s = 0.0  # 当前总指数和
    out = [0.0] * len(V[0])  # 输出向量
    for start in range(0, len(K), tile):  # 逐块处理K
        k_block = K[start:start + tile]  # K的当前块
        v_block = V[start:start + tile]  # V的当前块
        scores = [sum(qi * ki for qi, ki in zip(q, k)) for k in k_block]  # 计算点积得分
        new_m = max(m, *scores)  # 更新最大值
        exp_old = math.exp(m - new_m) if m != float("-inf") else 0.0  # 旧最大值的缩放指数
        exp_new = [math.exp(sc - new_m) for sc in scores]  # 新得分的指数
        s = s * exp_old + sum(exp_new)  # 更新总指数和
        for j in range(len(out)):
            out[j] = out[j] * exp_old + sum(e * v[j] for e, v in zip(exp_new, v_block))  # 累加输出
        m = new_m  # 更新最大值
    return [o / s for o in out]  # 归一化输出
```

一次性计算与`softmax(qK) V`位一致输出，但任何时候工作集都是一个`tile × d_head`块，而不是完整的`N × d_head`。

### 第3步：在100词元生成上比较朴素解码与缓存解码

计数注意力操作。朴素：`O(N²)` = 5050。缓存：`O(N)` = 100。代码打印两者。

## 使用场景

```python
# HuggingFace transformers自动在仅解码器generate()上启用KV缓存。
from transformers import AutoModelForCausalLM  # 导入HuggingFace因果LM
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B",
    attn_implementation="flash_attention_2",  # 使用Flash Attention 2/3加速
    torch_dtype="bfloat16",  # 使用bfloat16精度
)
# generate()自动使用KV缓存
```

vLLM生产使用：

```bash
pip install vllm  # 安装vLLM推理框架
vllm serve meta-llama/Llama-3.1-70B-Instruct \  # 启动模型服务
    --tensor-parallel-size 4 \  # 使用4张GPU进行张量并行
    --max-model-len 32768 \  # 设置最大上下文长度
    --enable-prefix-caching \  # 启用前缀缓存（共享提示复用）
    --kv-cache-dtype fp8  # 使用FP8量化KV缓存节省显存
```

跨请求的前缀缓存是2026年的一个重大胜利——相同的系统提示、少样本示例或长上下文文档在调用之间重用KV。对于具有重复工具提示的代理工作负载，前缀缓存通常带来5倍吞吐量增益。

## 交付

见`outputs/skill-inference-optimizer.md`。该技能为新的推理部署选择注意力实现、KV缓存策略、量化和speculative decoding。

## 关键术语

| 术语 | 人们说的 | 实际含义 |
|------|-----------------|-----------------------|
| KV cache（KV缓存） | "让解码变快的技巧" | 存储的每个前缀词元的K和V；新查询关注它们而不是重新计算。 |
| HBM | "GPU主内存" | 高带宽内存；H100上80 GB，B200上192 GB。约3 TB/s带宽。 |
| SRAM | "片上内存" | 每SM快速内存，H100上约256 KB每SM。约30 TB/s带宽。 |
| Flash Attention | "分块注意力内核" | 计算注意力而不在HBM中实体化N×N矩阵。 |
| Continuous batching（连续批处理） | "无等待批处理" | 交换完成的序列出去，新序列进来，而不耗尽批次。 |
| PagedAttention | "vLLM的头条" | KV缓存以带有页表的固定块分配；消除碎片。 |
| Prefix caching（前缀缓存） | "重用长提示" | 跨请求缓存共享前缀的KV；代理的重要成本削减。 |
| Speculative decoding | "草稿+验证" | 廉价草稿模型提出词元；大模型一次验证k个。 |

## 延伸阅读

- [Dao et al. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) — Flash 1。
- [Dao (2023). FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691) — Flash 2。
- [Shah et al. (2024). FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608) — Flash 3。
- [FlashAttention-4 release notes (Dao-AILab, 2026)](https://github.com/Dao-AILab/flash-attention) — Blackwell 5阶段流水线和软件exp2技巧；阅读仓库README了解本课提到的仅前向发布注意事项。
- [Kwon et al. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — vLLM论文。
- [Leviathan et al. (2023). Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) — spec解码。
- [Li et al. (2024). EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077) — EAGLE-1/2论文，针对本课引用的集成草稿方法。
- [Cai et al. (2024). Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774) — 与EAGLE一起被引用的Medusa方法。
- [vLLM docs — PagedAttention](https://docs.vllm.ai/en/latest/design/kernel/paged_attention.html) — 关于16词元块和页表设计的规范深度解析。



---

# 07-transformers-deep-dive/13-scaling-laws

# 缩放法则

> 2020年Kaplan论文说：更大的模型，更低的损失。2022年Hoffmann论文说：你训练不足。计算量分配到两个桶——参数和词元——而分配并不显而易见。

**类型：** 学习
**语言：** Python
**前置知识：** 阶段7·05（完整Transformer），阶段7·07（GPT）
**时间：** ~45分钟

## 问题背景

当你拥有C FLOPs的训练计算量并想要最好的模型时，你面对两个旋钮：

1. **多少参数（N）？** 更大的模型，更高的容量。
2. **多少训练词元（D）？** 更多的数据，更好地利用容量。

FLOPs大致按`6 × N × D`缩放。你可以推高N降低D，或者推高D降低N。哪个更好？

2022年之前，答案是"推高N。" GPT-3（2020）是175B参数，在约300B词元上训练。每个参数约1.7个词元的比率。Kaplan缩放法则支持这一点。

Hoffmann et al.（2022）训练了一小组名为Chinchilla的模型，发现了不同的结果：最优比率更接近**每个参数20个词元**。GPT-3被欠训练10倍。Chinchilla（70B参数，1.4T词元）在2.5倍更低的推理成本下，在每个基准测试上都击败了GPT-3（175B，300B词元）。

2026年是Chinchilla的世界——但有一个重要的转折。Llama 3 8B在15万亿词元上训练，每个参数1,875个词元的比率。比Chinchilla最优多94倍。对于将被大规模使用的模型，推理成本比训练成本更重要，因此在更小的可部署规模上进行过训练（超过Chinchilla）是2026年的默认做法。

## 核心概念

![Chinchilla曲线：各种N/D比率下损失与计算量的关系](../assets/scaling-laws.svg)

### Hoffmann定律

从Chinchilla论文中，损失遵循：

```
L(N, D) = A / N^α + B / D^β + E
```

- `N` = 参数（非嵌入）。
- `D` = 训练词元。
- `α ≈ 0.34`，`β ≈ 0.28`（大致对称）。
- `E ≈ 1.69`，不可约损失上限。
- `A ≈ 406`，`B ≈ 411`。

随着缩放，两个项相互权衡。在固定计算量（C = 6ND）下对`N`求导并求解：

```
N_opt ≈ 0.6 × (C/6)^0.5
D_opt ≈ 0.6 × (C/6)^0.5
D_opt / N_opt ≈ 20
```

计算最优：每个参数20个词元。

### 为什么仍然过训练

Chinchilla最优最小化了每训练FLOP的训练损失。但你只支付一次训练成本；推理成本是永久的。

对于一个每月服务一万亿词元的聊天机器人，推理主导总成本。Llama的方法：训练更小，更久。8B在15T词元上是深度推理优化的：

- 适合消费级GPU。
- 延迟是70B Chinchilla最优的一小部分。
- 质量对大多数任务来说足够接近。

DeepMind 2024年的论文（"Over-training is the new optimal"）形式化了这一点。对于推理主导的工作负载，正确的比率更接近每个参数100–500个词元，取决于服务量。

### 涌现与平滑性

有观点认为：某些能力（算术、多步推理、思维链遵循）在某个规模下突然"涌现"。

Schaeffer et al.（2023）认为这是一个测量伪影：涌现指标使用不连续的评分（精确匹配、阈值准确率），隐藏了底层logits的平滑改进。连续指标（交叉熵）显示平滑曲线。

2026年的共识是：基于连续损失的预测是可靠的。基准测试的跳跃通常是评分器伪影。根据连续指标规划预算。

### 2026年的图景

缩放法则仍然有效，但：

| 因素 | 变化方式 |
|--------|-------------|
| 数据质量 | 策划"好"词元（Phi风格）将曲线移动>2倍有效计算量 |
| MoE | 总参数与激活FLOPs解耦；每激活FLOP的缩放法则 |
| 后训练 | 某些能力（指令遵循、代码）通过SFT+RLHF比预训练改变更多 |
| 多模态 | 图像+文本词元一起缩放；每种模态有单独的曲线 |
| 合成数据 | 模型生成训练数据；有效计算量可以复合增长 |

Muon优化器（Kimi Moonlight, 2024）在匹配数据下显示出约2倍于AdamW的有效计算增益。2026年一些训练运行默认使用Muon。改变了缩放法则中的绝对常数，而不是其形状。

## 动手实践

见`code/main.py`。我们实现Chinchilla损失方程，并在几个计算预算下求解计算最优的`(N, D)`。

### 第1步：Chinchilla损失

```python
def chinchilla_loss(N, D, A=406.4, B=410.7, alpha=0.34, beta=0.28, E=1.69):
    return A / N ** alpha + B / D ** beta + E  # Chinchilla损失公式
```

在固定`C = 6ND`下，将`L`绘制为`(N, D)`上的等高线。找到最小值。

### 第2步：计算最优前沿

对于从`1e17`到`1e25` FLOPs的计算预算，找到在`6ND = C`约束下最小化损失的`(N, D)`。验证比率`D/N ≈ 20`。

### 第3步：过训练成本

计算训练一个10倍小的模型（最优N的1/10，最优D的10倍）所支付的额外损失。报告作为交换的推理FLOP节省（与N成比例）。

### 第4步：与真实模型比较

输入GPT-3、Chinchilla、Llama 3 8B、DeepSeek-V3（激活参数）的已知`(N, D)`对，比较预测损失与报告损失。

## 使用场景

你不太可能自己训练一个前沿模型。但缩放法则告诉你：

1. **你的微调是否有足够的数据。** 如果任务特定数据低于基础模型每个参数20个词元，预期会出现某个损失下限的饱和。
2. **是否选择更大的基础模型。** 如果你把所有预算花在推理上，宁愿选择更小、训练更久的模型。
3. **收益在哪里递减。** 超过1000倍Chinchilla最优，对数损失变化变成噪声。

**2026年的研究方向：**

- **数据受限体制。** 网络有有限数量的高质量词元（英语过滤后约5–10万亿）。前沿预训练正在接近这个上限。合成数据、多语言、多模态和RLHF规模微调是下一个杠杆。
- **计算量倍增技巧。** Muon优化器、MoE、更好的数据策划——每个都改变了绝对常数，而不是渐近线。
- **RL的缩放法则。** 未解决问题。早期证据表明RL样本中存在幂律，但指数与预训练非常不同。

## 交付

见`outputs/skill-training-budget-estimator.md`。该技能根据计算预算、部署约束和目标损失，为新的训练运行选择`(N, D, hours, GPU)`。

## 关键术语

| 术语 | 人们说的 | 实际含义 |
|------|-----------------|-----------------------|
| Parameters (N) | "模型大小" | 非嵌入权重数量；决定容量。 |
| Tokens (D) | "训练数据" | 看到的训练词元数量；决定参数的使用程度。 |
| Compute (C) | "花费的FLOPs" | 对于标准transformer，约为`6 × N × D`。 |
| Chinchilla-optimal | "D/N ≈ 20" | 最小化每FLOP预训练损失的比率。 |
| Over-training | "超过Chinchilla" | 花费额外的训练FLOPs以节省推理FLOPs；D/N >> 20。 |
| Irreducible loss（不可约损失） | "下限" | 缩放法则中的`E`项；数据本身的熵。 |
| Emergent capability（涌现能力） | "在规模下的突然跳跃" | 通常是一个评分器伪影；连续损失是平滑的。 |
| Effective compute（有效计算量） | "训练效率倍增器" | 更好的数据/优化器/架构放大了每个FLOP的收益。 |

## 延伸阅读

- [Kaplan et al. (2020). Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) — 第一个缩放法则论文；训练不足。
- [Hoffmann et al. (2022). Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) — Chinchilla。
- [Schaeffer et al. (2023). Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004) — 涌现作为测量伪影。
- [Sardana, Frankle (2024). Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws](https://arxiv.org/abs/2401.00448) — 为什么Llama的过训练对其工作负载是正确的。
- [Jordan et al. (2024). Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/) — 2倍计算倍增器。



---

# 07-transformers-deep-dive/14-build-a-transformer-capstone

# 从头构建Transformer——结业项目

> 十三课。一个模型。没有捷径。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段7·01到13。不要跳过。
**时间：** ~120分钟

## 问题背景

你已经读了每篇论文。你已经实现了attention、多头拆分、位置编码、编码器和解码器模块、BERT和GPT损失、MoE、KV缓存。现在让它们在一个真实任务上协同工作。

结业项目：端到端训练一个小型仅解码器transformer，在字符级语言建模任务上。它阅读莎士比亚。它生成新的莎士比亚。它小到可以在笔记本上在10分钟内训练。它足够正确，以至于换用更大的数据集和更长的训练就能得到一个真正的LM。

这是课程的"nanoGPT"。它不是原创的——Karpathy 2023年的nanoGPT教程是每个学生至少写一次的标准参考实现。我们采用其形状并根据我们所涵盖的内容重新调整。

## 核心概念

![从头构建transformer模块图](../assets/capstone.svg)

架构，注释版：

```
输入词元 (B, N)
   │
   ▼
词元嵌入 + 位置嵌入  ◀── 第04课（RoPE可选）
   │
   ▼
┌──── 模块 × L ────────────────────┐
│  RMSNorm                          │  ◀── 第05课
│  MultiHeadAttention (causal)      │  ◀── 第03课 + 07课（因果掩码）
│  residual                         │
│  RMSNorm                          │
│  SwiGLU FFN                       │  ◀── 第05课
│  residual                         │
└────────────────────────────────── ┘
   │
   ▼
最终 RMSNorm
   │
   ▼
lm_head（与词元嵌入共享）
   │
   ▼
logits (B, N, V)
   │
   ▼
移位一位交叉熵            ◀── 第07课
```

### 我们交付的内容

- `GPTConfig` — 一个地方配置所有超参数。
- `MultiHeadAttention` — 因果、批处理、带有可选的Flash风格路径（PyTorch的`scaled_dot_product_attention`）。
- `SwiGLUFFN` — 现代FFN。
- `Block` — pre-norm，残差包裹的attention + FFN。
- `GPT` — 嵌入、堆叠模块、LM头、generate()。
- 使用AdamW、余弦LR、梯度裁剪的训练循环。
- 在莎士比亚文本上的字符级分词器。

### 我们不交付的内容

- RoPE — 在第04课中概念上实现。这里我们使用学习的位置嵌入以保持简单。练习要求你替换为RoPE。
- 生成期间的KV缓存 — 每个生成步重新计算整个前缀上的注意力。更慢但更简单。练习要求你添加KV缓存。
- Flash Attention — PyTorch 2.0+在输入匹配时自动调度；我们使用`F.scaled_dot_product_attention`。
- MoE — 每个模块单个FFN。你在第11课中看到了MoE。

### 目标指标

在Mac M2笔记本上，一个4层、4头、d_model=128的GPT在`tinyshakespeare.txt`上训练2,000步：

- 训练损失从约4.2（随机）收敛到约1.5，大约需要6分钟。
- 采样输出看起来像莎士比亚形状：古语词、换行、像"ROMEO:"这样的专有名词出现。
- 验证损失（保留的最后10%文本）紧跟踪训练损失；在这个规模/预算下没有过拟合。

## 动手实践

本课使用PyTorch。安装`torch`（CPU版本即可）。见`code/main.py`。脚本处理：

- 下载`tinyshakespeare.txt`（如果缺失）或读取本地副本。
- 字节级字符分词器。
- 90/10的训练/验证拆分。
- 在支持的硬件上使用bf16 autocast的训练循环。
- 训练完成后采样。

### 第1步：数据

```python
text = open("tinyshakespeare.txt").read()  # 读取文本
chars = sorted(set(text))  # 获取所有唯一字符
stoi = {c: i for i, c in enumerate(chars)}  # 字符到索引的映射
itos = {i: c for c, i in stoi.items()}  # 索引到字符的映射
encode = lambda s: [stoi[c] for c in s]  # 编码函数：字符串到索引列表
decode = lambda xs: "".join(itos[x] for x in xs)  # 解码函数：索引列表到字符串
```

65个唯一字符。极小词汇表。适合4字节的vocab_size。没有BPE，没有分词器的麻烦。

### 第2步：模型

见`code/main.py`。模块是第05课的教科书——pre-norm、RMSNorm、SwiGLU、因果MHA。4/4/128的参数数量：约800K。

### 第3步：训练循环

获取随机批次的长度为256的词元窗口。前向传播。移位一位交叉熵。反向传播。AdamW步。记录。重复。

```python
for step in range(max_steps):  # 训练循环
    x, y = get_batch("train")  # 获取训练批次（输入和目标）
    logits = model(x)  # 前向传播，计算所有位置的logits
    loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))  # 计算交叉熵损失
    loss.backward()  # 反向传播计算梯度
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 梯度裁剪，防止梯度爆炸
    opt.step()  # 更新参数
    opt.zero_grad()  # 清零梯度
```

### 第4步：采样

给定一个提示，重复前向传播、从top-p logits中采样、追加、继续。在500个词元后停止。

### 第5步：读取输出

2,000步后：

```
ROMEO:
Away and mild will not thy friend, that thou shalt wit:
The chief that well shame and hath been his friends,
...
```

不是莎士比亚。但看起来像莎士比亚。对于约800K参数和笔记本电脑上的6分钟来说，这是一个明确的胜利。

## 使用场景

这个结业项目是一个参考架构。将其交付为真实产品的三个扩展：

1. **替换分词器。** 使用BPE（例如`tiktoken.get_encoding("cl100k_base")`）。词汇表大小从65跳到约50,000。模型容量需要相应扩展。
2. **在更大的语料库上训练。** 使用`OpenWebText`或`fineweb-edu`（HuggingFace）。单个A100上10B词元约需24小时，对125M参数的GPT。
3. **添加RoPE + KV缓存 + Flash Attention。** 下面的练习引导你完成每一个。

这最终成为一个生成流利英语的125M参数GPT。不是前沿模型。但相同的代码路径——只是更大——正是Karpathy、EleutherAI和Allen Institute在2026年训练研究检查点的方式。

## 交付

见`outputs/skill-transformer-review.md`。该技能对照所有13个先前课程的正确性审查从头构建的transformer实现。

## 关键术语

| 术语 | 人们说的 | 实际含义 |
|------|-----------------|-----------------------|
| nanoGPT | "Karpathy的教程仓库" | 最小仅解码器transformer训练代码，约300行；规范参考。 |
| tinyshakespeare | "标准玩具语料库" | 约1.1 MB文本；自2015年以来每个字符LM教程都使用它。 |
| Tied embeddings（共享嵌入） | "共享输入/输出矩阵" | LM头权重=词元嵌入矩阵的转置；节省参数，提高质量。 |
| bf16 autocast | "训练精度技巧" | 前向/反向在bf16中运行，优化器状态在fp32中；自2021年以来的标准。 |
| Gradient clipping（梯度裁剪） | "停止尖峰" | 将全局梯度范数上限设为1.0；防止训练爆炸。 |
| Cosine LR schedule（余弦LR调度） | "2020+默认" | LR线性上升（预热），然后按余弦形状衰减到峰值的10%。 |
| MFU | "模型FLOP利用率" | 实际FLOPs / 理论峰值；2026年稠密40%、MoE 30%是不错的表现。 |
| Val loss（验证损失） | "保留损失" | 模型从未见过的数据上的交叉熵；过拟合检测器。 |

## 延伸阅读

- [The Annotated Transformer (Harvard NLP)](https://nlp.seas.harvard.edu/annotated-transformer/) — 经典带注释的实现。



---

# 07-transformers-deep-dive/15-attention-variants

# 注意力变体——滑动窗口、稀疏、差分

> 完整的注意力是一个圆。每个词元看到每个词元，内存为此付出代价。四种变体改变了圆的形状，并收回了一半成本。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段7·02（Self-Attention），阶段7·03（多头注意力），阶段7·12（KV缓存/Flash Attention）
**时间：** ~60分钟

## 问题背景

完整注意力在序列长度上花费`O(N²)`内存和`O(N²)`计算。对于一个128K上下文的Llama 3 70B，每层有160亿个注意力条目，乘以80层。Flash Attention（第12课）隐藏了`O(N²)`激活内存，但不改变算术成本——每个词元仍然关注每个其他词元。

三类变体改变了注意力矩阵本身的拓扑：

1. **滑动窗口注意力（SWA）。** 每个词元关注一个固定的邻居窗口，而不是整个前缀。内存和计算降为`O(N · W)`，其中`W`是窗口。Gemma 2/3、Mistral 7B的前几层、Phi-3-Long。
2. **稀疏/块注意力。** 只有选定的对`(i, j)`得到评分；其余被迫归零权重。Longformer、BigBird、OpenAI稀疏transformer。
3. **差分注意力。** 使用独立的Q/K投影计算两个注意力图，一个减去另一个。消除了将权重泄漏到前几个词元的"注意力汇"。微软的DIFF Transformer（2024）。

这些共存。2026年的前沿模型通常混合使用它们：大多数层是SWA-1024，每五层有一个全局全注意力，还有少数是清理检索的差分头。Gemma 3的5:1 SWA与全局比率是当前教科书的默认值。

## 核心概念

### 滑动窗口注意力（SWA）

位置`i`的每个查询只关注`[i - W, i]`（因果SWA）或`[i - W/2, i + W/2]`（双向）中的位置。窗口外的词元在得分矩阵中获得`-inf`。

```
完整因果：             滑动窗口（W=4）：
positions 0-7          positions 0-7, W=4
    0 1 2 3 4 5 6 7        0 1 2 3 4 5 6 7
0 | x                0 |  x
1 | x x              1 |  x x
2 | x x x            2 |  x x x
3 | x x x x          3 |  x x x x
4 | x x x x x        4 |    x x x x
5 | x x x x x x      5 |      x x x x
6 | x x x x x x x    6 |        x x x x
7 | x x x x x x x x  7 |          x x x x
```

对于`N = 8192`和`W = 1024`，得分矩阵在期望中有1024 × 8192个非零行——减少了8倍。

**KV缓存随SWA缩小。** 每层只需要保留最后`W`个词元的K和V。对于类似Gemma-3的配置（1024窗口，128K上下文），KV缓存减少128倍。

**质量成本。** 纯SWA transformer在长距离检索上存在困难。修复方法：将SWA层与全注意力层交错。Gemma 3使用5:1 SWA:全局。Mistral 7B使用了因果SWA堆栈，其中信息通过重叠窗口"向前流动"——每层将有效感受野扩展`W`，经过`L`层后，模型可以关注`L × W`个词元之前。

### 稀疏/块注意力

预先选择一个`N × N`稀疏模式。三种经典形状：

- **局部+步进（OpenAI稀疏transformer）。** 关注最后`W`个词元加上之前每`stride`个词元中的一个。以`O(N · sqrt(N))`计算量同时捕获局部和长距离。
- **Longformer / BigBird。** 局部窗口 + 少量全局词元（例如`[CLS]`），这些词元关注所有人并被所有人关注 + 随机稀疏连接。在匹配质量下实现2倍上下文经验。
- **原生稀疏注意力（DeepSeek, 2025）。** 学习哪些`(Q, K)`块重要；在内核级别跳过零块。与FlashAttention兼容。

稀疏注意力是一个内核工程故事。数学很简单（掩码得分矩阵）；收益来自于从不将零条目加载到SRAM中。FlashAttention-3和2026年的FlexAttention API使自定义稀疏模式在PyTorch中成为一等公民。

### 差分注意力（DIFF Transformer, 2024）

常规注意力有一个"注意力汇"问题：softmax强制每行求和为1，因此不想关注任何特定内容的词元将权重倾倒在第一个词元（或前几个）上。这窃取了本应用于真正内容的容量。

差分注意力通过计算**两个**注意力图并相减来修复：

```
A1 = softmax(Q1 K1^T / √d)
A2 = softmax(Q2 K2^T / √d)
DiffAttn = (A1 - λ · A2) V
```

其中`λ`是一个学习的标量（通常0.5–0.8）。A1捕获真实内容权重；A2捕获汇。减法消除汇，将权重重分配给相关词元。

报告的结果（微软2024）：困惑度降低5–10%，在相同训练长度下有效上下文增加1.5–2倍，大海捞针检索更清晰。

### 变体比较

| 变体 | 计算量 | KV缓存 | 与完整注意力相比的质量 | 生产使用 |
|---------|---------|----------|-----------------|----------------|
| Full attention（完整注意力） | O(N²) | 每层O(N) | 基线 | 每个模型的默认层 |
| SWA（窗口1024） | O(N·W) | 每层O(W) | -0.1 ppl，有全局层时良好 | Gemma 2/3, Phi-3-Long |
| 局部+步进稀疏 | O(N·√N) | 混合 | 与SWA相似 | OpenAI稀疏transformer, Longformer |
| BigBird（局部+全局+随机） | 约O(N) | 混合 | 在2×上下文中匹配合整 | 早期长上下文BERT |
| 原生稀疏（DeepSeek-V3.2） | O(N · active fraction) | O(N) | 在0.05 ppl内 | DeepSeek-V3.2, 2025 |
| 差分 | O(2·N²) | O(2N) | -5到-10% ppl | DIFF Transformer, 2026早期模型 |

## 动手实践

见`code/main.py`。我们实现一个因果掩码比较器，在玩具序列上并排显示完整、SWA、局部+步进和差分注意力。

### 第1步：完整因果掩码（基线）

```python
def causal_mask(n):
    return [[0.0 if j <= i else float("-inf") for j in range(n)] for i in range(n)]
```

第07课的基线。下三角；对角线以上权重为零。

### 第2步：滑动窗口因果掩码

```python
def swa_mask(n, window):
    M = [[float("-inf")] * n for _ in range(n)]  # 初始化为 -inf
    for i in range(n):
        lo = max(0, i - window + 1)  # 窗口左边界
        for j in range(lo, i + 1):  # 允许的位置
            M[i][j] = 0.0  # 允许关注
    return M
```

一个参数——`window`。当`window >= n`时，你恢复完整的因果注意力。当`window = 1`时，每个词元只关注自己。

### 第3步：局部+步进稀疏掩码

```python
def strided_mask(n, window, stride):
    M = [[float("-inf")] * n for _ in range(n)]  # 初始化为 -inf
    for i in range(n):
        lo = max(0, i - window + 1)  # 局部窗口左边界
        for j in range(lo, i + 1):  # 局部窗口内的位置
            M[i][j] = 0.0  # 允许关注
        for j in range(0, i + 1, stride):  # 每隔stride个位置
            M[i][j] = 0.0  # 也允许关注
    return M
```

密集局部窗口加上每隔`stride`个词元回到序列开始。感受野随着额外层数以对数步长增长。

### 第4步：差分注意力

```python
def diff_attention(Q1, K1, Q2, K2, V, lam):
    A1 = softmax_causal(Q1 @ K1.T / sqrt_d)  # 第一个注意力图
    A2 = softmax_causal(Q2 @ K2.T / sqrt_d)  # 第二个注意力图
    return (A1 - lam * A2) @ V  # 差分输出
```

两次注意力传播，用一个学习到的混合系数相减。在代码中我们比较单注意力与差分注意力的注意力汇热图，并观察汇的消失。

### 第5步：KV缓存大小

在`N = 131072`时打印每种变体的每层缓存大小。SWA和稀疏变体减少10–100倍。差分加倍。有意识地支付你的内存账单。

## 使用场景

2026年生产模式：

```python
from transformers import AutoModelForCausalLM
# Gemma 3混合SWA（window=1024）和全局层，比例为5:1。
model = AutoModelForCausalLM.from_pretrained("google/gemma-3-27b-it")
# print(model.config.sliding_window, model.config.layer_types)
```

PyTorch 2.5+中的FlexAttention接受一个掩码函数：

```python
from torch.nn.attention.flex_attention import flex_attention, create_block_mask  # 导入FlexAttention

def swa_pattern(b, h, q_idx, kv_idx):  # 定义滑动窗口掩码模式
    return (q_idx - kv_idx < 1024) & (q_idx >= kv_idx)  # 滑动窗口模式

mask = create_block_mask(swa_pattern, B=batch, H=heads, Q_LEN=n, KV_LEN=n)  # 创建块掩码
out = flex_attention(q, k, v, block_mask=mask)  # 使用自定义掩码的注意力

这编译为自定义Triton内核。对于常见模式，速度在FlashAttention-3的10%以内，而掩码函数是一个Python可调用对象。

**何时选择每种：**

- **纯完整注意力** — 每层最多约16K上下文，或当检索质量至关重要时。
- **SWA + 全局混合** — 长上下文（>32K），训练和推理受内存限制。32K以上的2026年默认。
- **稀疏块注意力** — 自定义内核，自定义模式。保留给专门工作负载（检索、音频）。
- **差分注意力** — 任何注意力汇污染造成影响的工作负载（长上下文RAG、大海捞针）。

## 交付

见`outputs/skill-attention-variant-picker.md`。该技能根据目标上下文长度、检索需求和训练/推理计算概况，为新模型选择注意力拓扑。

## 关键术语

| 术语 | 人们说的 | 实际含义 |
|------|-----------------|-----------------------|
| Sliding window attention (SWA) | "局部注意力" | 每个查询关注其最后`W`个词元；KV缓存缩小为`O(W)`。 |
| Effective receptive field（有效感受野） | "模型能看到多远" | 在`L`层SWA堆栈中，窗口为`W`时，最多`L × W`个词元。 |
| Longformer / BigBird | "局部+全局+随机" | 具有少量始终关注的全局词元的稀疏模式；早期长上下文方法。 |
| Native Sparse Attention（原生稀疏注意力） | "DeepSeek的内核技巧" | 学习块级稀疏性；在内核级别跳过零块，同时保持质量。 |
| Differential attention（差分注意力） | "两个图，一个相减" | DIFF Transformer：从第一个中减去学习到的`λ`乘以第二个注意力图，以消除注意力汇。 |
| Attention sink（注意力汇） | "权重泄漏到词元0" | Softmax归一化强制行求和为1；无信息的查询将权重倾倒在位置0。 |
| FlexAttention | "掩码即Python" | PyTorch 2.5+ API，将任意掩码函数编译为FlashAttention形状内核。 |
| Layer type mix（层类型混合） | "5:1 SWA对全局" | 在堆栈中交错稀疏和全注意力层，以较低内存保持质量。 |

## 延伸阅读

- [Beltagy, Peters, Cohan (2020). Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150) — 规范的滑动窗口+全局词元论文。
- [Zaheer et al. (2020). Big Bird: Transformers for Longer Sequences](https://arxiv.org/abs/2007.14062) — 局部+全局+随机。
- [Child et al. (2019). Generating Long Sequences with Sparse Transformers](https://arxiv.org/abs/1904.10509) — OpenAI的局部+步进模式。
- [Gemma Team (2024). Gemma 2: Improving Open Language Models at a Practical Size](https://arxiv.org/abs/2408.00118) — 1:1 SWA:全局混合。
- [Gemma Team (2025). Gemma 3 technical report](https://arxiv.org/abs/2503.19786) — 5:1混合，window=1024，现在是教科书默认。
- [Ye et al. (2024). Differential Transformer](https://arxiv.org/abs/2410.05258) — DIFF Transformer论文。
- [Yuan et al. (2025). Native Sparse Attention](https://arxiv.org/abs/2502.11089) — DeepSeek-V3.2的学习稀疏注意力。
- [PyTorch — FlexAttention blog and docs](https://pytorch.org/blog/flexattention/) — 使用部分中"掩码即可调用"模式的API参考。



---

# 07-transformers-deep-dive/16-speculative-decoding

# Speculative Decoding——草稿、验证、重复

> 自回归解码是串行的。每个词元等待前一个。Speculative decoding打破了链条：一个廉价模型草稿N个词元，昂贵模型在一次前向传播中验证所有N个。当草稿正确时，你为N次生成支付了一次大模型前向传播。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段7·07（GPT因果LM），阶段7·12（KV缓存和Flash Attention）
**时间：** ~60分钟

## 问题背景

一个70B LLM采样一个词元在H100上需要约30 ms。一个3B草稿模型需要约3 ms。如果我们让3B草稿提前5个词元，然后一次性运行70B*一次*来验证所有5个，总计是`5×3 + 30 = 45 ms`，最多接受5个词元——而直线生成是`5×30 = 150 ms`。这就是完整的speculative decoding主张：用少量额外的GPU内存（草稿模型）换取2–4倍更低的解码延迟。

这个技巧必须保持分布。Leviathan et al.（2023）以及Chen et al.同时引入的speculative sampling保证了输出序列与大模型自己生成的序列**同分布**。没有质量权衡。只是更快。

四个草稿-验证器对族主导了2026年推理：

1. **Vanilla speculative（Leviathan 2023）。** 单独的草稿模型（例如Llama 3 1B）+ 验证器（例如Llama 3 70B）。
2. **Medusa（Cai 2024）。** 验证器上的多个解码头并行预测位置`t+1..t+k`。没有单独的草稿模型。
3. **EAGLE家族（Li 2024, 2025）。** 重用验证器隐藏状态的轻量级草稿；接受率比vanilla更接近；典型3–4倍。
4. **Lookahead decoding（Fu 2024）。** Jacobi迭代；完全不需要草稿模型。自推测。小众但无依赖。

2026年每个生产推理栈默认提供speculative decoding。vLLM、TensorRT-LLM、SGLang和llama.cpp都至少支持vanilla + EAGLE-2。

## 核心概念

### 核心算法

给定一个验证器`M_q`和一个更便宜的草稿`M_p`：

1. 令`x_1..x_k`为已经解码的前缀。
2. **草稿**：使用`M_p`自回归地提出`d_{k+1}, d_{k+2}, ..., d_{k+N}`，使用草稿概率`p_1..p_N`。
3. **并行验证**：对`x_1..x_k, d_{k+1}, ..., d_{k+N}`运行一次`M_q`，得到位置`k+1..k+N+1`的验证器概率`q_1..q_{N+1}`。
4. **从左到右接受/拒绝每个草稿词元**：对每个`i`，以概率`min(1, q_i(d_i) / p_i(d_i))`接受。
5. 在位置`j`首次拒绝时：从"残差"分布`(q_j - p_j)_+`归一化后采样`t_j`。`j`之后的所有草稿被丢弃。
6. 在接受所有`N`个时：从`q_{N+1}`采样一个额外词元`t_{N+1}`（免费奖励词元）。

残差分布技巧是保持输出与`M_q`从零开始采样分布完全相同的数学洞见。

### 什么决定了加速

令`α` = 每个草稿词的期望接受率。令`c` = 草稿与验证器的成本比。每步：

- 朴素生成每个词元调用1次大模型。
- Speculative在`α`高时每`(1 - α^{N+1}) / (1 - α) ≈ 1/(1-α)`个词元调用1次大模型。

在`α = 0.75`和`N = 5`时的典型经验法则：大模型调用减少约3倍。草稿成本为5倍便宜。总墙钟时间下降约2.5倍。

**α取决于：**

- 草稿对验证器的近似程度。同家族/同训练数据显著提高α。
- 解码策略。贪婪草稿对贪婪验证器：α高。温度采样：更难匹配；接受率下降。
- 任务类型。代码和结构化输出接受更多（可预测）；自由形式创意写作接受较少。

### Medusa——无需草稿模型的草稿

Medusa用验证器上的额外输出头替换草稿模型。在位置`t`：

```
共享主干 → 隐藏状态 h_t
    ├── head_0: 预测 t+1 处的词元（标准LM头）
    ├── head_1: 预测 t+2 处的词元
    ├── head_2: 预测 t+3 处的词元
    ├── head_3: 预测 t+4 处的词元
```

每个头输出自己的logits。在推理时，你从每个头采样得到一个候选序列，然后使用树注意力方案进行一次前向传播验证，该方案同时考虑所有候选延续。

优点：没有第二个模型。缺点：增加了可训练参数；需要监督微调阶段（约1B词元）；接受率略低于使用良好草稿的vanilla speculative。

### EAGLE——通过重用隐藏状态实现更好的草稿

EAGLE-1/2/3（Li et al., 2024–2025）使草稿模型成为一个极小的transformer（通常1层），摄取验证器的最后一层隐藏状态。因为草稿看到了验证器的特征表示，其预测与验证器的输出分布强相关。接受率从约0.6（vanilla）攀升到0.85以上。

EAGLE-3（2025）添加了候选延续上的树搜索。vLLM和SGLang将EAGLE-2/3作为Llama 3/4和Qwen 3的默认spec路径。

### KV缓存操作

验证将`N`个草稿词元一次性输入验证器的前向传播中。这会将验证器的KV缓存扩展`N`个条目。如果某些草稿被拒绝，你必须将缓存回滚到接受的前缀长度。

生产实现（vLLM的`--speculative-model`、TensorRT-LLM的LookaheadDecoder）使用草稿KV缓冲区处理这个问题。先写入，接受时提交。概念上不难，但很繁琐。

## 动手实践

见`code/main.py`。我们实现核心speculative sampling算法（拒绝步骤+残差分布），包含：

- 一个"大模型"，在一个手工编码的分布上是确定性softmax（这样我们可以分析性地验证接受数学）。
- 一个"草稿模型"，是大模型的扰动版本。
- 一个接受/拒绝循环，产生与直接采样相同的边际分布。

### 第1步：拒绝步骤

```python
def accept_or_reject(q_prob, p_prob, draft_token, u):
    ratio = q_prob / p_prob if p_prob > 0 else float("inf")  # 计算比率
    return u < min(1.0, ratio)  # 以 min(1, q/p) 的概率接受
```

`u`是一个均匀随机数。`q_prob`是验证器对草稿词元的概率。`p_prob`是草稿模型的概率。Leviathan定理表明，这个伯努利决策，接着在拒绝时从残差中采样，精确地保持了验证器的分布。

### 第2步：残差分布

```python
def residual_dist(q, p):
    raw = [max(0.0, qi - pi) for qi, pi in zip(q, p)]  # 逐元素相减，负数截断为0
    s = sum(raw)  # 求和
    return [r / s for r in raw]  # 归一化
```

逐元素从`q`中减去`p`，将负值钳制为零，重新归一化。在任何拒绝时从此分布采样。

### 第3步：一个speculative步骤

```python
def spec_step(prefix, q_model, p_model, N, rng):
    drafts = []  # 草稿词元列表
    p_probs = []  # 草稿概率
    ctx = list(prefix)  # 上下文
    for _ in range(N):  # 生成N个草稿词元
        p_dist = p_model(ctx)  # 草稿模型预测
        d = sample(p_dist, rng)  # 采样
        drafts.append(d)
        p_probs.append(p_dist[d])
        ctx.append(d)

    q_dists = [q_model(prefix + drafts[:i]) for i in range(N + 1)]  # 验证器在每个位置

    for i, d in enumerate(drafts):  # 逐个验证
        u = rng.random()
        q_prob = q_dists[i][d]  # 验证器概率
        p_prob = p_probs[i]  # 草稿概率
        if u < min(1.0, q_prob / p_prob if p_prob > 0 else float("inf")):  # 接受检查
            prefix = prefix + [d]  # 接受
        else:
            res = residual_dist(q_dists[i], p_model(prefix))  # 残差分布
            prefix = prefix + [sample(res, rng)]  # 从残差采样
            return prefix
    prefix = prefix + [sample(q_dists[N], rng)]  # 全部接受，获得奖励词元
    return prefix
```

五个接受→一个奖励→六次词元在一次验证器传播中产生。

### 第4步：测量接受率

在变化的草稿质量水平上运行10,000个speculative步骤。绘制接受率与草稿和验证器分布之间的KL散度的关系图。你应该看到一个清晰的单调关系。

### 第5步：验证分布等价性

经验上：由speculative循环产生的词元直方图应该匹配直接从验证器采样的直方图。这就是Leviathan定理的实践。卡方检验确认在采样误差范围内。

## 使用场景

生产使用：

```bash
# 带EAGLE的vLLM
vllm serve meta-llama/Llama-3.1-70B-Instruct \  # 启动70B模型服务
    --speculative-model /models/llama-3.1-eagle-70b \  # 使用EAGLE草稿头
    --speculative-draft-tensor-parallel-size 1 \  # 草稿模型在单卡上运行
    --num-speculative-tokens 5  # 每次草稿5个候选词元

# 带vanilla草稿模型的vLLM
vllm serve meta-llama/Llama-3.1-70B-Instruct \  # 启动70B模型服务
    --speculative-model meta-llama/Llama-3.2-1B-Instruct \  # 使用1B草稿模型
    --num-speculative-tokens 5  # 每次草稿5个候选词元
```

截至2026年年中，TensorRT-LLM具有最快的Medusa路径。`faster-whisper`为Whisper-large包装了speculative decoding，使用一个小型草稿。

**选择草稿：**

| 策略 | 何时选择 | 加速 |
|----------|--------------|---------|
| Vanilla草稿（Llama家族的1B/3B） | 快速原型，无训练 | 1.8–2.3× |
| Medusa头 | 你可以微调验证器 | 2–3× |
| EAGLE-2 / 3 | 生产，最大速度 | 3–4× |
| Lookahead | 无草稿，无训练，无额外参数 | 1.3–1.6× |

**何时不使用spec-decode：**

- 1–5个词元的单序列生成。开销占主导。
- 极其创意/高温采样（α下降）。
- 内存受限的部署（草稿模型增加VRAM）。

## 交付

见`outputs/skill-spec-decode-picker.md`。该技能为新的推理工作负载选择speculative decoding策略（vanilla / Medusa / EAGLE / lookahead）和调优参数（N、草稿温度）。

## 关键术语

| 术语 | 人们说的 | 实际含义 |
|------|-----------------|-----------------------|
| Draft model（草稿模型） | "便宜的那个" | 提出候选词元的较小模型；通常比验证器便宜10–50倍。 |
| Verifier（验证器） | "大的那个" | 我们保持其分布的目标模型；每个speculative步骤运行一次。 |
| Acceptance rate (α)（接受率） | "草稿正确的频率" | 每个词元验证器接受草稿的概率。典型值0.7–0.9。 |
| Residual distribution（残差分布） | "拒绝时的回退" | 归一化的`(q - p)_+`；拒绝时从该分布采样保持验证器的分布。 |
| Bonus token（奖励词元） | "免费的那个" | 当所有N个草稿被接受时，从验证器的下一步分布中再采样一个。 |
| Medusa | "无草稿的speculative" | 验证器上的多个LM头并行预测位置t+1..t+k。 |
| EAGLE | "隐藏状态草稿" | 以验证器最后一层隐藏状态为条件的微型transformer草稿。 |
| Lookahead decoding | "Jacobi迭代" | 使用不动点迭代的自推测；无需草稿模型。 |
| Tree attention（树注意力） | "一次验证多个候选" | 同时考虑多个草稿延续的分支验证。 |
| KV rollback（KV回滚） | "撤销被拒绝的草稿" | 草稿KV缓冲区；接受时提交，拒绝时丢弃。 |

## 延伸阅读

- [Leviathan, Kalman, Matias (2023). Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) — 核心算法和等价定理。
- [Chen et al. (2023). Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318) — 同时引入；干净的伯努利拒绝证明。
- [Cai et al. (2024). Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774) — Medusa论文；树注意力验证。
- [Li et al. (2024). EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077) — EAGLE-1；隐藏状态条件草稿。
- [Li et al. (2024). EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](https://arxiv.org/abs/2406.16858) — EAGLE-2；动态树深度。
- [Li et al. (2025). EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840) — EAGLE-3。
- [Fu et al. (2024). Break the Sequential Dependency of LLM Inference Using Lookahead Decoding](https://arxiv.org/abs/2402.02057) — lookahead，无草稿方法。
- [vLLM docs — Speculative Decoding](https://docs.vllm.ai/en/latest/features/spec_decode.html) — 规范的集成所有四种策略的生产参考。
- [SafeAILab / EAGLE reference implementation](https://github.com/SafeAILab/EAGLE) — EAGLE-1/2/3的参考代码。
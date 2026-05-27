# 05-nlp-foundations-to-advanced/01-text-processing

# 文本处理 — 分词(Tokenization)、词干提取(Stemming)、词形还原(Lemmatization)

> 语言是连续的，模型是离散的，预处理是桥梁。

**类型:** 动手实践
**语言:** Python
**前置知识:** 阶段 2 · 14 (朴素贝叶斯)
**时长:** ~45 分钟

## 问题背景

模型无法读取 "The cats were running." 这样的文本，它只能读取整数。

每个 NLP 系统都从相同的三个问题开始：单词从哪里开始？单词的词根是什么？当 "run"、"running"、"ran" 在有助于理解时被视为相同，在不必要时被视为不同，该如何处理？

如果分词出错，模型就会从垃圾数据中学习。如果 tokenizer 将 `don't` 视为一个 token 而将 `do n't` 视为两个 token，训练分布就会分裂。如果 stemmer 将 `organization` 和 `organ` 压缩为相同的词干，主题建模就会失效。如果 lemmatizer 需要词性上下文但你没有传递，动词就会被当作名词处理。

本节课从头构建三个预处理原语，然后展示 NLTK 和 spaCy 如何完成相同的工作，让你看到各自的权衡。

## 核心概念

三种操作，各有其职责和失败模式。

![预处理流程：原始文本 → tokens → 词干或词根 → 模型](./assets/pipeline.svg)

**分词(Tokenization)** 将字符串拆分为 tokens。"Token" 是故意模糊的术语，因为合适的分词粒度取决于具体任务。经典 NLP 使用词级分词，transformer 使用子词分词，无空格分隔符的语言使用字符级分词。

**词干提取(Stemming)** 通过规则去除后缀。速度快、简单粗暴。`running -> run`。`organization -> organ`。第二个例子就是其失败模式。

**词形还原(Lemmatization)** 利用语法知识将单词还原为其词典形式。速度较慢，但更准确，需要查找表或形态分析器。`ran -> run`（需要知道 "ran" 是 "run" 的过去式）。`better -> good`（需要知道比较级形式）。

经验法则：当速度重要且可以容忍噪音时使用词干提取（如搜索索引、粗略分类）；当语义重要时使用词形还原（如问答系统、语义搜索、任何用户会阅读的内容）。

## 动手实践

### 第 1 步：基于正则表达式的词级 tokenizer

最简单的实用 tokenizer 根据非字母数字字符进行拆分，同时将标点符号保留为独立 token。虽然不是完美的最终方案，但只需一行代码即可运行。

```python
import re  # 导入正则表达式模块

def tokenize(text):
    # 按优先级匹配三种模式：带可选内部撇号的单词、纯数字、单个非字母数字字符
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[^\sA-Za-z0-9]", text)
```

三种模式按优先级顺序排列：带可选内部撇号的单词（如 `don't`、`it's`）；纯数字；任何单个非空白非字母数字字符作为独立 token（标点）。

```python
# 测试 tokenize 函数
>>> tokenize("The cats weren't running at 3pm.")
['The', 'cats', "weren't", 'running', 'at', '3', 'pm', '.']
```

需要注意的失败模式：`3pm` 被拆分为 `['3', 'pm']`，因为我们在字母序列和数字序列之间切换。这对大多数任务来说足够好。URL、电子邮件、话题标签都会出现问题。在生产环境中，在通用模式之前添加特定的模式。

### 第 2 步：Porter 词干提取器（仅 Step 1a）

完整的 Porter 算法包含五个阶段的规则。仅 Step 1a 就覆盖了最常见的英语后缀，同时也能展示其模式。

```python
def stem_step_1a(word):
    # 处理 "sses" 结尾 -> 去掉 "es"
    if word.endswith("sses"):
        return word[:-2]
    # 处理 "ies" 结尾 -> 去掉 "es"
    if word.endswith("ies"):
        return word[:-2]
    # 处理 "ss" 结尾 -> 保持不变
    if word.endswith("ss"):
        return word
    # 处理单数 "s" 结尾 -> 去掉 "s"（字母数大于1时）
    if word.endswith("s") and len(word) > 1:
        return word[:-1]
    return word  # 不匹配任何规则，返回原词
```

```python
# 测试 Step 1a 词干提取
>>> [stem_step_1a(w) for w in ["caresses", "ponies", "caress", "cats"]]
['caress', 'poni', 'caress', 'cat']
```

自上而下阅读规则。`ies -> i` 的规则是为什么 `ponies -> poni`，而不是 `pony`。真正的 Porter 算法有 Step 1b 可以修复这个问题。规则之间存在竞争关系，靠前的规则优先。规则的顺序比任何单一规则都更重要。

### 第 3 步：基于查找表的 lemmatizer

正宗的词形还原需要形态学知识。一个适合教学的简化版本使用小型的词根查找表并带有后备方案。

```python
# 小型词根查找表：(单词, 词性) -> 原形
LEMMA_TABLE = {
    ("running", "VERB"): "run",
    ("ran", "VERB"): "run",
    ("runs", "VERB"): "run",
    ("better", "ADJ"): "good",
    ("best", "ADJ"): "good",
    ("cats", "NOUN"): "cat",
    ("cat", "NOUN"): "cat",
    ("were", "VERB"): "be",
    ("was", "VERB"): "be",
    ("is", "VERB"): "be",
}

def lemmatize(word, pos):
    key = (word.lower(), pos)  # 构建查找键（小写+词性）
    if key in LEMMA_TABLE:  # 在查找表中搜索
        return LEMMA_TABLE[key]
    # 后备规则：动词以 "ing" 结尾，去掉末尾3个字符
    if pos == "VERB" and word.endswith("ing"):
        return word[:-3]
    # 后备规则：名词以 "s" 结尾，去掉末尾1个字符
    if pos == "NOUN" and word.endswith("s"):
        return word[:-1]
    return word.lower()  # 默认返回小写形式
```

```python
# 测试 lemmatize 函数
>>> lemmatize("running", "VERB")
'run'
>>> lemmatize("cats", "NOUN")
'cat'
>>> lemmatize("better", "ADJ")
'good'
>>> lemmatize("watched", "VERB")
'watched'
```

最后一个案例是关键的教学时刻：`watched` 不在我们的查找表中，且后备规则只处理了 `ing`。真正的词形还原需要处理 `ed`、不规则动词、比较级形容词、带音变的复数形式（`children -> child`）。这就是为什么生产系统使用 WordNet、spaCy 的 morphologizer 或完整的形态分析器。

### 第 4 步：将它们组合成流水线

```python
def preprocess(text, pos_tagger=None):
    tokens = tokenize(text)  # 分词
    stems = [stem_step_1a(t.lower()) for t in tokens]  # 词干提取（先转小写）
    # 词性标注（如果没有 tagger，默认为 NOUN）
    tags = pos_tagger(tokens) if pos_tagger else [(t, "NOUN") for t in tokens]
    lemmas = [lemmatize(word, pos) for word, pos in tags]  # 词形还原
    return {"tokens": tokens, "stems": stems, "lemmas": lemmas}  # 返回包含三种结果的字典
```

缺少的部分是 POS tagger（词性标注器）。阶段 5 · 07（词性标注）会构建一个。目前，将所有词默认为 `NOUN` 并承认这个局限性。

## 使用它

NLTK 和 spaCy 提供了生产版本，只需几行代码。

### NLTK

```python
import nltk  # 导入 NLTK 库
# 下载所需的数据包
nltk.download("punkt_tab")  # 下载分词数据
nltk.download("wordnet")  # 下载 WordNet 数据
nltk.download("averaged_perceptron_tagger_eng")  # 下载词性标注器

from nltk.tokenize import word_tokenize  # 导入分词器
from nltk.stem import PorterStemmer, WordNetLemmatizer  # 导入词干提取器和词形还原器
from nltk import pos_tag  # 导入词性标注函数

text = "The cats were running."
tokens = word_tokenize(text)  # 使用 NLTK 分词
stems = [PorterStemmer().stem(t) for t in tokens]  # 使用 PorterStemmer 提取词干
lemmatizer = WordNetLemmatizer()  # 创建 WordNetLemmatizer 实例
tagged = pos_tag(tokens)  # 进行词性标注

# 将 NLTK 的 Penn Treebank 词性标签转换为 WordNet 所需的格式
def nltk_pos_to_wordnet(tag):
    if tag.startswith("V"):  # 动词
        return "v"
    if tag.startswith("J"):  # 形容词
        return "a"
    if tag.startswith("R"):  # 副词
        return "r"
    return "n"  # 默认名词

# 使用词性标签进行词形还原
lemmas = [lemmatizer.lemmatize(t, nltk_pos_to_wordnet(tag)) for t, tag in tagged]
```

`word_tokenize` 处理缩写、Unicode 以及你的正则表达式会遗漏的边缘情况。`PorterStemmer` 运行全部五个阶段。`WordNetLemmatizer` 需要将 NLTK 的 Penn Treebank 词性方案转换为 WordNet 的缩写集。上面提到的转换连接代码是大多数教程省略的部分。

### spaCy

```python
import spacy  # 导入 spaCy 库

nlp = spacy.load("en_core_web_sm")  # 加载小型英语模型
doc = nlp("The cats were running.")  # 处理文本

for token in doc:  # 遍历每个 token
    print(token.text, token.lemma_, token.pos_)  # 打印 原文、词根、词性
```

```
The      the     DET
cats     cat     NOUN
were     be      AUX
running  run     VERB
.        .       PUNCT
```

spaCy 将整个流水线隐藏在 `nlp(text)` 后面。分词、词性标注和词形还原全部运行。大规模使用时比 NLTK 更快，开箱即用的准确度更高。其代价是你不能轻松替换单个组件。

### 如何选择

| 场景 | 选择 |
|-----------|------|
| 教学、研究、组件替换 | NLTK |
| 生产环境、多语言、速度重要 | spaCy |
| Transformer 流水线（你将使用模型自带的 tokenizer） | 使用 `tokenizers` / `transformers`，跳过经典预处理 |

### 没人警告你的两种失败模式

大多数教程只教算法就停止了。两个问题会严重影响预处理流水线，但几乎从没人提过。

**可复现性漂移。** NLTK 和 spaCy 在不同版本之间会改变分词和词形还原行为。在 spaCy 2.x 中产生 `['do', "n't"]` 的代码可能在 3.x 中产生 `["don't"]`。你的模型在一个分布上训练，但推理现在运行在另一个分布上。准确度悄悄下降，没人知道原因。在 `requirements.txt` 中固定库版本。编写预处理回归测试，冻结 20 个示例句子的预期分词结果。每次升级时运行。

**训练/推理不匹配。** 使用激进的预处理（小写化、停用词移除、词干提取）进行训练，然后在原始用户输入上部署，性能会大幅下降。这是生产环境中最常见的 NLP 失败。如果你在训练期间进行了预处理，你必须在推理期间运行完全相同的函数。将预处理作为函数封装在模型包内一起发布，而不是作为服务端团队需要重写的 notebook 单元。

## 交付

一个可重用的提示(prompt)，帮助工程师在不阅读三本教科书的情况下选择预处理策略。

保存为 `outputs/prompt-preprocessing-advisor.md`：

```markdown
---
name: preprocessing-advisor
description: 为 NLP 任务推荐分词、词干提取和词形还原方案。
phase: 5
lesson: 01
---

你为经典 NLP 预处理提供建议。给定任务描述，你输出：

1. 分词选择（正则、NLTK word_tokenize、spaCy 或 transformer tokenizer），解释原因。
2. 是否进行词干提取、词形还原、两者都做或都不做，解释原因。
3. 具体的库调用。给出函数名。如果涉及 NLTK，引用 POS-tag 转换。
4. 用户应该测试的一个失败模式。

拒绝为用户可见的文本推荐词干提取。拒绝在没有 POS 标签的情况下推荐词形还原。标记非英语输入需要不同的流水线。
```

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|-----------------|-----------------------|
| Token | 一个词 | 模型消费的任意单元。可以是词、子词、字符或字节。 |
| Stem | 词的词根 | 基于规则的后缀去除结果，不一定是真实词汇。 |
| Lemma | 词典形式 | 你会查词典的形式。需要语法上下文才能正确计算。 |
| POS tag | 词性 | 像 NOUN、VERB、ADJ 这样的类别。词形还原需要它来提高准确性。 |
| Morphology | 词形规则 | 词如何根据时态、数、格改变形式。词形还原依赖于它。 |

## 延伸阅读

- [Porter, M. F. (1980). An algorithm for suffix stripping](https://tartarus.org/martin/PorterStemmer/def.txt) — 原始论文，五页，仍然是最清晰的解释。
- [spaCy 101 — linguistic features](https://spacy.io/usage/linguistic-features) — 真实流水线的连接方式。
- [NLTK book, chapter 3](https://www.nltk.org/book/ch03.html) — 你还没想到的分词边缘情况。



---

# 05-nlp-foundations-to-advanced/02-bag-of-words-tfidf

# 词袋模型(Bag of Words)、TF-IDF 和文本表示

> 先计数再思考。TF-IDF 在 2026 年在定义明确的任务上仍然胜过 embedding。

**类型:** 动手实践
**语言:** Python
**前置知识:** 阶段 5 · 01（文本处理），阶段 2 · 02（线性回归从零实现）
**时长:** ~75 分钟

## 问题背景

模型需要数字，而你只有字符串。

每个 NLP 流水线都必须回答同一个问题：如何将变长的 token 序列转换为分类器可以消费的定长向量？这个领域得出的第一个答案就是最简单但行之有效的方法：统计单词次数，构建向量。

这个向量在生产 NLP 中承载的任务比任何 embedding 模型都多：垃圾邮件过滤器、主题分类器、日志异常检测、搜索排序（在 BM25 之前）、第一波情感分析、第一个十年的学术 NLP 基准测试。2026 年的从业者在狭窄的分类任务上仍然首选它。它快速、可解释，并且在词的存在性起关键作用的任务上，通常与 400M 参数的 embedding 模型表现无异。

本节课从头构建词袋模型，然后是 TF-IDF。然后展示 scikit-learn 如何用三行代码完成相同的工作。最后指出迫使你转而使用 embedding 的失败模式。

## 核心概念

![BoW 与 TF-IDF 表示流程](./assets/bow-tfidf.svg)

**词袋模型(BoW)** 丢弃了词序。对于每个文档，统计每个词汇表中的词出现了多少次。向量的长度就是词汇表大小，位置 `i` 是词 `i` 的计数。

**TF-IDF** 对 BoW 进行重新加权。出现在每个文档中的词信息量不大，因此降低其权重。在全语料库中罕见但在单个文档中频繁出现的词是信号，因此提高其权重。

```
TF-IDF(w, d) = TF(w, d) * IDF(w)
             = count(w in d) / |d| * log(N / df(w))
```

其中 `TF` 是文档中的词频(term frequency)，`df` 是文档频率(document frequency，包含该词的文档数)，`N` 是文档总数。`log` 保持了通用词的权重有界。

关键性质：两者都产生具有可解释维度的稀疏向量。你可以查看训练好的分类器的权重，并读出哪些词将文档推向每个类别。这在 768 维的 BERT embedding 中是无法做到的。

## 动手实践

### 第 1 步：构建词汇表

```python
def build_vocab(docs):
    vocab = {}  # 创建空字典存储词到索引的映射
    for doc in docs:  # 遍历每个文档
        for token in doc:  # 遍历文档中的每个 token
            if token not in vocab:  # 如果 token 不在词汇表中
                vocab[token] = len(vocab)  # 分配新索引
    return vocab
```

输入：token 化后的文档列表（任何词级 tokenizer 都可以；本节课的 `code/main.py` 使用了一个简化的小写变体）。输出：`{word: index}` 字典。稳定的插入顺序意味着词索引 0 是第一个文档中第一个出现的词。惯例因实现而异；scikit-learn 按字母顺序排序。

### 第 2 步：词袋模型

```python
def bag_of_words(docs, vocab):
    # 创建全零矩阵，行数=文档数，列数=词汇表大小
    matrix = [[0] * len(vocab) for _ in docs]
    for i, doc in enumerate(docs):  # 遍历每个文档
        for token in doc:  # 遍历文档中的每个 token
            if token in vocab:  # 如果 token 在词汇表中
                matrix[i][vocab[token]] += 1  # 对应位置计数加 1
    return matrix
```

```python
# 测试 BoW
>>> docs = [["cat", "sat", "on", "mat"], ["cat", "cat", "ran"]]
>>> vocab = build_vocab(docs)
>>> bag_of_words(docs, vocab)
[[1, 1, 1, 1, 0], [2, 0, 0, 0, 1]]
```

行是文档，列是词汇索引。条目 `[i][j]` 表示"词 `j` 在文档 `i` 中出现了多少次"。文档 1 中有 `cat` 两次，文档 0 中有 `ran` 零次。

### 第 3 步：词频和文档频率

```python
import math  # 导入数学模块

def term_frequency(doc_bow, doc_length):
    # 计算词频：每个词的计数除以文档长度
    return [c / doc_length if doc_length else 0 for c in doc_bow]

def document_frequency(bow_matrix):
    # 计算文档频率：每个词出现在多少个文档中
    df = [0] * len(bow_matrix[0])  # 初始化全零列表
    for row in bow_matrix:  # 遍历每一行（文档）
        for j, count in enumerate(row):  # 遍历每个词的计数
            if count > 0:  # 如果该词在文档中出现过
                df[j] += 1  # 文档频率加 1
    return df

def inverse_document_frequency(df, n_docs):
    # 计算逆文档频率：平滑后的 log(N+1)/(df+1) + 1
    return [math.log((n_docs + 1) / (d + 1)) + 1 for d in df]
```

两个值得注意的平滑技巧：`(n+1)/(d+1)` 避免了 `log(x/0)`；末尾的 `+1` 确保在每个文档中都出现的词仍然具有 IDF 值 1（而不是 0），与 scikit-learn 的默认行为一致。其他实现使用原始的 `log(N/df)`。两者都可以，平滑版本更友好。

### 第 4 步：TF-IDF

```python
def tfidf(bow_matrix):
    n_docs = len(bow_matrix)  # 文档数量
    df = document_frequency(bow_matrix)  # 计算文档频率
    idf = inverse_document_frequency(df, n_docs)  # 计算逆文档频率
    out = []  # 存储结果
    for row in bow_matrix:  # 遍历每个文档的 BoW 向量
        length = sum(row)  # 文档中的总词数
        tf = term_frequency(row, length)  # 计算词频
        # 计算 TF-IDF：每个位置的 tf * idf
        out.append([tf_j * idf_j for tf_j, idf_j in zip(tf, idf)])
    return out
```

```python
# 测试 TF-IDF
>>> docs = [
...     ["the", "cat", "sat"],
...     ["the", "dog", "sat"],
...     ["the", "cat", "ran"],
... ]
>>> vocab = build_vocab(docs)
>>> bow = bag_of_words(docs, vocab)
>>> tfidf(bow)
```

三个文档，五个词汇表词（`the`, `cat`, `sat`, `dog`, `ran`）。`the` 出现在全部三个文档中，所以它的 IDF 很低。`dog` 只出现在一个文档中，所以它的 IDF 很高。向量是稀疏的（大多数条目数值很小），区分性强的词会凸显出来。

### 第 5 步：L2 归一化行

```python
def l2_normalize(matrix):
    out = []  # 存储归一化后的向量
    for row in matrix:  # 遍历每行
        norm = math.sqrt(sum(x * x for x in row))  # 计算 L2 范数
        # 每个元素除以范数（如果范数为 0 则保持 0）
        out.append([x / norm if norm else 0 for x in row])
    return out
```

没有归一化的话，更长的文档会得到更大的向量，从而主导相似度分数。L2 归一化将每个文档放在单位超球面上，行之间的 cosine 相似度现在就只是点积。

## 使用它

scikit-learn 提供了生产版本。

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer  # 导入向量化器

docs = ["the cat sat on the mat", "the dog sat on the mat", "the cat ran"]

bow_vectorizer = CountVectorizer()  # 创建词袋向量化器
bow = bow_vectorizer.fit_transform(docs)  # 拟合并转换文档
print(bow_vectorizer.get_feature_names_out())  # 打印特征名称（词汇表）
print(bow.toarray())  # 打印稠密数组

tfidf_vectorizer = TfidfVectorizer()  # 创建 TF-IDF 向量化器
tfidf = tfidf_vectorizer.fit_transform(docs)  # 拟合并转换文档
print(tfidf.toarray().round(3))  # 打印保留三位小数的结果
```

`CountVectorizer` 在一次调用中完成分词、词汇表构建和 BoW。`TfidfVectorizer` 增加了 IDF 加权和 L2 归一化。两者都返回稀疏矩阵。对于 10 万个文档，稠密版本无法放入内存；在分类器要求稠密之前保持稀疏。

影响巨大的参数：

| 参数 | 效果 |
|-----|--------|
| `ngram_range=(1, 2)` | 包含 bigrams。通常提升分类效果。 |
| `min_df=2` | 丢弃出现在少于 2 个文档中的词。在嘈杂数据上精简词汇表。 |
| `max_df=0.95` | 丢弃出现在超过 95% 文档中的词。无需硬编码列表即可近似实现停用词去除。 |
| `stop_words="english"` | scikit-learn 的内置停用词表。因任务而异——情感分析*不应*去掉否定词。 |
| `sublinear_tf=True` | 使用 `1 + log(tf)` 替代原始 `tf`。当某个词在单个文档中重复多次时很有帮助。 |

### 何时 TF-IDF 仍然胜出（截至 2026 年）

- 垃圾邮件检测、主题标记、日志异常标记。词的存在性起决定作用，语义细微差别不重要。
- 低数据场景（数百个标注样本）。TF-IDF 加逻辑回归没有预训练成本。
- 任何延迟重要的场景。TF-IDF 加线性模型在微秒级返回结果。通过 transformer 嵌入文档需要 10-100 毫秒。
- 必须解释其预测的系统。检查分类器的系数，权重最高的正类词就是原因。

### 何时 TF-IDF 失效

语义盲区。考虑这两个文档：

- "The movie was not good at all."
- "The movie was excellent."

一个是负面评论，一个是正面评论。它们的 TF-IDF 重叠恰好是 `{the, movie, was}`。一个 BoW 分类器必须记住 `not` 靠近 `good` 时会翻转标签。在足够的数据上它可以学习到这一点，但绝不像理解句法的模型那样自然。

另一个失败模式：推理时出现词汇表外的词。一个在 IMDb 评论上训练的 BoW 模型不知道如何处理 `Zoomer-approved`（如果该 token 从未在训练中出现过）。子词 embedding（课程 04）可以处理这种情况，TF-IDF 不能。

### 混合方案：TF-IDF 加权 embedding

2026 年中等数据分类的实用默认方案：使用 TF-IDF 权重作为词 embedding 的注意力机制。

```python
def tfidf_weighted_embedding(doc, tfidf_scores, embedding_table, dim):
    vec = [0.0] * dim  # 初始化全零向量
    total_weight = 0.0  # 总权重
    for token in doc:  # 遍历文档中的每个 token
        if token not in embedding_table or token not in tfidf_scores:
            continue  # 跳过不在 embedding 表或 TF-IDF 分数中的 token
        weight = tfidf_scores[token]  # 获取 TF-IDF 权重
        emb = embedding_table[token]  # 获取词 embedding
        for i in range(dim):  # 加权累加
            vec[i] += weight * emb[i]
        total_weight += weight  # 累加总权重
    if total_weight == 0:  # 如果没有有效 token，返回零向量
        return vec
    return [v / total_weight for v in vec]  # 归一化
```

你得到了 embedding 的语义能力，以及 TF-IDF 对罕见词的强调。分类器在池化后的向量上训练。在情感、主题和意图分类中，当标注样本低于约 5 万时，这种方案胜过单独使用任何一种方法。

## 交付

保存为 `outputs/prompt-vectorization-picker.md`：

```markdown
---
name: vectorization-picker
description: 给定文本分类任务，推荐 BoW、TF-IDF、embeddings 或混合方案。
phase: 5
lesson: 02
---

你推荐文本向量化策略。给定任务描述，输出：

1. 表示方法（BoW、TF-IDF、transformer embeddings 或混合方案）。一句话解释原因。
2. 具体的向量化器配置。给出库名和参数（`ngram_range`、`min_df`、`max_df`、`sublinear_tf`、`stop_words`）。
3. 发布前要测试的一个失败模式。

当用户在 500 个以下标注样本时拒绝推荐 embeddings，除非他们展示了 TF-IDF 基线的语义失败。拒绝为情感分析去掉停用词（否定词携带信号）。标记类别不平衡需要的不只是更换向量化器。

示例输入："将 30k 条客户支持工单分类为 12 个类别。大多数工单 2-3 句话。仅限英文。需要可解释性用于审计日志。"

示例输出：

- 表示方法：TF-IDF。30k 样本不算少；可解释性要求排除了稠密 embedding。
- 配置：`TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.95, sublinear_tf=True, stop_words=None)`。保留停用词，因为类别关键词有时就是停用词（"not working" vs "working"）。
- 需要测试的失败：验证 `min_df=3` 不会丢弃稀有的类别关键词。按类别过滤 `get_feature_names_out` 目视检查。
```

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|-----------------|-----------------------|
| BoW | 词频向量 | 一个文档中词汇表词的计数。丢弃了词序。 |
| TF | 词频 | 一个词在文档中的计数，可选按文档长度归一化。 |
| DF | 文档频率 | 包含该词至少一次的文档数。 |
| IDF | 逆文档频率 | `log(N / df)` 平滑版本。降低出现在所有文档中的词的权重。 |
| Sparse vector | 大部分为零 | 词汇表通常有 1 万到 10 万个词；大多数词在任何给定文档中都不存在。 |
| Cosine similarity | 向量夹角 | L2 归一化向量的点积。1 表示相同，0 表示正交。 |

## 延伸阅读

- [scikit-learn — feature extraction from text](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction) — 标准 API 参考，包含每个参数的说明。
- [Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval](https://www.sciencedirect.com/science/article/pii/0306457388900210) — 使 TF-IDF 成为十年默认选择的论文。
- ["Why TF-IDF Still Beats Embeddings" — Ashfaque Thonikkadavan (Medium)](https://medium.com/@cmtwskb/why-tf-idf-still-beats-embeddings-ad85c123e1b2) — 2026 年关于传统方法何时胜出以及为何胜出的观点。



---

# 05-nlp-foundations-to-advanced/03-word-embeddings-word2vec

# 词嵌入(Word Embeddings) — 从零实现 Word2Vec

> 一个词由其周围的伙伴定义。在这个想法上训练一个浅层网络，几何结构就会自然浮现。

**类型:** 动手实践
**语言:** Python
**前置知识:** 阶段 5 · 02（BoW + TF-IDF），阶段 3 · 03（从零实现反向传播）
**时长:** ~75 分钟

## 问题背景

TF-IDF 知道 `dog` 和 `puppy` 是不同的词，但它不知道它们的意思几乎相同。在 `dog` 上训练的分类器无法泛化到关于 `puppy` 的评论。你可以通过列举同义词来掩盖这个问题，但这在罕见词、领域术语和每种你没有预料到的语言上都会失效。

你需要一种表示，其中 `dog` 和 `puppy` 在空间中位置接近。其中 `king - man + woman` 接近 `queen`。其中在 `dog` 上训练的模型可以免费将一些信号迁移到 `puppy`。

Word2Vec 给了我们这个空间。两层神经网络，万亿 token 的训练规模，于 2013 年发表。其架构几乎简单得令人尴尬，但其结果重塑了 NLP 十年的时间。

## 核心概念

![Skip-gram 窗口和 embedding 空间](./assets/word2vec.svg)

**分布假设(Distributional hypothesis)**（Firth, 1957）："一个词由其周围的伙伴定义。"如果两个词出现在相似的上下文中，它们可能意味着相似的事物。

Word2Vec 有两种变体，都利用了该想法。

- **Skip-gram.** 给定中心词，预测周围的词。窗口大小为 2 时：`cat -> (the, sat, on)`。
- **CBOW（连续词袋模型）.** 给定周围的词，预测中心词。`(the, sat, on) -> cat`。

Skip-gram 训练速度较慢，但能更好地处理罕见词，因此成为了默认选择。

该网络有一个不带非线性的隐藏层。输入是词汇表上的 one-hot 向量。输出是词汇表上的 softmax。训练完成后，丢弃输出层，隐藏层的权重就是 embeddings。

```
one-hot(center) ── W ──▶ hidden (d-dim) ── W' ──▶ softmax(vocab)
                          ^
                          这就是 embedding
```

窍门：在 10 万个词上做 softmax 成本过高。Word2Vec 使用**负采样(negative sampling)** 将其转化为二分类任务。预测"这个上下文词是否出现在这个中心词附近——是或否"。对每个训练对采样几个负例（不共现的词），而不是在整个词汇表上计算 softmax。

## 动手实践

### 第 1 步：从语料库生成训练对

```python
def skipgram_pairs(docs, window=2):
    pairs = []  # 存储所有(中心词, 上下文词)对
    for doc in docs:  # 遍历每个文档
        for i, center in enumerate(doc):  # 遍历每个词作为中心词
            # 在窗口范围内遍历上下文词
            for j in range(max(0, i - window), min(len(doc), i + window + 1)):
                if i == j:  # 跳过中心词本身
                    continue
                pairs.append((center, doc[j]))  # 添加(中心词, 上下文词)对
    return pairs
```

```python
# 测试 skipgram_pairs
>>> skipgram_pairs([["the", "cat", "sat", "on", "mat"]], window=2)
[('the', 'cat'), ('the', 'sat'),
 ('cat', 'the'), ('cat', 'sat'), ('cat', 'on'),
 ('sat', 'the'), ('sat', 'cat'), ('sat', 'on'), ('sat', 'mat'),
 ...]
```

窗口中的每个(中心词, 上下文词)对都是一个正训练样本。

### 第 2 步：Embedding 表

两个矩阵：`W` 是中心词 embedding 表（你会保留的），`W'` 是上下文词表（通常丢弃，有时与 `W` 平均）。

```python
import numpy as np  # 导入 NumPy

def init_embeddings(vocab_size, dim, seed=0):
    rng = np.random.default_rng(seed)  # 创建可复现的随机数生成器
    # 初始化中心词 embedding 表，正态分布，均值 0，标准差 0.1
    W = rng.normal(0, 0.1, size=(vocab_size, dim))
    # 初始化上下文词 embedding 表
    W_prime = rng.normal(0, 0.1, size=(vocab_size, dim))
    return W, W_prime
```

小的随机初始化。词汇表大小 1 万、维度 100 是实际场景；教学中 50 词汇 x 16 维度就足够看到几何结构了。

### 第 3 步：负采样目标函数

对于每个正对 `(center, context)`，从词汇表中采样 `k` 个随机词作为负例。训练模型使得 `W[center] · W'[context]` 对正例高、对负例低。

```python
def sigmoid(x):
    # Sigmoid 函数，将输入映射到 (0, 1) 区间，裁剪防止溢出
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

def train_pair(W, W_prime, center_idx, context_idx, negative_indices, lr):
    v_c = W[center_idx]  # 中心词向量
    u_pos = W_prime[context_idx]  # 正例上下文词向量
    u_negs = W_prime[negative_indices]  # 负例上下文词向量

    pos_score = sigmoid(v_c @ u_pos)  # 正例的预测分数（应接近 1）
    neg_scores = sigmoid(u_negs @ v_c)  # 负例的预测分数（应接近 0）

    # 计算中心词向量的梯度
    grad_center = (pos_score - 1) * u_pos
    for i, u in enumerate(u_negs):
        grad_center += neg_scores[i] * u

    # 更新上下文词 embedding（正例）
    W_prime[context_idx] -= lr * (pos_score - 1) * v_c
    # 更新上下文词 embedding（负例）
    for i, neg_idx in enumerate(negative_indices):
        W_prime[neg_idx] -= lr * neg_scores[i] * v_c
    # 更新中心词 embedding
    W[center_idx] -= lr * grad_center
```

神奇公式：正对上的 logistic 损失（希望 sigmoid 接近 1）加上负对上的 logistic 损失（希望 sigmoid 接近 0）。梯度流向两个表。完整的推导在原始论文中；如果想真正记住，用纸笔走一遍。

### 第 4 步：在玩具语料库上训练

```python
def train(docs, dim=16, window=2, k_neg=5, epochs=100, lr=0.05, seed=0):
    vocab = build_vocab(docs)  # 构建词汇表
    vocab_size = len(vocab)  # 词汇表大小
    rng = np.random.default_rng(seed)  # 随机数生成器
    W, W_prime = init_embeddings(vocab_size, dim, seed=seed)  # 初始化 embedding 表
    pairs = skipgram_pairs(docs, window=window)  # 生成训练对

    for epoch in range(epochs):  # 训练 epochs 轮
        rng.shuffle(pairs)  # 打乱训练对
        for center, context in pairs:  # 遍历每个训练对
            c_idx = vocab[center]  # 中心词索引
            ctx_idx = vocab[context]  # 上下文词索引
            # 随机采样 k_neg 个负例索引
            negs = rng.integers(0, vocab_size, size=k_neg)
            # 过滤掉正例索引
            negs = [n for n in negs if n != ctx_idx and n != c_idx]
            # 训练一个训练对
            train_pair(W, W_prime, c_idx, ctx_idx, negs, lr)
    return vocab, W
```

在大语料库上经过足够多的 epoch 后，共享上下文的词具有相似的中心 embedding。在玩具语料库上，效果隐约可见。在数十亿 token 上，效果非常明显。

### 第 5 步：类比技巧

```python
def nearest(vocab, W, target_vec, topk=5, exclude=None):
    exclude = exclude or set()  # 要排除的索引集合
    inv_vocab = {i: w for w, i in vocab.items()}  # 反转词汇表：索引 -> 词
    norms = np.linalg.norm(W, axis=1, keepdims=True) + 1e-9  # 计算每行的 L2 范数
    W_norm = W / norms  # L2 归一化
    target = target_vec / (np.linalg.norm(target_vec) + 1e-9)  # 归一化目标向量
    sims = W_norm @ target  # 计算与所有向量的余弦相似度
    order = np.argsort(-sims)  # 按相似度降序排列的索引
    out = []
    for i in order:
        if i in exclude:  # 跳过排除的索引
            continue
        out.append((inv_vocab[i], float(sims[i])))  # 添加(词, 相似度)
        if len(out) == topk:  # 达到 topk 个结果时停止
            break
    return out

def analogy(vocab, W, a, b, c, topk=5):
    # 计算类比向量：b - a + c
    v = W[vocab[b]] - W[vocab[a]] + W[vocab[c]]
    return nearest(vocab, W, v, topk=topk, exclude={vocab[a], vocab[b], vocab[c]})
```

在预训练的 300 维 Google News 向量上：

```python
# 测试类比：king - man + woman = ?
>>> analogy(vocab, W, "man", "king", "woman")
[('queen', 0.71), ('monarch', 0.62), ('princess', 0.59), ...]
```

`king - man + woman = queen`。不是因为模型知道皇室是什么，而是因为向量 `(king - man)` 捕捉到了类似于"皇室的"的含义，将其加到 `woman` 上就接近了皇室-女性的区域。

## 使用它

从零编写 Word2Vec 是为了教学。生产 NLP 使用 `gensim`。

```python
from gensim.models import Word2Vec  # 导入 Word2Vec

sentences = [
    ["the", "cat", "sat", "on", "the", "mat"],
    ["the", "dog", "ran", "across", "the", "room"],
]

model = Word2Vec(
    sentences,  # 输入句子
    vector_size=100,  # embedding 维度
    window=5,  # 上下文窗口大小
    min_count=1,  # 最小词频
    sg=1,  # 使用 skip-gram (0 为 CBOW)
    negative=5,  # 负采样数量
    workers=4,  # 并行线程数
    epochs=30,  # 训练轮数
)

print(model.wv["cat"])  # 打印 "cat" 的 embedding
print(model.wv.most_similar("cat", topn=3))  # 打印与 "cat" 最相似的 3 个词
```

在实际工作中，你几乎从不自己训练 Word2Vec。你下载预训练向量。

- **GloVe** — Stanford 的共现矩阵分解方法。提供 50d、100d、200d、300d 的检查点。覆盖范围广。课程 04 专门介绍 GloVe。
- **fastText** — Facebook 的 Word2Vec 扩展，嵌入字符 n-gram。通过组合子词处理词汇表外词。课程 04。
- **Pretrained Word2Vec on Google News** — 300d、300 万词汇，2013 年发布。至今仍每天被下载。

### 2026 年 Word2Vec 仍然胜出的场景

- 轻量级领域特定检索。在笔记本电脑上一小时内在医学摘要上训练，获得通用模型无法捕捉的专业向量。
- 类比风格的特征工程。`gender_vector = mean(man - woman pairs)`，将其从其他词中减去得到性别中立轴。仍在公平性研究中使用。
- 可解释性。100 维足够小，可以通过 PCA 或 t-SNE 绘图并实际看到聚类形成。
- 任何推理必须在无 GPU 的设备上运行的场景。Word2Vec 查找只是单行数据提取。

### Word2Vec 的失败之处

多义词问题。`bank` 只有一个向量。`river bank` 和 `financial bank` 共享它。`table`（电子表格 vs. 家具）共享它。下游分类器无法从向量中区分不同含义。

上下文 embedding（ELMo、BERT 及之后的每个 transformer）通过根据周围上下文为每个出现的词产生不同向量来解决这个问题。这是从 Word2Vec 到 BERT 的飞跃：从静态到上下文化。阶段 7 包含 transformer 部分。

词汇表外词问题是另一个失败。如果 `Zoomer-approved` 不在训练数据中，Word2Vec 从未见过它，没有后备方案。FastText 通过子词组合修复了这个问题（课程 04）。

## 交付

保存为 `outputs/skill-embedding-probe.md`：

```markdown
---
name: embedding-probe
description: 检查 word2vec 模型。运行类比、找邻居、诊断质量。
version: 1.0.0
phase: 5
lesson: 03
tags: [nlp, embeddings, debugging]
---

你检查训练好的词 embedding 以验证它们是否正常工作。给定一个 `gensim.models.KeyedVectors` 对象和词汇表，你运行：

1. 三个标准类比测试。`king : man :: queen : woman`。`paris : france :: tokyo : japan`。`walking : walked :: swimming : ?`。报告 top-1 结果及其余弦值。
2. 五个最近邻测试，使用用户提供的领域特定词。打印 top-5 邻居及余弦值。
3. 一个对称性检查。`similarity(a, b) == similarity(b, a)` 在浮点精度范围内。
4. 一个退化检查。如果有任何 embedding 的范数低于 0.01 或高于 100，模型存在训练错误。标记出来。

拒绝仅凭类比准确率就宣布模型良好。类比基准可以被操纵，不能迁移到下游任务。推荐内在评估+下游评估一起进行。
```

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|-----------------|-----------------------|
| Word embedding | 词作为向量 | 从上下文学到的稠密低维（通常 100-300）表示。 |
| Skip-gram | Word2Vec 技巧 | 从中心词预测上下文词。比 CBOW 慢，但对罕见词更好。 |
| Negative sampling | 训练捷径 | 用对 `k` 个随机词的二分类替换整个词汇表上的 softmax。 |
| Static embedding | 一词一向量 | 无论上下文如何，向量相同。在多义词上失败。 |
| Contextual embedding | 上下文敏感向量 | 每个出现位置基于周围词的不同向量。transformer 产生的结果。 |
| OOV | 词汇表外词 | 训练中未见过的词。Word2Vec 无法为其生成向量。 |

## 延伸阅读

- [Mikolov et al. (2013). Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546) — 负采样论文，短小精悍。
- [Rong, X. (2014). word2vec Parameter Learning Explained](https://arxiv.org/abs/1411.2738) — 最清晰的梯度推导，如果原始论文的数学看起来难以理解。
- [gensim Word2Vec tutorial](https://radimrehurek.com/gensim/models/word2vec.html) — 实际可用的生产训练设置。



---

# 05-nlp-foundations-to-advanced/04-glove-fasttext-subword

# GloVe、FastText 和子词嵌入(Subword Embeddings)

> Word2Vec 为每个词训练一个 embedding。GloVe 分解了共现矩阵。FastText 嵌入了各个部分。BPE 架起了通往 transformer 的桥梁。

**类型:** 动手实践
**语言:** Python
**前置知识:** 阶段 5 · 03（从零实现 Word2Vec）
**时长:** ~45 分钟

## 问题背景

Word2Vec 留下了两个未解决的问题。

首先，有一条并行的研究路线直接分解共现矩阵（LSA、HAL），而不是进行在线 skip-gram 更新。Word2Vec 的迭代方法本质上更好吗？还是差异只是两种方法处理计数的方式不同造成的？**GloVe** 回答了这个问题：使用精心设计的损失函数的矩阵分解可以达到或超过 Word2Vec，并且训练成本更低。

其次，两种方法都无法处理未见过的词。`Zoomer-approved`、`dogecoin`、上周创造的任何专有名词、每个稀有词根的屈折形式。**FastText** 通过嵌入字符 n-gram 解决了这个问题：一个词是其各组成部分（包括词素）的总和，因此即使词汇表外的词也能得到合理的向量。

第三，一旦 transformer 出现，问题又发生了变化。词级词汇表最多只能容纳约一百万个条目，而真实语言远比这更开放。**字节对编码(BPE)** 及其变体通过学习覆盖一切的高频子词单元的词汇表来解决这个问题。每个现代 LLM 的每个现代 tokenizer 都是子词 tokenizer。

本节课讲解这三种方法，然后说明在什么情况下选择哪种方法。

## 核心概念

![三种 embedding 方法：GloVe 共现、FastText 子词、BPE 合并](./assets/embeddings.svg)

**GloVe（全局向量）.**
构建词-词共现矩阵 `X`，其中 `X[i][j]` 表示词 `j` 在词 `i` 的上下文中出现的频率。训练向量使得 `v_i · v_j + b_i + b_j ≈ log(X[i][j])`。对损失进行加权，使得高频对不会主导训练。完成。

**FastText.**
一个词是其字符 n-gram 与词本身的总和。`where` 变为 `<wh, whe, her, ere, re>, <where>`。词向量是这些组件向量的总和。像 Word2Vec 一样训练。好处：未见过的词（`whereupon`）可以从已知的 n-gram 组合而成。

**BPE（字节对编码）.**
从单个字节（或字符）的词汇表开始。统计语料库中每个相邻对的出现次数。将出现次数最多的对合并为一个新 token。重复 `k` 次迭代。结果：一个包含 `k + 256` 个 token 的词汇表，其中高频序列（`ing`、`tion`、`the`）成为单个 token，稀有词被分解为熟悉的片段。每个句子都能被 token 化为某种形式。

## 动手实践

### GloVe：分解共现矩阵

```python
import numpy as np  # 导入 NumPy
from collections import Counter  # 导入计数器

def build_cooccurrence(docs, window=5):
    pair_counts = Counter()  # 存储共现对及其计数
    vocab = {}  # 词汇表
    for doc in docs:
        for token in doc:
            if token not in vocab:
                vocab[token] = len(vocab)  # 分配索引
    for doc in docs:
        indexed = [vocab[t] for t in doc]  # 将文档转为索引序列
        for i, center in enumerate(indexed):
            for j in range(max(0, i - window), min(len(indexed), i + window + 1)):
                if i != j:
                    distance = abs(i - j)  # 距离越远权重越低
                    pair_counts[(center, indexed[j])] += 1.0 / distance  # 距离加权计数
    return vocab, pair_counts

def glove_train(vocab, pair_counts, dim=16, epochs=100, lr=0.05, x_max=100, alpha=0.75, seed=0):
    n = len(vocab)  # 词汇表大小
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.1, size=(n, dim))  # 中心词向量
    W_tilde = rng.normal(0, 0.1, size=(n, dim))  # 上下文词向量
    b = np.zeros(n)  # 中心词偏置
    b_tilde = np.zeros(n)  # 上下文词偏置

    for epoch in range(epochs):  # 训练多轮
        for (i, j), x_ij in pair_counts.items():  # 遍历每个共现对
            # 加权函数：高频对的权重上限为 1
            weight = (x_ij / x_max) ** alpha if x_ij < x_max else 1.0
            # 差异：预测值 - 目标值
            diff = W[i] @ W_tilde[j] + b[i] + b_tilde[j] - np.log(x_ij)
            coef = weight * diff  # 加权后的系数

            # 计算梯度并更新参数
            grad_W_i = coef * W_tilde[j]
            grad_W_tilde_j = coef * W[i]
            W[i] -= lr * grad_W_i
            W_tilde[j] -= lr * grad_W_tilde_j
            b[i] -= lr * coef
            b_tilde[j] -= lr * coef

    return W + W_tilde  # 返回中心词和上下文词的和作为最终 embedding
```

两个值得注意的细节。加权函数 `f(x) = (x/x_max)^alpha` 降低了非常高频的对（如 `(the, and)`）的权重，使其不会主导损失。最终的 embedding 是 `W`（中心词）和 `W_tilde`（上下文词）表的总和。两者相加是一个已发表的技巧，往往优于单独使用其中一个。

### FastText：子词感知的 embedding

```python
def char_ngrams(word, n_min=3, n_max=6):
    wrapped = f"<{word}>"  # 添加边界符号
    grams = {wrapped}  # 包含完整词本身
    for n in range(n_min, n_max + 1):  # 遍历 n-gram 大小
        for i in range(len(wrapped) - n + 1):
            grams.add(wrapped[i:i + n])  # 提取 n-gram
    return grams
```

```python
# 测试 char_ngrams
>>> char_ngrams("where")
{'<where>', '<wh', 'whe', 'her', 'ere', 're>', '<whe', 'wher', 'here', 'ere>', '<wher', 'where', 'here>'}
```

每个词由其 n-gram 集合表示（通常为 3 到 6 个字符）。词 embedding 是其 n-gram embedding 的总和。对于 skip-gram 训练，只需将其插入 Word2Vec 使用单个向量的位置。

```python
def fasttext_vector(word, ngram_table):
    grams = char_ngrams(word)  # 获取词的所有字符 n-gram
    vecs = [ngram_table[g] for g in grams if g in ngram_table]  # 查找每个 n-gram 的 embedding
    if not vecs:
        return None  # 没有已知 n-gram 时返回 None
    return np.sum(vecs, axis=0)  # 将所有 n-gram embedding 求和
```

对于未见过的词，只要其某些 n-gram 是已知的，你仍然可以得到向量。`whereupon` 与 `where` 共享 `<wh`、`her`、`ere` 和 `<where`，因此两者在空间中位置接近。

### BPE：学习子词词汇表

```python
def learn_bpe(corpus, k_merges):
    vocab = Counter()  # 词汇表及词频
    for word, freq in corpus.items():
        tokens = tuple(word) + ("</w>",)  # 将词拆分为字符序列并添加词尾标记
        vocab[tokens] = freq  # 记录频率

    merges = []  # 存储合并操作序列
    for _ in range(k_merges):  # 进行 k_merges 次合并
        pair_freq = Counter()  # 统计相邻对的出现频率
        for tokens, freq in vocab.items():
            for a, b in zip(tokens, tokens[1:]):  # 遍历相邻对
                pair_freq[(a, b)] += freq  # 按频率加权计数
        if not pair_freq:
            break
        best = pair_freq.most_common(1)[0][0]  # 找到最频繁的相邻对
        merges.append(best)  # 记录合并操作

        new_vocab = Counter()  # 应用合并后的新词汇表
        for tokens, freq in vocab.items():
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == best:
                    new_tokens.append(tokens[i] + tokens[i + 1])  # 合并两个 token
                    i += 2
                else:
                    new_tokens.append(tokens[i])  # 保持原样
                    i += 1
            new_vocab[tuple(new_tokens)] = freq
        vocab = new_vocab
    return merges

def apply_bpe(word, merges):
    tokens = list(word) + ["</w>"]  # 将词拆为字符并添加词尾标记
    for a, b in merges:  # 按顺序应用所有合并操作
        new_tokens = []
        i = 0
        while i < len(tokens):
            if i + 1 < len(tokens) and tokens[i] == a and tokens[i + 1] == b:
                new_tokens.append(a + b)  # 合并
                i += 2
            else:
                new_tokens.append(tokens[i])  # 保持原样
                i += 1
        tokens = new_tokens
    return tokens
```

```python
# 测试 BPE
>>> corpus = Counter({"low": 5, "lower": 2, "newest": 6, "widest": 3})
>>> merges = learn_bpe(corpus, k_merges=10)
>>> apply_bpe("lowest", merges)
['low', 'est</w>']
```

第一次迭代合并最常见的相邻对。经过足够多次迭代后，高频子串（`low`、`est`、`tion`）成为单个 token，稀有词被干净地拆分。

真正的 GPT / BERT / T5 tokenizer 学习 3 万到 10 万次合并。结果：任何文本都能被 token 化为长度有界的已知 ID 序列，永远不会出现 OOV。

## 使用它

在实践中，你很少自己训练这些模型，而是加载预训练的检查点。

```python
import fasttext.util  # 导入 fasttext 工具
fasttext.util.download_model("en", if_exists="ignore")  # 下载英文模型
ft = fasttext.load_model("cc.en.300.bin")  # 加载 300 维 fastText 模型
print(ft.get_word_vector("whereupon").shape)  # 打印词向量的形状
print(ft.get_word_vector("zoomerapproved").shape)  # OOV 词也有向量
```

对于 transformer 时代的 BPE 风格子词 tokenization：

```python
from transformers import AutoTokenizer  # 导入 AutoTokenizer

tok = AutoTokenizer.from_pretrained("gpt2")  # 加载 GPT-2 tokenizer
print(tok.tokenize("unbelievably tokenized"))  # 对文本进行 tokenize
```

```
['un', 'bel', 'iev', 'ably', 'Ġtoken', 'ized']
```

`Ġ` 前缀标记词边界（GPT-2 的约定）。每个现代 tokenizer 都是 BPE 变体、WordPiece（BERT）或 SentencePiece（T5、LLaMA）。

### 如何选择

| 场景 | 选择 |
|-----------|------|
| 预训练的通用词向量，不需要 OOV 容错 | GloVe 300d |
| 预训练的通用词向量，必须处理拼写错误/新词/形态丰富语言 | FastText |
| 任何要进入 transformer 的内容（训练或推理） | 使用模型自带的 tokenizer。永远不要替换。 |
| 从零训练自己的语言模型 | 首先在语料库上训练 BPE 或 SentencePiece tokenizer |
| 使用线性模型的生产文本分类 | 仍然是 TF-IDF。课程 02。 |

## 交付

保存为 `outputs/skill-tokenizer-picker.md`：

```markdown
---
name: tokenizer-picker
description: 为新的语言模型或文本流水线选择 tokenization 方法。
version: 1.0.0
phase: 5
lesson: 04
tags: [nlp, tokenization, embeddings]
---

给定任务和数据集描述，你输出：

1. Tokenization 策略（词级、BPE、WordPiece、SentencePiece、字节级）。一句话解释原因。
2. 词汇表大小目标（例如，纯英文 LM 为 32k，多语言为 64k-100k）。
3. 包含精确训练命令的库调用。给出库名。引用参数。
4. 一个可复现性陷阱。Tokenizer-模型不匹配是最常见的静默生产 bug；指出哪一对必须一起使用。

当用户在对预训练 LLM 进行微调时，拒绝推荐训练自定义 tokenizer。拒绝推荐任何面向生产推理的模型使用词级 tokenization。标记非英语/多文字语料库需要使用带字节后备的 SentencePiece。
```

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|-----------------|-----------------------|
| Co-occurrence matrix | 词-词频率表 | `X[i][j]` = 词 `j` 在词 `i` 周围窗口中出现的频率。 |
| Subword | 词的一个片段 | 字符 n-gram（FastText）或学习到的 token（BPE/WordPiece/SentencePiece）。 |
| BPE | 字节对编码 | 迭代合并最频繁的相邻对，直到词汇表达到目标大小。 |
| OOV | 词汇表外词 | 模型从未见过的词。Word2Vec/GloVe 失败，FastText 和 BPE 可以处理。 |
| Byte-level BPE | 在原始字节上做 BPE | GPT-2 的方案。词汇表从 256 个字节开始，所以永远不会有 OOV。 |

## 延伸阅读

- [Pennington, Socher, Manning (2014). GloVe: Global Vectors for Word Representation](https://nlp.stanford.edu/pubs/glove.pdf) — GloVe 论文，七页，仍然是对损失函数的最佳推导。
- [Bojanowski et al. (2017). Enriching Word Vectors with Subword Information](https://arxiv.org/abs/1607.04606) — FastText。
- [Sennrich, Haddow, Birch (2016). Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) — 将 BPE 引入现代 NLP 的论文。
- [Hugging Face tokenizer summary](https://huggingface.co/docs/transformers/tokenizer_summary) — BPE、WordPiece 和 SentencePiece 在实际使用中的区别。



---

# 05-nlp-foundations-to-advanced/05-sentiment-analysis

# 情感分析(Sentiment Analysis)

> 经典的 NLP 任务。关于经典文本分类你需要知道的大部分内容都在这里呈现。

**类型:** 动手实践
**语言:** Python
**前置知识:** 阶段 5 · 02（BoW + TF-IDF），阶段 2 · 14（朴素贝叶斯）
**时长:** ~75 分钟

## 问题背景

"The food was not great." 是正面还是负面？

情感听起来很简单。评论者说他们喜欢或不喜欢某样东西，给句子打标签。它成为经典 NLP 任务的原因是每个看似简单的案例都隐藏着一个难题。否定翻转语义。讽刺颠倒语义。"Not bad at all" 尽管有两个负面编码的词，却是正面的。表情符号比周围的文本携带更多信号。领域词汇很重要（`tight` 在音乐评论 vs. 时尚评论中的含义不同）。

情感是经典 NLP 的工作实验室。如果你理解了为什么每个朴素基线都有特定的失败模式，你就理解了为什么每个更丰富的模型被发明出来。本节课从零构建一个朴素贝叶斯基线，添加逻辑回归，并指出使生产情感分析成为合规级别问题的陷阱。

## 核心概念

![情感流水线：token → 特征 → 分类器 → 标签](./assets/sentiment.svg)

经典情感分析是一个两步配方。

1. **表示.** 将文本转换为特征向量。BoW、TF-IDF 或 n-grams。
2. **分类.** 在标注样本上拟合线性模型（朴素贝叶斯、逻辑回归、SVM）。

朴素贝叶斯是最简单且有效的模型。假设在给定标签的条件下，每个特征独立。从计数中估计 `P(word | positive)` 和 `P(word | negative)`。在推理时，将概率相乘。"朴素"的独立性假设在理论上是荒谬的，但结果却出奇地好。原因是：在稀疏文本特征和中等数据量下，分类器更关心每个词倾向于哪一侧，而不是偏向多少。

逻辑回归修复了独立性假设。它为每个特征学习一个权重，包括负权重。`not good` 作为 bigram 特征获得负权重。朴素贝叶斯无法对其未标记过的 bigram 做到这一点。

## 动手实践

### 第 1 步：真实小型数据集

```python
POSITIVE = [  # 正面评论示例
    "absolutely loved this movie",
    "beautiful cinematography and a great story",
    "one of the best films of the year",
    "brilliant acting from the lead",
    "heartwarming and funny",
]

NEGATIVE = [  # 负面评论示例
    "boring and far too long",
    "not worth your time",
    "the plot made no sense",
    "terrible acting, awful script",
    "i want my two hours back",
]
```

故意很小。实际工作使用数万个样本（IMDb、SST-2、Yelp 极性）。数学是一样的。

### 第 2 步：从零实现多项式朴素贝叶斯

```python
import math  # 导入数学模块
from collections import Counter  # 导入计数器

def train_nb(docs_by_class, vocab, alpha=1.0):
    class_priors = {}  # 类别先验概率
    class_word_probs = {}  # 每个类别中每个词的概率
    total_docs = sum(len(d) for d in docs_by_class.values())  # 总文档数

    for cls, docs in docs_by_class.items():  # 遍历每个类别
        class_priors[cls] = len(docs) / total_docs  # 计算先验概率
        counts = Counter()  # 统计词频
        for doc in docs:
            for token in doc:
                counts[token] += 1  # 累加词频
        total = sum(counts.values()) + alpha * len(vocab)  # 加平滑后的总词数
        class_word_probs[cls] = {  # 计算每个词的条件概率
            w: (counts[w] + alpha) / total for w in vocab
        }
    return class_priors, class_word_probs

def predict_nb(doc, class_priors, class_word_probs):
    scores = {}  # 存储每个类别的分数
    for cls in class_priors:  # 遍历每个类别
        s = math.log(class_priors[cls])  # 对数先验概率
        for token in doc:  # 遍历文档中的每个 token
            if token in class_word_probs[cls]:  # 如果词在该类别的概率表中
                s += math.log(class_word_probs[cls][token])  # 累加对数概率
        scores[cls] = s
    return max(scores, key=scores.get)  # 返回得分最高的类别
```

加法平滑（alpha=1.0）是拉普拉斯平滑。没有它，某个类别中未出现过的词概率为零，log 会崩溃。实际中常用 `alpha=0.01`。教学中默认使用 `alpha=1.0`。

### 第 3 步：从零实现逻辑回归

```python
import numpy as np  # 导入 NumPy

def sigmoid(x):
    # Sigmoid 函数，将输入映射到 (0, 1) 区间
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

def train_lr(X, y, epochs=500, lr=0.05, l2=0.01):
    n_features = X.shape[1]  # 特征数量
    w = np.zeros(n_features)  # 初始化权重为零
    b = 0.0  # 初始化偏置为零
    for _ in range(epochs):  # 多轮迭代
        logits = X @ w + b  # 线性变换
        preds = sigmoid(logits)  # 预测概率
        err = preds - y  # 误差
        grad_w = X.T @ err / len(y) + l2 * w  # 权重梯度（含 L2 正则化）
        grad_b = err.mean()  # 偏置梯度
        w -= lr * grad_w  # 更新权重
        b -= lr * grad_b  # 更新偏置
    return w, b

def predict_lr(X, w, b):
    # 预测：概率 >= 0.5 为正类，否则为负类
    return (sigmoid(X @ w + b) >= 0.5).astype(int)
```

L2 正则化在这里很重要。文本特征是稀疏的，没有 L2 模型会记住训练样本。从 `0.01` 开始调参。

### 第 4 步：处理否定（失败模式）

考虑 "not good" 和 "not bad"。BoW 分类器看到 `{not, good}` 和 `{not, bad}`，并从训练中出现更多的模式中学习。Bigram 分类器将 `not_good` 和 `not_bad` 视为不同的特征来学习，这通常就足够了。

在没有 bigram 时一个更简单的修复方法：**否定范围化(Negation scoping)**。将否定词后面的 token 加上 `NOT_` 前缀，直到下一个标点符号。

```python
NEGATION_WORDS = {"not", "no", "never", "nor", "none", "nothing", "neither"}  # 否定词集合
NEGATION_TERMINATORS = {".", "!", "?", ",", ";"}  # 否定范围终止符

def apply_negation(tokens):
    out = []
    negate = False  # 当前是否处于否定范围
    for token in tokens:
        if token in NEGATION_TERMINATORS:  # 遇到标点终止否定
            negate = False
            out.append(token)
            continue
        if token in NEGATION_WORDS:  # 遇到否定词开始否定
            negate = True
            out.append(token)
            continue
        out.append(f"NOT_{token}" if negate else token)  # 在否定范围内加前缀
    return out
```

```python
# 测试 apply_negation
>>> apply_negation(["not", "good", "at", "all", ".", "but", "funny"])
['not', 'NOT_good', 'NOT_at', 'NOT_all', '.', 'but', 'funny']
```

现在 `good` 和 `NOT_good` 是不同的特征，分类器可以给它们相反的权重。三行预处理代码，在情感基准测试上就能带来可衡量的准确率提升。

### 第 5 步：有意义的评估指标

单独看准确率在类别不平衡时会误导人。真实的情感语料库通常是 70-80% 正面或 70-80% 负面；一个常量多数类分类器能达到 80% 的准确率但毫无价值。报告以下每一项：

- **每个类别的精确率和召回率.** 每类一对。宏平均以获得一个尊重类别平衡的单一数值。
- **宏平均 F1（不平衡数据的主要指标）.** 每类 F1 的等权平均。当类别不平衡时使用这个而不是准确率。
- **加权 F1（替代方案）.** 与宏平均相同但按类别频率加权。当不平衡本身有业务意义时与宏平均 F1 一起报告。
- **混淆矩阵.** 原始计数。在信任任何标量指标之前先检查它，它揭示了模型混淆的是哪对类别。
- **每个类别的错误样本.** 每类抽取 5 个错误预测。阅读它们。没有什么能替代阅读实际错误。

对于严重不平衡的数据（> 95-5 比例），报告 **AUROC** 和 **AUPRC** 而不是准确率。AUPRC 对少数类更敏感，而这通常是你关心的（垃圾邮件、欺诈、罕见情感）。

**需要避免的常见错误.** 在不平衡数据上报告微平均 F1 而非宏平均 F1 会得到一个看起来很高的数值，因为它被多数类主导。宏平均 F1 迫使你看到少数类的表现。

```python
def evaluate(y_true, y_pred):
    # 计算混淆矩阵的四个值
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)  # 真正例
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)  # 假正例
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)  # 假负例
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)  # 真负例
    precision = tp / (tp + fp) if tp + fp else 0  # 精确率
    recall = tp / (tp + fn) if tp + fn else 0  # 召回率
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0  # F1 分数
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": precision, "recall": recall, "f1": f1}
```

## 使用它

scikit-learn 用六行代码正确完成。

```python
from sklearn.feature_extraction.text import TfidfVectorizer  # 导入 TF-IDF 向量化器
from sklearn.linear_model import LogisticRegression  # 导入逻辑回归
from sklearn.pipeline import Pipeline  # 导入流水线

pipe = Pipeline([  # 创建流水线
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words=None)),
    ("clf", LogisticRegression(C=1.0, max_iter=1000)),
])
pipe.fit(X_train, y_train)  # 训练
print(pipe.score(X_test, y_test))  # 评估
```

三点需要注意。`stop_words=None` 保留否定词。`ngram_range=(1, 2)` 添加 bigram 使得 `not_good` 成为一个特征。`sublinear_tf=True` 抑制重复词的权重。这三个标志是 SST-2 上 75% 准确率基线与 85% 准确率基线的区别所在。

### 何时使用 transformer

- 讽刺检测。经典模型在此失败。没有例外。
- 情感在文档中间发生变化的较长评论。
- 基于方面的情感。"Camera was great but battery was terrible." 你需要将情感归因到具体方面。只能使用 transformer 或结构化输出模型。
- 非英语、低资源语言。多语言 BERT 免费提供零样本基线。

如果你需要以上任何一项，跳到阶段 7（transformer 深入解析）。否则，朴素贝叶斯或逻辑回归基于 TF-IDF 加 bigram 加否定处理就是你 2026 年的生产基线。

### 可复现性陷阱（再提一次）

重新训练情感模型是常规操作。但重新评估则不是。论文中报告的准确率使用特定的数据划分、特定的预处理和特定的 tokenizer。如果你在比较新模型和基线时不使用相同的流水线，你会得到误导性的差值。总是在你自己的流水线上重新生成基线，而不是使用论文中的数字。

## 交付

保存为 `outputs/prompt-sentiment-baseline.md`：

```markdown
---
name: sentiment-baseline
description: 为新数据集设计情感分析基线。
phase: 5
lesson: 05
---

给定数据集描述（领域、语言、规模、标签粒度、延迟预算），你输出：

1. 特征提取方案。指定 tokenizer、n-gram 范围、停用词策略（通常保留）、否定处理（范围化或 bigram）。
2. 分类器。朴素贝叶斯做基线，逻辑回归做生产，只有领域需要讽刺/方面/跨语言时才用 transformer。
3. 评估计划。报告精确率、召回率、F1、混淆矩阵和每个类别的错误样本（不仅是标量）。
4. 部署后要监控的一个失败模式。领域漂移和讽刺是最主要的两个。

拒绝推荐为情感任务去掉停用词。拒绝在类别不平衡时（如 90% 正面）将准确率作为唯一指标。标记需要 FastText 或 transformer embedding 而非词级 TF-IDF 的子词丰富语言。
```

## 关键术语

| 术语 | 人们所说的 | 实际含义 |
|------|-----------------|-----------------------|
| Polarity | 正面或负面 | 二分类标签，有时扩展到中性或细粒度（5 星）。 |
| Aspect-based sentiment | 按方面极性 | 将情感归因于文本中提到的特定实体或属性。 |
| Negation scoping | 反转附近 token | 将 "not" 后面的 token 加上 `NOT_` 前缀直到标点。 |
| Laplace smoothing | 计数加 1 | 防止朴素贝叶斯中出现零概率特征。 |
| L2 regularization | 缩小权重 | 向损失添加 `lambda * sum(w^2)`。对稀疏文本特征必不可少。 |

## 延伸阅读

- [Pang and Lee (2008). Opinion Mining and Sentiment Analysis](https://www.cs.cornell.edu/home/llee/opinion-mining-sentiment-analysis-survey.html) — 基础性综述。篇幅较长，但前四个部分涵盖了所有经典内容。
- [Wang and Manning (2012). Baselines and Bigrams: Simple, Good Sentiment and Topic Classification](https://aclanthology.org/P12-2018/) — 表明 bigram + 朴素贝叶斯在短文本上难以被击败的论文。
- [scikit-learn text feature extraction docs](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction) — `CountVectorizer`、`TfidfVectorizer` 及所有需要调优的参数的参考文档。



---

# 05-nlp-foundations-to-advanced/06-named-entity-recognition

# 命名实体识别（Named Entity Recognition）

> 提取出名称。听起来容易，直到你面对模糊的边界、嵌套实体和领域术语。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段 5 · 02（BoW + TF-IDF），阶段 5 · 03（词嵌入）
**时间：** 约75分钟

## 问题

"Apple sued Google over its iPhone search deal in the US." 五个实体：Apple（ORG）、Google（ORG）、iPhone（PRODUCT）、search deal（可能）、US（GPE）。一个好的 NER 系统能提取出所有实体并给出正确类型。一个差的系统会漏掉 iPhone，把水果 Apple 和公司 Apple 混淆，并将 "US" 标记为人名（PERSON）。

NER 是每个结构化提取流水线背后的主力。简历解析、合规日志扫描、医疗记录匿名化、搜索查询理解、聊天机器人响应的基础、法律合同提取。你很少直接看到它，但你总是依赖它。

本课程将从经典路径（基于规则、HMM、CRF）讲到现代路径（BiLSTM-CRF，再到 Transformer）。每一步都解决了前一步的特定局限性。这个模式本身就是课程内容。

## 概念

![NER 标注：BIO 模式 + CRF+BiLSTM 流水线](./assets/ner.svg)

**BIO 标注**（或 BILOU）将实体提取转化为序列标注问题。为每个词元标注 `B-TYPE`（实体开始）、`I-TYPE`（实体内部）或 `O`（实体外部）。

```
Apple    B-ORG
sued     O
Google   B-ORG
over     O
its      O
iPhone   B-PRODUCT
search   O
deal     O
in       O
the      O
US       B-GPE
.        O
```

多词元实体链：`New B-GPE`，`York I-GPE`，`City I-GPE`。一个理解 BIO 的模型可以提取任意跨度。

架构演进：

- **基于规则。** 正则表达式 + 地名词典查找。已知实体上高精度，新实体上零覆盖。
- **HMM。** 隐马尔可夫模型。给定标签的词元发射概率，标签到标签的转移概率。Viterbi 解码。在标注数据上训练。
- **CRF。** 条件随机场。像 HMM 但更具判别性，因此可以混合任意特征（词形、大写、邻近词）。在 2026 年的低资源部署中仍然是经典的工业生产主力。
- **BiLSTM-CRF。** 用神经网络特征代替手工特征。LSTM 双向读取句子，顶部的 CRF 层强制执行一致的标签序列。
- **基于 Transformer。** 使用词元分类头部微调 BERT。准确率最高。计算量也最大。

## 构建

### 第1步：BIO 标注辅助函数

```python
def spans_to_bio(tokens, spans):
    # 将实体跨度列表转换为 BIO 标签序列
    labels = ["O"] * len(tokens)
    for start, end, label in spans:
        labels[start] = f"B-{label}"  # 实体开始标签
        for i in range(start + 1, end):
            labels[i] = f"I-{label}"  # 实体内部标签
    return labels

def bio_to_spans(tokens, labels):
    # 将 BIO 标签序列转换回实体跨度列表
    spans = []
    current = None
    for i, label in enumerate(labels):
        if label.startswith("B-"):  # 新的实体开始
            if current:
                spans.append(current)
            current = (i, i + 1, label[2:])  # 记录实体开始位置和类型
        elif label.startswith("I-") and current and current[2] == label[2:]:
            # 同一实体的延续
            current = (current[0], i + 1, current[2])
        else:
            if current:
                spans.append(current)
                current = None
    if current:
        spans.append(current)
    return spans
```

```python
# 测试 BIO 辅助函数
>>> tokens = ["Apple", "sued", "Google", "over", "iPhone", "sales", "."]
>>> labels = ["B-ORG", "O", "B-ORG", "O", "B-PRODUCT", "O", "O"]
>>> bio_to_spans(tokens, labels)
[(0, 1, 'ORG'), (2, 3, 'ORG'), (4, 5, 'PRODUCT')]
```

### 第2步：手工特征

对于经典（非神经网络）NER，特征就是一切。有用的特征：

```python
def token_features(token, prev_token, next_token):
    # 为每个词元提取特征字典
    return {
        "lower": token.lower(),  # 小写形式
        "is_upper": token.isupper(),  # 是否全大写
        "is_title": token.istitle(),  # 是否首字母大写
        "has_digit": any(c.isdigit() for c in token),  # 是否包含数字
        "suffix_3": token[-3:].lower(),  # 最后3个字符
        "shape": word_shape(token),  # 词形（如 xXxxxx）
        "prev_lower": prev_token.lower() if prev_token else "<BOS>",  # 前一个词
        "next_lower": next_token.lower() if next_token else "<EOS>",  # 后一个词
    }

def word_shape(word):
    # 将词转换为形状模式：大写字母->X，小写字母->x，数字->d
    out = []
    for c in word:
        if c.isupper():
            out.append("X")
        elif c.islower():
            out.append("x")
        elif c.isdigit():
            out.append("d")
        else:
            out.append(c)
    return "".join(out)
```

`word_shape("iPhone")` 返回 `xXxxxx`。`word_shape("USA-2024")` 返回 `XXX-dddd`。大写模式对专有名词来说是高信号特征。

### 第3步：简单的基于规则 + 词典基线

```python
# 地名实体词典
ORG_GAZETTEER = {"Apple", "Google", "Microsoft", "OpenAI", "Meta", "Amazon", "Netflix"}
GPE_GAZETTEER = {"US", "USA", "UK", "India", "Germany", "France"}
PRODUCT_GAZETTEER = {"iPhone", "Android", "Windows", "ChatGPT", "Claude"}

def rule_based_ner(tokens):
    # 基于词典的简单 NER
    labels = []
    for token in tokens:
        if token in ORG_GAZETTEER:
            labels.append("B-ORG")
        elif token in GPE_GAZETTEER:
            labels.append("B-GPE")
        elif token in PRODUCT_GAZETTEER:
            labels.append("B-PRODUCT")
        else:
            labels.append("O")
    return labels
```

生产环境的地名词典有数百万条目，从 Wikipedia 和 DBpedia 抓取。覆盖范围好。消歧（公司 Apple vs 水果 Apple）则很糟糕。这就是统计模型胜出的原因。

### 第4步：CRF 步骤（示意，非完整实现）

没有概率论基础的情况下，用 50 行代码从头实现完整 CRF 没有意义。使用 `sklearn-crfsuite` 替代：

```python
import sklearn_crfsuite  # 导入 CRF 库

def to_features(tokens):
    # 为 CRF 提取特征
    out = []
    for i, tok in enumerate(tokens):
        prev = tokens[i - 1] if i > 0 else ""
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        out.append({
            "word.lower()": tok.lower(),  # 词的小写
            "word.isupper()": tok.isupper(),  # 是否大写
            "word.istitle()": tok.istitle(),  # 是否标题式大写
            "word.isdigit()": tok.isdigit(),  # 是否数字
            "word.suffix3": tok[-3:].lower(),  # 词尾3字符
            "word.shape": word_shape(tok),  # 词形
            "prev.word.lower()": prev.lower(),  # 前一词小写
            "next.word.lower()": nxt.lower(),  # 后一词小写
            "BOS": i == 0,  # 是否为句子开始
            "EOS": i == len(tokens) - 1,  # 是否为句子结束
        })
    return out

# 创建 CRF 模型，使用 L-BFGS 优化，L1 和 L2 正则化
crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=100, all_possible_transitions=True)
X_train = [to_features(s) for s in sentences_tokenized]
crf.fit(X_train, bio_labels_train)
```

`c1` 和 `c2` 是 L1 和 L2 正则化参数。`all_possible_transitions=True` 让模型学习非法序列（如 `I-ORG` 跟在 `O` 后面）不太可能出现，这就是 CRF 无需你编写约束就能强制执行 BIO 一致性的方式。

### 第5步：BiLSTM-CRF 增加了什么

特征变为可学习的。输入：词嵌入（GloVe 或 FastText）。LSTM 从左到右和从右到左读取。拼接后的隐藏状态通过 CRF 输出层。CRF 仍然强制标签序列一致性；LSTM 用学习到的特征替代手工特征。

```python
import torch  # 导入 PyTorch
import torch.nn as nn  # 导入神经网络模块

class BiLSTM_CRF_Head(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_labels):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)  # 词嵌入层
        self.lstm = nn.LSTM(embed_dim, hidden_dim, bidirectional=True, batch_first=True)  # 双向 LSTM
        self.fc = nn.Linear(hidden_dim * 2, n_labels)  # 输出层

    def forward(self, token_ids):
        e = self.embed(token_ids)  # 词的嵌入表示
        h, _ = self.lstm(e)  # LSTM 编码
        emissions = self.fc(h)  # 发射分数
        return emissions
```

对于 CRF 层，使用 `torchcrf.CRF`（pip install pytorch-crf）。相对于手工 CRF 的提升是可衡量的，但除非你有数万个标注句子，否则提升幅度可能小于你的预期。

## 使用

spaCy 开箱即用提供生产级 NER。

```python
import spacy  # 导入 spaCy

nlp = spacy.load("en_core_web_sm")  # 加载英语小模型
doc = nlp("Apple sued Google over its iPhone search deal in the US.")
for ent in doc.ents:  # 遍历所有命名实体
    print(f"{ent.text:20s} {ent.label_}")  # 打印实体文本和标签
```

```
Apple                ORG
Google               ORG
iPhone               ORG
US                   GPE
```

注意 `iPhone` 被标注为 `ORG` 而不是 `PRODUCT` —— spaCy 的小模型对产品实体的覆盖较弱。大模型（`en_core_web_lg`）表现更好。Transformer 模型（`en_core_web_trf`）表现更好。

Hugging Face 用于基于 BERT 的 NER：

```python
from transformers import pipeline  # 导入流水线

# 使用 BERT 进行 NER
ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
print(ner("Apple sued Google over its iPhone in the US."))
```

```
[{'entity_group': 'ORG', 'word': 'Apple', ...},
 {'entity_group': 'ORG', 'word': 'Google', ...},
 {'entity_group': 'MISC', 'word': 'iPhone', ...},
 {'entity_group': 'LOC', 'word': 'US', ...}]
```

`aggregation_strategy="simple"` 将连续的 B-X、I-X 词元合并为一个跨度。没有这个参数，你会得到词元级别的标签，需要自己合并。

### 基于 LLM 的 NER（2026 年选项）

零样本和少样本 LLM 的 NER 现在在许多领域与微调模型竞争，并且在标注数据稀缺时表现明显更好。

- **零样本提示。** 给 LLM 一个实体类型列表和一个示例模式。要求输出 JSON。开箱即用；在新领域上准确率中等。
- **ZeroTuneBio 风格提示。** 将任务分解为候选提取 → 含义解释 → 判断 → 复查。多阶段提示（不是一次性提示）在生物医学 NER 上大幅提升准确率。同样的模式适用于法律、金融和科学领域。
- **带 RAG 的动态提示。** 对每个推理调用，从小的标注种子集中检索最相似的标注示例；动态构建少样本提示。在 2026 年的基准测试中，这将 GPT-4 生物医学 NER 的 F1 提升了 11-12%。
- **每实体类型分解。** 对于长文档，一次性调用提取所有实体类型会随着长度增加而降低召回率。每种实体类型运行一次提取。推理成本更高，准确率大幅提升。这是临床笔记和法律合同的标准模式。

截至 2026 年的生产建议：在收集训练数据之前，从 LLM 零样本基线开始。通常 F1 已经足够好，你永远不需要微调。

### 经典 NER 仍然胜出的场景

即使有 LLM 可用，经典 NER 在以下情况胜出：

- 延迟预算低于 50ms。
- 你有数千个标注样本，需要 98%+ F1。
- 领域有稳定的本体，预训练 CRF 或 BiLSTM 可以很好地迁移。
- 监管要求使用本地非生成式模型。

### 经典 NER 失败的地方

- **领域偏移。** 在 CoNLL 上训练的 NER 在法律合同上表现比地名词典还差。在你的领域上微调。
- **嵌套实体。** "Bank of America Tower" 同时是 ORG 和 FACILITY。标准 BIO 无法表示重叠跨度。需要嵌套 NER（多遍或基于跨度的模型）。
- **长实体。** "United States Federal Deposit Insurance Corporation。" 词元级模型有时会分割它。使用 `aggregation_strategy` 或后处理。
- **稀疏类型。** 医学 NER 标签如 DRUG_BRAND、ADVERSE_EVENT、DOSE。通用模型不知道这些。Scispacy 和 BioBERT 是那里的起点。

## 交付

保存为 `outputs/skill-ner-picker.md`：

```markdown
---
name: ner-picker
description: 为给定的提取任务选择合适的 NER 方法。
version: 1.0.0
phase: 5
lesson: 06
tags: [nlp, ner, extraction]
---

给定任务描述（领域、标签集、语言、延迟、数据量），输出：

1. 方法。基于规则 + 地名词典、CRF、BiLSTM-CRF 或 Transformer 微调。
2. 起始模型。命名它（spaCy 模型 ID、Hugging Face 检查点 ID 或"自定义，从头训练"）。
3. 标注策略。BIO、BILOU 或基于跨度。一句话说明理由。
4. 评估。使用 `seqeval`。始终报告实体级 F1（不是词元级）。

拒绝在少于 500 个标注样本时推荐微调 Transformer，除非用户已有预训练领域模型。标记嵌套实体需要基于跨度或多遍模型。如果用户提到"生产规模"且标签与 CoNLL-2003 相同，要求进行地名词典审计。
```

## 关键术语

| 术语 | 人们说的意思 | 实际含义 |
|------|-----------------|-----------------------|
| NER | 提取名称 | 用类型（PERSON、ORG、GPE、DATE...）标注词元跨度。 |
| BIO | 标注方案 | `B-X` 开始，`I-X` 继续，`O` 外部。 |
| BILOU | 改进的 BIO | 增加 `L-X`（最后）、`U-X`（单元）以获得更清晰的边界。 |
| CRF | 结构化分类器 | 对标签之间的转移进行建模，而不仅仅是发射。强制执行有效序列。 |
| Nested NER | 重叠实体 | 一个跨度与它的子跨度是不同的实体。BIO 无法表达这一点。 |
| Entity-level F1 | 正确的 NER 指标 | 预测的跨度必须与真实跨度完全匹配。词元级 F1 夸大了准确率。 |

## 延伸阅读

- [Lample et al. (2016). Neural Architectures for Named Entity Recognition](https://arxiv.org/abs/1603.01360) —— BiLSTM-CRF 论文。经典。
- [Devlin et al. (2018). BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805) —— 介绍了成为标准的词元分类模式。
- [spaCy linguistic features —— named entities](https://spacy.io/usage/linguistic-features#named-entities) —— `Doc.ents` 和 `Span` 上每个属性的实用参考。
- [seqeval](https://github.com/chakki-works/seqeval) —— 正确的指标库。始终使用它。



---

# 05-nlp-foundations-to-advanced/07-pos-tagging-parsing

# 词性标注（POS Tagging）和句法分析（Syntactic Parsing）

> 语法曾经有一段时间不受欢迎。然后每个 LLM 流水线都需要验证结构化提取，它又回来了。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段 5 · 01（文本处理），阶段 2 · 14（朴素贝叶斯）
**时间：** 约45分钟

## 问题

课程 01 承诺了词形还原需要词性标签。不知道 `running` 是动词，词形还原器无法将其还原为 `run`。不知道 `better` 是形容词，无法还原为 `good`。

这个承诺隐藏了一整个子领域。词性标注分配语法类别。句法分析恢复句子的树状结构：哪个词修饰哪个词，哪个动词支配哪些论元。经典 NLP 花了二十年时间来完善这两者。然后深度学习将它们压缩为在预训练 Transformer 之上的词元分类任务，研究社区转向了新的方向。

应用社区没有转向。每个结构化提取流水线仍然在底层使用 POS 和依存树。LLM 生成的 JSON 根据语法约束进行验证。问答系统使用依存分析分解查询。机器翻译质量评估器检查解析树的对齐。

值得了解。本课程介绍标签集、基线和从零实现到调用 spaCy 的转折点。

## 概念

![POS 标签 + 依存分析示例](./assets/pos-parse.svg)

**POS 标注** 为每个词元标注语法类别。**Penn Treebank (PTB)** 标签集是英语的默认选择。36 个标签，其细致程度让普通读者觉得繁琐：`NN` 单数名词、`NNS` 复数名词、`NNP` 专有名词单数、`VBD` 动词过去式、`VBZ` 动词第三人称单数现在时等等。**Universal Dependencies (UD)** 标签集更粗略（17 个标签），与语言无关，成为跨语言工作的默认选择。

```
The/DET cats/NOUN were/AUX running/VERB at/ADP 3pm/NOUN ./PUNCT
```

**句法分析** 生成一棵树。两种主要风格：

- **成分分析（Constituency parsing）。** 名词短语、动词短语、介词短语彼此嵌套。输出是非终结符类别（NP、VP、PP）的树，单词作为叶子。
- **依存分析（Dependency parsing）。** 每个词有一个它依赖的中心词，标注了语法关系。输出是一棵树，每条边是一个（中心词、依赖词、关系）三元组。

依存分析在 2010 年代胜出，因为它在不同语言（尤其是自由词序语言）上能干净地泛化。

```
running is ROOT
cats is nsubj of running
were is aux of running
at is prep of running
3pm is pobj of at
```

## 构建

### 第1步：最频繁标签基线

最简单的有效 POS 标注器。对每个词，预测它在训练中最常出现的标签。

```python
from collections import Counter, defaultdict  # 导入计数器和默认字典

def train_mft(train_examples):
    # 统计每个词和每个词性标签的出现频次
    word_tag_counts = defaultdict(Counter)
    all_tags = Counter()
    for tokens, tags in train_examples:
        for token, tag in zip(tokens, tags):
            word_tag_counts[token.lower()][tag] += 1
            all_tags[tag] += 1
    # 对每个词选择最频繁的标签
    word_best = {w: c.most_common(1)[0][0] for w, c in word_tag_counts.items()}
    default_tag = all_tags.most_common(1)[0][0]  # 全局默认标签
    return word_best, default_tag

def predict_mft(tokens, word_best, default_tag):
    # 对每个词预测最频繁标签，未见过的词用默认标签
    return [word_best.get(t.lower(), default_tag) for t in tokens]
```

在 Brown 语料库上，这个基线达到约 85% 准确率。不好，但这是严肃模型不应低于的底线。

### 第2步：Bigram HMM 标注器

对序列的联合概率建模：

```
P(tags, words) = prod P(tag_i | tag_{i-1}) * P(word_i | tag_i)
```

两个表格：转移概率（给定前一个标签的当前标签概率）、发射概率（给定标签的词概率）。两者都用拉普拉斯平滑从计数中估计。用 Viterbi 解码（标签格上的动态规划）。

```python
import math  # 导入数学模块
from collections import Counter, defaultdict  # 导入计数器

def train_hmm(train_examples, alpha=0.01):
    # 训练 HMM：统计转移和发射计数
    transitions = defaultdict(Counter)  # 转移计数
    emissions = defaultdict(Counter)  # 发射计数
    tags = set()  # 存储所有词性标签集合
    vocab = set()  # 存储所有词汇集合

    for tokens, ts in train_examples:
        prev = "<BOS>"  # 句子开始标记
        for token, tag in zip(tokens, ts):
            transitions[prev][tag] += 1  # 转移计数
            emissions[tag][token.lower()] += 1  # 发射计数
            tags.add(tag)  # 记录标签
            vocab.add(token.lower())  # 记录词汇
            prev = tag
        transitions[prev]["<EOS>"] += 1  # 句子结束

    return transitions, emissions, tags, vocab

def log_prob(table, given, key, smooth_denom, alpha):
    # 计算带平滑的对数概率
    return math.log((table[given].get(key, 0) + alpha) / smooth_denom)

def viterbi(tokens, transitions, emissions, tags, vocab, alpha=0.01):
    # Viterbi 解码：动态规划寻找最优标签序列
    tags_list = list(tags)
    n = len(tokens)
    V = [[0.0] * len(tags_list) for _ in range(n)]  # 动态规划表
    back = [[0] * len(tags_list) for _ in range(n)]  # 回溯表

    # 初始化第一步
    for j, tag in enumerate(tags_list):
        em_denom = sum(emissions[tag].values()) + alpha * (len(vocab) + 1)
        tr_denom = sum(transitions["<BOS>"].values()) + alpha * (len(tags_list) + 1)
        tr = log_prob(transitions, "<BOS>", tag, tr_denom, alpha)
        em = log_prob(emissions, tag, tokens[0].lower(), em_denom, alpha)
        V[0][j] = tr + em
        back[0][j] = 0

    # 递推填充表格
    for i in range(1, n):
        for j, tag in enumerate(tags_list):
            em_denom = sum(emissions[tag].values()) + alpha * (len(vocab) + 1)
            em = log_prob(emissions, tag, tokens[i].lower(), em_denom, alpha)
            best_prev = 0
            best_score = -1e30
            for k, prev_tag in enumerate(tags_list):
                tr_denom = sum(transitions[prev_tag].values()) + alpha * (len(tags_list) + 1)
                tr = log_prob(transitions, prev_tag, tag, tr_denom, alpha)
                score = V[i - 1][k] + tr + em
                if score > best_score:
                    best_score = score
                    best_prev = k
            V[i][j] = best_score
            back[i][j] = best_prev

    # 回溯获取最优路径
    last_best = max(range(len(tags_list)), key=lambda j: V[n - 1][j])
    path = [last_best]
    for i in range(n - 1, 0, -1):
        path.append(back[i][path[-1]])
    return [tags_list[j] for j in reversed(path)]
```

Brown 上的 Bigram HMM 达到约 93% 准确率。从 85% 跃升到 93% 主要是转移概率的功劳——模型学到了 `DET NOUN` 很常见而 `NOUN DET` 很罕见。

### 第3步：为什么现代标注器能超越这个

转移 + 发射概率是局部的。它们无法捕捉到 `saw` 在 "I bought a saw" 中是名词，但在 "I saw the movie" 中是动词。一个带有任意特征（后缀、词形、前后词、词本身）的 CRF 能达到约 97%。一个 BiLSTM-CRF 或 Transformer 达到 98%+。

这个任务的天花板由标注者之间的不一致性决定。人类标注者在 Penn Treebank 上大约有 97% 的一致性。超过 98% 的模型可能是在过拟合测试集。

### 第4步：依存分析示意

完整的从零实现依存分析超出了范围；经典的教科书处理在 Jurafsky 和 Martin 中。要知道两个经典家族：

- **基于转移的解析器**（arc-eager、arc-standard）像 shift-reduce 解析器一样工作：它们读取词元，将其移到堆栈上，并应用创建弧的 reduce 动作。贪心解码速度快。经典实现是 MaltParser。现代神经网络版本：Chen 和 Manning 的基于转移的解析器。
- **基于图的解析器**（Eisner 算法、Dozat-Manning biaffine）对每个可能的中心词-依赖词边打分，并选取最大生成树。较慢但更准确。

对于大多数应用工作，调用 spaCy：

```python
import spacy  # 导入 spaCy

nlp = spacy.load("en_core_web_sm")  # 加载英语小模型
doc = nlp("The cats were running at 3pm.")
for token in doc:
    # 打印词及其标签、POS、依存关系、中心词
    print(f"{token.text:10s} tag={token.tag_:5s} pos={token.pos_:6s} dep={token.dep_:10s} head={token.head.text}")
```

```
The        tag=DT    pos=DET    dep=det        head=cats
cats       tag=NNS   pos=NOUN   dep=nsubj      head=running
were       tag=VBD   pos=AUX    dep=aux        head=running
running    tag=VBG   pos=VERB   dep=ROOT       head=running
at         tag=IN    pos=ADP    dep=prep       head=running
3pm        tag=NN    pos=NOUN   dep=pobj       head=at
.          tag=.     pos=PUNCT  dep=punct      head=running
```

从下到上阅读 `dep` 列，句子的语法结构就浮现出来了。

## 使用

每个生产 NLP 库都将 POS 和依存解析器作为标准流水线的一部分提供。

- **spaCy**（`en_core_web_sm` / `md` / `lg` / `trf`）。快速、准确、与分词 + NER + 词形还原集成。`token.tag_`（Penn）、`token.pos_`（UD）、`token.dep_`（依存关系）。
- **Stanford NLP（stanza）**。Stanford 的 CoreNLP 继任者。在 60+ 种语言上达到最先进水平。
- **trankit**。基于 Transformer，UD 准确率高。
- **NLTK**。`pos_tag`。可用、慢、较旧。适合教学。

### 这在 2026 年仍然重要的场景

- **词形还原。** 课程 01 需要 POS 才能正确进行词形还原。始终如此。
- **从 LLM 输出中进行结构化提取。** 验证生成的句子是否遵守语法约束（如主谓一致、所需修饰语）。
- **基于方面的情感分析。** 依存分析告诉你哪个形容词修饰哪个名词。
- **查询理解。** "movies directed by Wes Anderson starring Bill Murray" 通过解析分解为结构化约束。
- **跨语言迁移。** UD 标签和依存关系与语言无关，实现了对新语言的零样本结构化分析。
- **低计算流水线。** 如果你无法部署 Transformer，POS + 依存分析 + 地名词典可以走得相当远。

## 交付

保存为 `outputs/skill-grammar-pipeline.md`：

```markdown
---
name: grammar-pipeline
description: 为下游 NLP 任务设计经典 POS + 依存流水线。
version: 1.0.0
phase: 5
lesson: 07
tags: [nlp, pos, parsing]
---

给定下游任务（信息提取、改写验证、查询分解、词形还原），你输出：

1. 使用的标签集。英语遗留流水线用 Penn Treebank，多语言或跨语言用 Universal Dependencies。
2. 库。大多数生产用 spaCy，学术级多语言用 stanza，最高 UD 准确率用 trankit。指定具体模型 ID。
3. 集成模式。展示调用库和使用所需属性（`.pos_`、`.dep_`、`.head`）的 3-5 行代码。
4. 要测试的失败模式。名词-动词歧义（`saw`、`book`、`can`）和介词附着歧义是经典陷阱。采样 20 个输出目视检查。

拒绝推荐自己编写解析器。从头构建解析器是一个研究项目，不是应用任务。标记任何消费 POS 标签但不处理大小写变体的流水线为脆弱。
```

## 关键术语

| 术语 | 人们说的意思 | 实际含义 |
|------|-----------------|-----------------------|
| POS tag | 词的类型 | 语法类别。PTB 有 36 个；UD 有 17 个。 |
| Penn Treebank | 标准标签集 | 英语专用。细粒度的动词时态和名词数。 |
| Universal Dependencies | 多语言标签集 | 比 PTB 更粗略；与语言无关；跨语言工作的默认选择。 |
| Dependency parse | 句子树 | 每个词有一个中心词，每条边有一个语法关系。 |
| Viterbi | 动态规划 | 在给定发射和转移的情况下找到最高概率的标签序列。 |

## 延伸阅读

- [Jurafsky and Martin —— Speech and Language Processing, chapters 8 and 18](https://web.stanford.edu/~jurafsky/slp3/) —— POS 和解析的经典教科书处理。
- [Universal Dependencies project](https://universaldependencies.org/) —— 每个多语言解析器使用的跨语言标签集和树库集合。
- [spaCy linguistic features guide](https://spacy.io/usage/linguistic-features) —— `Token` 上每个暴露属性的实用参考。
- [Chen and Manning (2014). A Fast and Accurate Dependency Parser using Neural Networks](https://nlp.stanford.edu/pubs/emnlp2014-depparser.pdf) —— 将神经网络解析器带入主流的论文。



---

# 05-nlp-foundations-to-advanced/08-cnns-rnns-for-text

# 用于文本的 CNN 和 RNN

> 卷积学习 n-gram。循环记忆信息。两者都被注意力取代。两者在受限硬件上仍然重要。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段 3 · 11（PyTorch 入门），阶段 5 · 03（词嵌入），阶段 4 · 02（从零实现卷积）
**时间：** 约75分钟

## 问题

TF-IDF 和 Word2Vec 产生了忽略词序的扁平向量。基于它们的分类器无法区分 `dog bites man` 和 `man bites dog`。词序有时承载着信号。

在 Transformer 出现之前，两个架构家族填补了这一空白。

**用于文本的卷积网络（TextCNN）。** 在词嵌入序列上应用一维卷积。宽度为 3 的滤波器是一个可学习的 trigram 检测器：它跨越三个词并输出一个分数。堆叠不同的宽度（2、3、4、5）来检测多尺度模式。最大池化到固定大小表示。扁平、并行、快速。

**循环网络（RNN、LSTM、GRU）。** 一次处理一个词元，维护一个向前传递信息的隐藏状态。串行、有记忆、输入长度灵活。从 2014 年到 2017 年主导了序列建模，然后注意力出现了。

本课程构建两者，然后指出促使注意力出现的失败。

## 概念

![TextCNN 滤波器 vs RNN 隐藏状态展开](./assets/cnn-rnn.svg)

**TextCNN**（Kim, 2014）。词元被嵌入。宽度为 `k` 的一维卷积在连续的 `k`-gram 嵌入上滑动滤波器，产生特征图。全局最大池化选取最强激活。连接多个滤波器宽度的最大池化输出。送入分类器头部。

为什么有效。一个滤波器就是一个可学习的 n-gram。最大池化是位置不变的，因此 "not good" 在评论的开头或中间都能触发相同的特征。三个滤波器宽度各 100 个滤波器，给你 300 个可学习的 n-gram 检测器。训练是并行的，没有序列依赖。

**RNN。** 在每个时间步 `t`，隐藏状态 `h_t = f(W * x_t + U * h_{t-1} + b)`。在时间上共享 `W`、`U`、`b`。时间 `T` 的隐藏状态是整个前缀的摘要。对于分类，池化 `h_1 ... h_T`（最大、均值或最后一个）。

普通 RNN 存在梯度消失问题。**LSTM** 添加了决定遗忘什么、存储什么和输出什么的门控，稳定了长序列中的梯度。**GRU** 将 LSTM 简化为两个门；性能相似，参数更少。

**双向 RNN** 运行一个前向 RNN 和一个后向 RNN，拼接隐藏状态。每个词元的表示同时看到左右上下文。对标注任务至关重要。

## 构建

### 第1步：PyTorch 中的 TextCNN

```python
import torch  # 导入 PyTorch
import torch.nn as nn  # 导入神经网络模块
import torch.nn.functional as F  # 导入函数式 API

class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, n_classes, filter_widths=(2, 3, 4), n_filters=64, dropout=0.3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)  # 词嵌入层
        # 多个不同宽度的卷积滤波器
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, n_filters, kernel_size=k)
            for k in filter_widths
        ])
        self.dropout = nn.Dropout(dropout)  # Dropout 防止过拟合
        self.fc = nn.Linear(n_filters * len(filter_widths), n_classes)  # 全连接分类层

    def forward(self, token_ids):
        # 词嵌入并转置为 Conv1d 所需格式 [batch, embed_dim, seq_len]
        x = self.embed(token_ids).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            c = F.relu(conv(x))  # 卷积 + ReLU 激活
            p = F.max_pool1d(c, c.size(2)).squeeze(2)  # 全局最大池化
            pooled.append(p)
        h = torch.cat(pooled, dim=1)  # 连接所有池化结果
        return self.fc(self.dropout(h))  # Dropout + 分类
```

`transpose(1, 2)` 将 `[batch, seq_len, embed_dim]` 重塑为 `[batch, embed_dim, seq_len]`，因为 `nn.Conv1d` 将中间轴视为通道。无论输入长度如何，池化输出都是固定大小的。

### 第2步：LSTM 分类器

```python
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_classes, bidirectional=True, dropout=0.3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)  # 词嵌入层
        # 双向 LSTM
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=bidirectional)
        factor = 2 if bidirectional else 1  # 双向时隐藏状态翻倍
        self.dropout = nn.Dropout(dropout)  # Dropout 防止过拟合
        self.fc = nn.Linear(hidden_dim * factor, n_classes)  # 分类层

    def forward(self, token_ids):
        x = self.embed(token_ids)  # 词嵌入
        out, _ = self.lstm(x)  # LSTM 编码
        pooled = out.max(dim=1).values  # 在序列维度上最大池化
        return self.fc(self.dropout(pooled))  # Dropout 后分类
```

在序列上做最大池化，而不是取最后一个状态。对于分类，最大池化通常优于取最后一个隐藏状态，因为长序列末尾的信息倾向于主导最后一个状态。

### 第3步：梯度消失演示（直觉）

没有门控的普通 RNN 无法学习长距离依赖。考虑一个玩具任务：预测词元 `A` 是否出现在序列中的任何位置。如果 `A` 在位置 1 而序列有 100 个词元长，从损失传来的梯度必须通过 99 次循环权重的乘法反向传播。如果权重小于 1，梯度消失。如果大于 1，梯度爆炸。

```python
def vanishing_gradient_sim(seq_len, recurrent_weight=0.9):
    import math
    return math.pow(recurrent_weight, seq_len)

# 权重=0.9，100步后：
#   0.9 ^ 100 ≈ 2.7e-5
# 从步骤100到步骤1的梯度实际上为零。
```

LSTM 通过一个**细胞状态**来解决这个问题，该状态仅通过加法交互在网络中运行（遗忘门以乘法方式缩放它，但梯度仍然沿着"高速公路"流动）。GRU 用更少的参数做了类似的事情。两者都能让你在 100+ 步序列上稳定训练。

### 第4步：为什么这仍然不够

即使使用 LSTM，三个问题仍然存在。

1. **序列瓶颈。** 在长度为 1000 的序列上训练 RNN 需要 1000 个串行的前向/反向步骤。无法跨时间并行化。
2. **编码器-解码器设置中的固定大小上下文向量。** 解码器只看到编码器的最终隐藏状态，这压缩了整个输入。长输入丢失细节。课程 09 直接涵盖了这一点。
3. **远距离依赖准确率上限。** LSTM 优于普通 RNN，但仍然难以在 200+ 步中传播特定信息。

注意力解决了所有三个问题。Transformer 完全去除了循环。课程 10 是转折点。

## 使用

PyTorch 的 `nn.LSTM`、`nn.GRU` 和 `nn.Conv1d` 是生产就绪的。训练代码是标准的。

Hugging Face 提供预训练嵌入，可以插入作为输入层：

```python
from transformers import AutoModel  # 导入 AutoModel

encoder = AutoModel.from_pretrained("bert-base-uncased")  # 加载预训练 BERT
for param in encoder.parameters():
    param.requires_grad = False  # 冻结 BERT 参数

class BertCNN(nn.Module):
    def __init__(self, n_classes, filter_widths=(2, 3, 4), n_filters=64):
        super().__init__()
        self.encoder = encoder  # 冻结的 BERT 编码器
        self.convs = nn.ModuleList([nn.Conv1d(768, n_filters, kernel_size=k) for k in filter_widths])  # 多宽度卷积层
        self.fc = nn.Linear(n_filters * len(filter_widths), n_classes)  # 全连接分类层

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():  # 不计算 BERT 的梯度
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        x = out.transpose(1, 2)  # 转置为 Conv1d 格式
        # 多宽度卷积 + 池化
        pooled = [F.max_pool1d(F.relu(conv(x)), kernel_size=conv(x).size(2)).squeeze(2) for conv in self.convs]
        return self.fc(torch.cat(pooled, dim=1))
```

在约束条件匹配时使用的检查清单。

- **边缘/设备端推理。** TextCNN 加 GloVe 嵌入比 Transformer 小 10-100 倍。如果你的部署目标是手机，这就是你的方案。
- **流式/在线分类。** RNN 一次处理一个词元；Transformer 需要完整序列。对于实时输入的文本，LSTM 仍然胜出。
- **用于基线的小模型。** 在新任务上快速迭代。在 CPU 上 5 分钟训练一个 TextCNN。
- **有限数据下的序列标注。** BiLSTM-CRF（课程 06）对于 1k-10k 标注句子仍然是生产级 NER 架构。

其他所有情况都使用 Transformer。

## 交付

保存为 `outputs/prompt-text-encoder-picker.md`：

```markdown
---
name: text-encoder-picker
description: 为给定的约束条件集选择文本编码器架构。
phase: 5
lesson: 08
---

给定约束条件（任务、数据量、延迟预算、部署目标、计算预算），输出：

1. 编码器架构：TextCNN、BiLSTM、BiLSTM-CRF、Transformer 微调、或"使用预训练 Transformer 作为冻结编码器 + 小头部"。
2. 嵌入输入：随机初始化、冻结的 GloVe / FastText、或上下文化的 Transformer 嵌入。
3. 5 行内的训练方案：优化器、学习率、批量大小、轮数、正则化。
4. 一个监控信号。对于 RNN/CNN 模型：缺少注意力机制意味着它们会错过长距离依赖；检查按长度划分的准确率。对于 Transformer：如果学习率过高，微调会崩溃；检查训练损失。

拒绝在数据低于约 500 个标注样本时推荐微调 Transformer，除非已证明 TextCNN / BiLSTM 基线已经停滞。标记边缘部署为需要在其他一切之前考虑架构。
```

## 关键术语

| 术语 | 人们说的意思 | 实际含义 |
|------|-----------------|-----------------------|
| TextCNN | 用于文本的 CNN | 词嵌入上的一维卷积堆栈加全局最大池化。Kim (2014)。 |
| RNN | 循环网络 | 每个时间步更新的隐藏状态：`h_t = f(W x_t + U h_{t-1})`。 |
| LSTM | 门控 RNN | 添加输入/遗忘/输出门 + 细胞状态。在长序列中稳定训练。 |
| GRU | 更简单的 LSTM | 两个门而不是三个。相似准确率，更少参数。 |
| Bidirectional | 双向 | 前向 + 后向 RNN 拼接。每个词元看到两侧上下文。 |
| Vanishing gradient | 训练信号消失 | 普通 RNN 中重复乘以小于 1 的权重使得早期步骤的梯度实际为零。 |

## 延伸阅读

- [Kim, Y. (2014). Convolutional Neural Networks for Sentence Classification](https://arxiv.org/abs/1408.5882) —— TextCNN 论文。八页。可读性强。
- [Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory](https://www.bioinf.jku.at/publications/older/2604.pdf) —— LSTM 论文。出乎意料地清晰。
- [Olah, C. (2015). Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) —— 使 LSTM 对所有人都可理解的图解。



---

# 05-nlp-foundations-to-advanced/09-sequence-to-sequence

# 序列到序列模型（Sequence-to-Sequence Models）

> 两个 RNN 假装成一个翻译器。它们遇到的瓶颈正是注意力存在的原因。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段 5 · 08（用于文本的 CNN + RNN），阶段 3 · 11（PyTorch 入门）
**时间：** 约75分钟

## 问题

分类将一个可变长度序列映射到单个标签。翻译将一个可变长度序列映射到另一个可变长度序列。输入和输出存在于不同的词汇表中，可能还是不同的语言，且没有长度对等的保证。

Seq2Seq 架构（Sutskever, Vinyals, Le, 2014）用一个精心设计的简单方案解决了这个问题。两个 RNN。一个读取源句子并生成一个固定大小的上下文向量。另一个读取该向量并逐个词元生成目标句子。和你为课程 08 编写的代码相同，只是以不同的方式连接。

这值得研究有两个原因。首先，上下文向量瓶颈是 NLP 中最具教学价值的失败。它驱动了注意力和 Transformer 擅长的一切。其次，训练方案（教师强制、计划采样、推理时的束搜索）仍然适用于每个现代生成系统，包括 LLM。

## 概念

![带有上下文向量瓶颈的编码器-解码器](./assets/seq2seq.svg)

**编码器。** 一个读取源句子的 RNN。其最终隐藏状态是**上下文向量** —— 整个输入的固定大小摘要。理论上不丢失任何源信息。

**解码器。** 另一个从上下文向量初始化的 RNN。在每一步，它接收前一个生成的词元作为输入，并产生目标词汇表上的分布。采样或 argmax 选取下一个词元。将其反馈回去。重复直到生成 `<EOS>` 词元或达到最大长度。

**训练：** 每个解码器步的交叉熵损失，在序列上求和。通过两个网络的标准时间反向传播。

**教师强制。** 在训练期间，解码器在步骤 `t` 的输入是位置 `t-1` 的*真实*词元，而不是解码器自己之前的预测。这稳定了训练；没有它，早期的错误会级联，模型永远学不会。在推理时，你必须使用模型自己的预测，因此总存在一个训练/推理的分布差距。这个差距被称为**暴露偏差（exposure bias）**。

**瓶颈。** 编码器对源材料学到的一切都必须被挤压到那个上下文向量中。长句子丢失细节。罕见词变得模糊。重排序（法语 chat noir 与英语 black cat）必须被记忆，而不是计算。

注意力（课程 10）通过让解码器查看*每个*编码器隐藏状态（不仅仅是最后一个）来解决这个问题。这就是全部要点。

## 构建

### 第1步：编码器

```python
import torch  # 导入 PyTorch
import torch.nn as nn  # 导入神经网络模块

class Encoder(nn.Module):
    def __init__(self, src_vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embed = nn.Embedding(src_vocab_size, embed_dim, padding_idx=0)  # 源语言词嵌入
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)  # GRU 编码器

    def forward(self, src):
        e = self.embed(src)  # 词嵌入
        outputs, hidden = self.gru(e)  # GRU 编码
        return outputs, hidden  # 返回所有输出和最终隐藏状态
```

`outputs` 的形状为 `[batch, seq_len, hidden_dim]` —— 每个输入位置一个隐藏状态。`hidden` 的形状为 `[1, batch, hidden_dim]` —— 最后一步。课程 08 说"对输出进行池化用于分类"。在这里，我们保留最后一个隐藏状态作为上下文向量，忽略每步输出。

### 第2步：解码器

```python
class Decoder(nn.Module):
    def __init__(self, tgt_vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embed = nn.Embedding(tgt_vocab_size, embed_dim, padding_idx=0)  # 目标语言词嵌入
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)  # GRU 解码器
        self.fc = nn.Linear(hidden_dim, tgt_vocab_size)  # 输出层，预测目标词汇表上的分布

    def forward(self, token, hidden):
        e = self.embed(token)  # 当前词元嵌入
        out, hidden = self.gru(e, hidden)  # GRU 一步前向
        logits = self.fc(out)  # 预测下一个词元的 logits
        return logits, hidden
```

解码器一次被调用一步。输入：单批词元和当前隐藏状态。输出：下一个词元的词汇表 logits 和更新后的隐藏状态。

### 第3步：带教师强制的训练循环

```python
def train_batch(encoder, decoder, src, tgt, bos_id, optimizer, teacher_forcing_ratio=0.9):
    optimizer.zero_grad()  # 梯度清零
    _, hidden = encoder(src)  # 编码源句子
    batch_size, tgt_len = tgt.shape  # 批次大小和目标长度
    input_token = torch.full((batch_size, 1), bos_id, dtype=torch.long)  # 初始输入为 <BOS>
    loss = 0.0
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)  # 交叉熵损失，忽略填充位置

    for t in range(tgt_len):  # 逐词元解码
        logits, hidden = decoder(input_token, hidden)  # 一步解码
        step_loss = loss_fn(logits.squeeze(1), tgt[:, t])  # 计算当前步损失
        loss += step_loss
        use_teacher = torch.rand(1).item() < teacher_forcing_ratio  # 是否使用教师强制
        if use_teacher:
            input_token = tgt[:, t].unsqueeze(1)  # 使用真实词元
        else:
            input_token = logits.argmax(dim=-1)  # 使用模型预测

    loss.backward()  # 反向传播
    optimizer.step()  # 更新参数
    return loss.item() / tgt_len  # 返回平均损失
```

两个值得命名的参数。`ignore_index=0` 跳过填充词元上的损失。`teacher_forcing_ratio` 是在每一步使用真实词元还是模型预测的概率。从 1.0（完全教师强制）开始，在训练过程中退火到约 0.5，以缩小暴露偏差差距。

### 第4步：推理循环（贪心）

```python
@torch.no_grad()
def greedy_decode(encoder, decoder, src, bos_id, eos_id, max_len=50):
    # 贪心解码：每一步选取概率最高的词元
    _, hidden = encoder(src)  # 编码源句子
    batch_size = src.shape[0]
    input_token = torch.full((batch_size, 1), bos_id, dtype=torch.long)  # 初始输入
    output_ids = []
    for _ in range(max_len):
        logits, hidden = decoder(input_token, hidden)  # 解码一步
        next_token = logits.argmax(dim=-1)  # 选取概率最高的词元
        output_ids.append(next_token)
        input_token = next_token
        if (next_token == eos_id).all():  # 遇到结束符停止
            break
    return torch.cat(output_ids, dim=1)  # 拼接所有输出
```

贪心解码在每一步选取概率最高的词元。它可能会偏离：一旦你选择了一个词元，就无法撤销。**束搜索（Beam search）** 保持 top-`k` 的部分序列存活，并在最后选择得分最高的完整序列。束宽度 3-5 是标准配置。

### 第5步：瓶颈演示

在玩具复制任务上训练模型：源 `[a, b, c, d, e]`，目标 `[a, b, c, d, e]`。增加序列长度。观察准确率。

```
seq_len=5   copy accuracy: 98%
seq_len=10  copy accuracy: 91%
seq_len=20  copy accuracy: 62%
seq_len=40  copy accuracy: 23%
```

单个 GRU 隐藏状态无法无损地记忆 40 个词元的输入。信息在每个编码器步骤中都是可用的，但解码器只看到最后一个状态。注意力直接解决了这个问题。

## 使用

PyTorch 有 `nn.Transformer` 和基于 `nn.LSTM` 的 seq2seq 模板。Hugging Face 的 `transformers` 库提供了完整的编码器-解码器模型（BART、T5、mBART、NLLB），在数十亿词元上训练。

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM  # 导入 Transformer 工具

tok = AutoTokenizer.from_pretrained("facebook/bart-base")  # 加载 tokenizer
model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-base")  # 加载模型

src = tok("Translate this to French: Hello, how are you?", return_tensors="pt")
out = model.generate(**src, max_new_tokens=50, num_beams=4)  # 束搜索生成
print(tok.decode(out[0], skip_special_tokens=True))
```

现代编码器-解码器将 RNN 替换为 Transformer。高层形状（编码器、解码器、逐词元生成）与 2014 年的 seq2seq 论文相同。每个块内部的机制不同。

### 什么时候仍然使用基于 RNN 的 Seq2Seq

几乎从不，对于新项目来说。特定例外：

- 流式翻译，你以有界内存一次消费一个词元。
- 设备端文本生成，Transformer 的内存成本过高。
- 教学。理解编码器-解码器瓶颈是理解为什么 Transformer 胜出的最快路径。

### 暴露偏差及其缓解措施

- **计划采样。** 在训练期间退火教师强制比率，使模型学会从自己的错误中恢复。
- **最小风险训练。** 在句子级 BLEU 分数上训练，而不是词元级交叉熵。更接近你想要的目标。
- **强化学习微调。** 用指标奖励序列生成器。用于现代 LLM 的 RLHF。

所有三种方法仍然适用于基于 Transformer 的生成。

## 交付

保存为 `outputs/prompt-seq2seq-design.md`：

```markdown
---
name: seq2seq-design
description: 为给定任务设计序列到序列流水线。
phase: 5
lesson: 09
---

给定任务（翻译、摘要、释义、问题改写），输出：

1. 架构。预训练 Transformer 编码器-解码器（BART、T5、mBART、NLLB）是默认选择。基于 RNN 的 seq2seq 仅用于特定约束。
2. 起始检查点。命名它（`facebook/bart-base`、`google/flan-t5-base`、`facebook/nllb-200-distilled-600M`）。将检查点与任务和语言覆盖范围匹配。
3. 解码策略。确定性输出用贪心，高质量用束搜索（宽度 4-5），多样性用带温度的采样。一句话说明理由。
4. 发布前要验证的一个失败模式。暴露偏差表现为较长输出上的生成漂移；采样 20 个第 90 百分位长度的输出目视检查。

拒绝在少于一百万个并行样本时推荐从头训练 seq2seq。标记任何对面向用户内容使用贪心解码的流水线为脆弱（贪心会重复和循环）。
```

## 关键术语

| 术语 | 人们说的意思 | 实际含义 |
|------|-----------------|-----------------------|
| Encoder | 输入 RNN | 读取源。产生每步隐藏状态和最终上下文向量。 |
| Decoder | 输出 RNN | 从上下文向量初始化。一次生成一个目标词元。 |
| Context vector | 摘要 | 编码器最终隐藏状态。固定大小。注意力解决的瓶颈。 |
| Teacher forcing | 使用真实词元 | 在训练时馈送真实的先前词元。稳定学习。 |
| Exposure bias | 训练/测试差距 | 模型在真实词元上训练，从未练习从自己的错误中恢复。 |
| Beam search | 更好的解码 | 在每一步保持 top-k 的部分序列存活，而不是贪心地选定一个。 |

## 延伸阅读

- [Sutskever, Vinyals, Le (2014). Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215) —— 原始 seq2seq 论文。四页。
- [Cho et al. (2014). Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation](https://arxiv.org/abs/1406.1078) —— 介绍了 GRU 和编码器-解码器框架。
- [Bahdanau, Cho, Bengio (2014). Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) —— 注意力论文。在本课之后立即阅读。
- [PyTorch NLP from Scratch tutorial](https://pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html) —— 可构建的 seq2seq + 注意力代码。



---

# 05-nlp-foundations-to-advanced/10-attention-mechanism

# 注意力机制（Attention Mechanism）—— 突破性进展

> 解码器不再眯着眼看压缩摘要，而是开始查看整个源。这之后的一切都是注意力加工程。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段 5 · 09（序列到序列模型）
**时间：** 约45分钟

## 问题

课程 09 以一个经过验证的失败结束。一个 GRU 编码器-解码器在玩具复制任务上从长度 5 时的 89% 准确率下降到长度 80 时的接近随机水平。原因是结构性的，不是训练错误：编码器获取的每一条信息都必须适合一个固定大小的隐藏状态，而解码器从未看到其他任何东西。

Bahdanau、Cho 和 Bengio 在 2014 年发表了一个三行修复。不是只给解码器最终的编码器状态，而是保留每个编码器状态。在每个解码器步骤，计算编码器状态的加权平均值，其中权重表示"解码器现在需要看编码器位置 `i` 多少？" 这个加权平均值就是上下文，并且它每个解码器步骤都在变化。

这就是全部想法了。Transformer 扩展了它。自注意力将其应用于单个序列。多头注意力并行运行它。但 2014 年的版本已经打破了瓶颈，一旦你掌握了它，转向 Transformer 就是工程问题而不是概念问题。

## 概念

![Bahdanau 注意力：解码器查询所有编码器状态](../assets/attention.svg)

在每个解码器步骤 `t`：

1. 使用之前的解码器隐藏状态 `s_{t-1}` 作为**查询**。
2. 对每个编码器隐藏状态 `h_1, ..., h_T` 打分。每个编码器位置一个标量。
3. 对分数做 Softmax 得到注意力权重 `α_{t,1}, ..., α_{t,T}`，总和为 1。
4. 上下文向量 `c_t = Σ α_{t,i} * h_i`。编码器状态的加权平均值。
5. 解码器接收 `c_t` 加上之前的输出词元，产生下一个词元。

加权平均是关键。当解码器需要将 "Je" 翻译为 "I" 时，它给予 "Je" 上的编码器状态高权重，其他状态低权重。当需要 "not" 时，它给予 "pas" 高权重。上下文向量每一步都在重塑。

## 形状（每个人都会在这里犯错）

这是每个注意力实现在第一次时出错的地方。慢慢读。

| 东西 | 形状 | 注意 |
|-------|-------|-------|
| 编码器隐藏状态 `H` | `(T_enc, d_h)` | 如果是 BiLSTM，`d_h = 2 * d_hidden` |
| 解码器隐藏状态 `s_{t-1}` | `(d_s,)` | 一个向量 |
| 注意力分数 `e_{t,i}` | 标量 | 每个编码器位置一个 |
| 注意力权重 `α_{t,i}` | 标量 | 对所有 `i` 做 softmax 后 |
| 上下文向量 `c_t` | `(d_h,)` | 与编码器状态形状相同 |

**Bahdanau（加法）分数。** `e_{t,i} = v_α^T * tanh(W_a * s_{t-1} + U_a * h_i)`。

- `s_{t-1}` 形状为 `(d_s,)`，`h_i` 形状为 `(d_h,)`。
- `W_a` 形状为 `(d_attn, d_s)`。`U_a` 形状为 `(d_attn, d_h)`。
- 它们在 tanh 内部的和形状为 `(d_attn,)`。
- `v_α` 形状为 `(d_attn,)`。与 `v_α` 的内积坍缩为标量。**这就是 `v_α` 的作用。** 不是魔法。它是将注意力维向量转换为标量分数的投影。

**Luong（乘法）分数。** 三种变体：

- `dot`：`e_{t,i} = s_t^T * h_i`。需要 `d_s == d_h`。硬约束。如果你的编码器是双向的，跳过这个。
- `general`：`e_{t,i} = s_t^T * W * h_i`，`W` 形状为 `(d_s, d_h)`。移除等维约束。
- `concat`：本质上就是 Bahdanau 形式。由于前两种更便宜，很少使用。

**一个值得注意的 Bahdanau / Luong 陷阱。** Bahdanau 使用 `s_{t-1}`（生成当前词*之前*的解码器状态）。Luong 使用 `s_t`（生成*之后*的状态）。混淆它们会产生微妙错误的梯度，极难调试。选择一篇论文，坚持其惯例。

## 构建

### 第1步：加法（Bahdanau）注意力

```python
import numpy as np  # 导入 NumPy

def additive_attention(decoder_state, encoder_states, W_a, U_a, v_a):
    # Bahdanau 加法注意力
    projected_dec = W_a @ decoder_state  # 投影解码器状态
    projected_enc = encoder_states @ U_a.T  # 投影编码器状态
    combined = np.tanh(projected_enc + projected_dec)  # 组合并 tanh
    scores = combined @ v_a  # 计算分数（投影到标量）
    weights = softmax(scores)  # softmax 归一化
    context = weights @ encoder_states  # 加权求和得到上下文向量
    return context, weights

def softmax(x):
    # 稳定的 softmax 实现
    x = x - np.max(x)  # 数值稳定性
    e = np.exp(x)
    return e / e.sum()
```

对照上表检查你的形状。`encoder_states` 形状为 `(T_enc, d_h)`。`projected_enc` 形状为 `(T_enc, d_attn)`。`projected_dec` 形状为 `(d_attn,)` 并广播。`combined` 形状为 `(T_enc, d_attn)`。`scores` 形状为 `(T_enc,)`。`weights` 形状为 `(T_enc,)`。`context` 形状为 `(d_h,)`。完成。

### 第2步：Luong dot 和 general

```python
def dot_attention(decoder_state, encoder_states):
    # Luong 点积注意力
    scores = encoder_states @ decoder_state  # 点积分数
    weights = softmax(scores)  # softmax 归一化
    return weights @ encoder_states, weights  # 加权求和

def general_attention(decoder_state, encoder_states, W):
    # Luong general 注意力
    projected = W.T @ decoder_state  # 投影解码器状态
    scores = encoder_states @ projected  # 分数
    weights = softmax(scores)  # softmax 归一化
    return weights @ encoder_states, weights  # 加权求和
```

每行三行代码。这就是 Luong 的论文立得住的原因。在大多数任务上准确率相同，代码少得多。

### 第3步：一个具体数字示例

给定三个编码器状态（大致对应 "cat"、"sat"、"mat"）和一个与第一个最对齐的解码器状态，注意力分布集中在位置 0 上。如果解码器状态移动到与最后一个对齐，注意力移到位置 2。上下文向量随之移动。

```python
# 三个编码器状态
H = np.array([
    [1.0, 0.0, 0.2],  # 第一个状态（接近 "cat"）
    [0.5, 0.5, 0.1],  # 第二个状态
    [0.1, 0.9, 0.3],  # 第三个状态
])

s_close_to_cat = np.array([0.9, 0.1, 0.2])  # 靠近第一个状态
ctx, w = dot_attention(s_close_to_cat, H)
print("weights:", w.round(3))  # 打印注意力权重
```

```
weights: [0.464 0.305 0.231]
```

第一行胜出。然后将解码器状态移近第三个编码器状态，观察权重变化。就是这样。注意力就是显式的对齐。

### 第4步：为什么这是通往 Transformer 的桥梁

将上面的语言翻译成 Q/K/V：

- **Query（查询）** = 解码器状态 `s_{t-1}`
- **Key（键）** = 编码器状态（我们打分的目标）
- **Value（值）** = 编码器状态（我们加权求和的内容）

在经典注意力中，键和值是同一回事。自注意力将它们分开：你可以用不同的学习投影对序列自身进行查询。多头注意力用不同的学习投影并行运行它。Transformer 多次堆叠整个阶段并移除 RNN。

数学是一样的。形状是一样的。从 Bahdanau 注意力到缩放点积注意力的教学跳跃主要是符号层面的。

## 使用

PyTorch 和 TensorFlow 直接提供注意力。

```python
import torch  # 导入 PyTorch
import torch.nn as nn  # 导入神经网络模块

# 创建多头注意力层
mha = nn.MultiheadAttention(embed_dim=128, num_heads=8, batch_first=True)
query = torch.randn(2, 5, 128)  # 查询：批次2，5个位置，128维
key = torch.randn(2, 10, 128)   # 键：批次2，10个位置，128维
value = torch.randn(2, 10, 128) # 值：批次2，10个位置，128维

output, weights = mha(query, key, value)  # 前向传播
print(output.shape, weights.shape)  # 打印输出和权重形状
```

```
torch.Size([2, 5, 128]) torch.Size([2, 5, 10])
```

这就是一个 Transformer 注意力层。查询批次 5 个位置，键/值批次 10 个位置，128 维，8 个头。`output` 是新的上下文增强查询。`weights` 是你可可视化的 5x10 对齐矩阵。

### 经典注意力仍然重要的场景

- 教学。单头、单层、基于 RNN 的版本让每个概念都可见。
- Transformer 放不下的设备端序列任务。
- 任何 2014-2017 年的论文。不了解 Bahdanau 的惯例你会误读它们。
- 机器翻译中的细粒度对齐分析。原始注意力权重即使在 Transformer 模型上也是一种可解释性工具，阅读它们需要知道它们是什么。

### 注意力权重作为解释的陷阱

注意力权重看起来是可解释的。它们是在各个位置上总和为 1 的权重；你可以绘制它们；高意味着"看了这里"。评审人喜欢它们。

它们并不像看起来那样可解释。Jain 和 Wallace（2019）表明，在某些任务上，注意力分布可以被置换并被任意替代方案替换而不改变模型预测。永远不要在没有消融或反事实检查的情况下将注意力权重报告为推理的证据。

## 交付

保存为 `outputs/prompt-attention-shapes.md`：

```markdown
---
name: attention-shapes
description: 调试注意力实现中的形状错误。
phase: 5
lesson: 10
---

给定一个损坏的注意力实现，你识别出形状不匹配。输出：

1. 哪个矩阵形状错误。命名张量。
2. 它的形状应该是什么，从 (d_s, d_h, d_attn, T_enc, T_dec, batch_size) 推导。
3. 一行修复。转置、重塑或投影。
4. 一个捕捉回归的测试。通常：断言 `output.shape == (batch, T_dec, d_h)` 和 `weights.shape == (batch, T_dec, T_enc)` 且 `weights.sum(dim=-1) 接近 1`。

拒绝推荐静默广播的修复。隐藏广播的错误后来表现为静默的准确率下降，这是最糟糕的注意力错误。

对于 Bahdanau 混淆，坚持解码器输入是 `s_{t-1}`（步前状态）。对于 Luong，是 `s_t`（步后状态）。对于点积，标记查询和键之间的维度不匹配为最常见的首次错误。
```

## 关键术语

| 术语 | 人们说的意思 | 实际含义 |
|------|-----------------|-----------------------|
| Attention | 看东西 | 值序列的加权平均，权重从查询-键相似度计算。 |
| Query, Key, Value | QKV | 三个投影：Q 提问，K 是要匹配的内容，V 是要返回的内容。 |
| Additive attention | Bahdanau | 前馈分数：`v^T tanh(W q + U k)`。 |
| Multiplicative attention | Luong dot / general | 分数是 `q^T k` 或 `q^T W k`。更便宜，大多数任务上准确率相同。 |
| Alignment matrix | 漂亮的图 | 注意力权重作为 `(T_dec, T_enc)` 网格。读它来查看模型关注了什么。 |

## 延伸阅读

- [Bahdanau, Cho, Bengio (2014). Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) —— 论文。
- [Luong, Pham, Manning (2015). Effective Approaches to Attention-based Neural Machine Translation](https://arxiv.org/abs/1508.04025) —— 三种分数变体及其比较。
- [Jain and Wallace (2019). Attention is not Explanation](https://arxiv.org/abs/1902.10186) —— 可解释性注意事项。
- [Dive into Deep Learning —— Bahdanau Attention](https://d2l.ai/chapter_attention-mechanisms-and-transformers/bahdanau-attention.html) —— 带 PyTorch 的可运行演练。



---

# 05-nlp-foundations-to-advanced/11-machine-translation

# 机器翻译（Machine Translation）

> 翻译是为 NLP 研究贡献了三十年并且仍在持续贡献的任务。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段 5 · 10（注意力机制），阶段 5 · 04（GloVe、FastText、子词）
**时间：** 约75分钟

## 问题

一个模型读取一种语言的句子，产生另一种语言的句子。长度会变。词序会变。有些源词映射到多个目标词，反之亦然。习语拒绝一对一的映射。"I miss you" 在法语中是 "tu me manques" —— 字面意思是 "you are lacking to me"。没有词级对齐能处理这种情况。

机器翻译是迫使 NLP 发明编码器-解码器、注意力、Transformer 以及最终整个 LLM 范式的任务。每一步前进都是因为翻译质量是可衡量的，而人类和机器之间的差距是顽固的。

本课程跳过历史课程，讲授 2026 年的工作流水线：预训练多语言编码器-解码器（NLLB-200 或 mBART）、子词分词、束搜索、BLEU 和 chrF 评估，以及仍然会未被发现地进入生产环境的少数失败模式。

## 概念

![MT 流水线：分词 → 编码 → 带注意力的解码 → 反分词](../assets/mt-pipeline.svg)

现代 MT 是一个在平行文本上训练的 Transformer 编码器-解码器。编码器以其语言的分词方式读取源。解码器通过交叉注意力（课程 10）使用编码器的输出，一次生成一个子词。解码使用束搜索以避免贪心解码陷阱。输出被反分词、恢复大小写，并与参考文本评分。

三个操作选择驱动着现实世界 MT 的质量。

- **分词器。** 在混合语言语料库上训练的 SentencePiece BPE。跨语言的共享词汇表是 NLLB 中零样本对的实现基础。
- **模型大小。** NLLB-200 蒸馏 600M 适合笔记本电脑。NLLB-200 3.3B 是已发布的生产默认选择。54.5B 是研究天花板。
- **解码。** 通用内容使用束宽度 4-5。长度惩罚以避免输出过短。需要术语一致性时使用约束解码。

## 构建

### 第1步：调用预训练 MT 模型

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM  # 导入 Transformer 工具

model_id = "facebook/nllb-200-distilled-600M"  # NLLB 小型模型
tok = AutoTokenizer.from_pretrained(model_id, src_lang="eng_Latn")  # 加载 tokenizer，指定源语言
model = AutoModelForSeq2SeqLM.from_pretrained(model_id)  # 加载模型

src = "The cats are running."
inputs = tok(src, return_tensors="pt")  # 分词

out = model.generate(
    **inputs,
    forced_bos_token_id=tok.convert_tokens_to_ids("fra_Latn"),  # 强制目标语言为法语
    num_beams=5,  # 束搜索宽度
    length_penalty=1.0,  # 长度惩罚
    max_new_tokens=64,  # 最大生成长度
)
print(tok.batch_decode(out, skip_special_tokens=True)[0])  # 解码输出
```

```text
Les chats courent.
```

这里有三件事很重要。`src_lang` 告诉 tokenizer 应用哪个脚本和分割方式。`forced_bos_token_id` 告诉解码器生成哪种语言。两者都是 NLLB 特定的技巧；mBART 和 M2M-100 使用自己的约定，它们不可互换。

### 第2步：BLEU 和 chrF

BLEU 衡量输出和参考之间的 n-gram 重叠。四种参考 n-gram 大小（1-4），精度的几何平均值，对过短输出的简短惩罚。分数在 [0, 100] 之间。常用。解释起来令人沮丧：30 BLEU 是"可用"；40 是"好"；50 是"优秀"；低于 1 BLEU 的差异是噪声。

chrF 衡量字符级 F 分数。对形态丰富的语言更敏感，因为 BLEU 在那里会低估匹配。通常与 BLEU 一起报告。

```python
import sacrebleu  # 导入标准 BLEU 库

hypotheses = ["Les chats courent."]
references = [["Les chats courent."]]

bleu = sacrebleu.corpus_bleu(hypotheses, references)  # 计算 BLEU
chrf = sacrebleu.corpus_chrf(hypotheses, references)  # 计算 chrF
print(f"BLEU: {bleu.score:.1f}  chrF: {chrf.score:.1f}")
```

始终使用 `sacrebleu`。它标准化了分词，因此分数可以在论文之间进行比较。自己编写 BLEU 计算是误导性基准测试的来源。

### 三层评估体系（2026年）

现代 MT 评估使用三个互补的指标家族。至少配套使用两个。

- **启发式**（BLEU、chrF）。快速、基于参考、可解释、对改写不敏感。用于遗留比较和回归检测。
- **学习式**（COMET、BLEURT、BERTScore）。在人类判断上训练的神经网络模型；比较翻译与源和参考的语义相似性。自 2023 年以来，COMET 与 MT 研究的关联度最高，是质量重要时的 2026 年生产默认选择。
- **LLM 作为裁判**（无参考）。提示一个大模型在流畅性、充分性、语气、文化适切性上对翻译打分。当评分标准设计良好时，GPT-4 作为裁判与人类一致性达到约 80%。用于没有参考存在的开放内容。

2026 年的实用方案：`sacrebleu` 用于 BLEU 和 chrF，`unbabel-comet` 用于 COMET，以及一个被提示的 LLM 用于最终面向人类的信号。在信任生产数据上的任何指标之前，先用 50-100 个人工标注样本进行校准。

无参考指标（COMET-QE、BLEURT-QE、LLM-as-judge）让你可以在没有参考的情况下评估翻译，这对参考翻译不存在的长尾语言对很重要。

### 第3步：生产环境中会出现什么问题

上述工作流水线在 80% 的情况下能流畅翻译，并在剩余的 20% 中默默失败。已命名的失败模式：

- **幻觉。** 模型发明了源文本中没有的内容。在不熟悉的领域词汇中常见。症状：输出流畅但声称了源文本未陈述的事实。缓解措施：领域术语上的约束解码、受监管内容的人工审查、监控输出是否比输入长得多。
- **脱靶生成。** 模型翻译成了错误语言。NLLB 在罕见语言对上出奇地容易发生这种情况。缓解措施：验证 `forced_bos_token_id`，并始终用语言 ID 模型检查解码输出。
- **术语漂移。** "Sign up" 在文档 1 中变为 "s'inscrire"，在文档 2 中变为 "créer un compte"。对于 UI 文本和面向用户的字符串，一致性比原始质量更重要。缓解措施：词汇表约束解码或后编辑字典。
- **语域不匹配。** 法语的 "tu" vs "vous"，日语的礼貌级别。模型选择训练中更常见的形式。对于面向客户的内容，这通常是错误的。缓解措施：如果模型支持，用礼貌标记的提示前缀，或在正式语料库上微调小模型。
- **短输入长度爆炸。** 非常短的输入句子通常会产生过长的翻译，因为长度惩罚在大约 5 个源词元以下会急剧下降。缓解措施：与源长度成比例的硬最大长度上限。

### 第4步：为领域进行微调

预训练模型是通才。法律、医学或游戏对话翻译通过领域平行数据上的微调能带来可衡量的提升。方案并不奇特：

```python
from transformers import Trainer, TrainingArguments  # 导入训练工具
from datasets import Dataset  # 导入数据集

pairs = [
    {"src": "The defendant pleaded guilty.", "tgt": "L'accusé a plaidé coupable."},
]

ds = Dataset.from_list(pairs)  # 创建数据集

def preprocess(ex):
    # 预处理函数：分词源和目标
    return tok(
        ex["src"],
        text_target=ex["tgt"],
        truncation=True,
        max_length=128,
        padding="max_length",
    )

ds = ds.map(preprocess, remove_columns=["src", "tgt"])  # 应用预处理

args = TrainingArguments(output_dir="out", per_device_train_batch_size=4, num_train_epochs=3, learning_rate=3e-5)
Trainer(model=model, args=args, train_dataset=ds).train()
```

几千个高质量平行样本胜过几十万个嘈杂的网页抓取样本。训练数据的质量是最大的生产杠杆。

## 使用

2026 年 MT 的生产方案：

| 用例 | 推荐起点 |
|---------|---------------------------|
| 任意到任意，200 种语言 | `facebook/nllb-200-distilled-600M`（笔记本电脑）或 `nllb-200-3.3B`（生产） |
| 以英语为中心，高质量，50 种语言 | `facebook/mbart-large-50-many-to-many-mmt` |
| 短运行、廉价推理、英法/德/西 | Helsinki-NLP / Marian 模型 |
| 延迟关键的浏览器端 | ONNX 量化 Marian（约 50 MB） |
| 最高质量，愿意付费 | GPT-4 / Claude / Gemini 加翻译提示 |

截至 2026 年，LLM 在几个语言对上现在优于专门的 MT 模型，特别是在习语内容和长上下文中。权衡是每词元成本和延迟。当上下文长度、风格一致性或通过提示进行领域适应比吞吐量更重要时，选择 LLM。

## 交付

保存为 `outputs/skill-mt-evaluator.md`：

```markdown
---
name: mt-evaluator
description: 评估机器翻译输出是否可以发布。
version: 1.0.0
phase: 5
lesson: 11
tags: [nlp, translation, evaluation]
---

给定源文本和候选翻译，输出：

1. 自动分数估计。你期望的 BLEU 和 chrF 范围。说明参考是否可用。
2. 五点人工可验证检查清单：(a) 内容保留（无幻觉），(b) 正确语言，(c) 语域/礼貌匹配，(d) 如果提供了词汇表则术语一致性，(e) 无截断或长度爆炸。
3. 一个需要探测的领域特定问题。例如，法律：命名实体和法规引用。医学：药物名称和剂量。UI：占位符变量 `{name}`。
4. 置信度标志。"可发布" / "需评审后发布" / "不可发布"。与步骤 2 中发现的问题严重程度挂钩。

拒绝未对输出进行语言 ID 检查就发布翻译。拒绝在没有参考的情况下进行评估，除非用户明确选择无参考评分（COMET-QE、BLEURT-QE）。标记任何超过 1000 词元的内容可能需要分块翻译。
```

## 关键术语

| 术语 | 人们说的意思 | 实际含义 |
|------|-----------------|-----------------------|
| BLEU | 翻译分数 | 带简短惩罚的 n-gram 精度。[0, 100]。 |
| chrF | 字符 F 分数 | 字符级 F 分数。对形态丰富语言更敏感。 |
| NMT | 神经 MT | 在平行文本上训练的 Transformer 编码器-解码器。2017+ 的默认选择。 |
| NLLB | No Language Left Behind | Meta 的 200 语言 MT 模型家族。 |
| Constrained decoding | 受控输出 | 强制特定词元或 n-gram 出现在/不出现在输出中。 |
| Hallucination | 发明内容 | 模型输出不受源文本支持的内容。 |

## 延伸阅读

- [Costa-jussa et al. (2022). No Language Left Behind: Scaling Human-Centered Machine Translation](https://arxiv.org/abs/2207.04672) —— NLLB 论文。
- [Post (2018). A Call for Clarity in Reporting BLEU Scores](https://aclanthology.org/W18-6319/) —— 为什么 `sacrebleu` 是报告 BLEU 的唯一正确方式。
- [Popovic (2015). chrF: character n-gram F-score for automatic MT evaluation](https://aclanthology.org/W15-3049/) —— chrF 论文。
- [Hugging Face MT guide](https://huggingface.co/docs/transformers/tasks/translation) —— 实用的微调演练。



---

# 05-nlp-foundations-to-advanced/12-text-summarization

# 文本摘要（Text Summarization）

> 抽取式系统告诉你文档说了什么。生成式系统告诉你作者想要表达什么。不同的任务，不同的陷阱。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段 5 · 02（BoW + TF-IDF），阶段 5 · 11（机器翻译）
**时间：** 约75分钟

## 问题

一篇 2000 词的新文章出现在你的信息流中。你需要 120 个词来概括它。你可以从文章中挑选三个最重要的句子（抽取式）或者用自己的话重新表述内容（生成式）。两者都叫摘要。它们是完全不同的问题。

抽取式摘要是一个排序问题。对每个句子打分，返回 top-`k`。输出总是语法正确的，因为它是逐字摘取的。风险是遗漏分布在文章中的内容。

生成式摘要是一个生成问题。Transformer 根据输入产生新文本。输出流畅且紧凑，但可能幻觉出源文本中没有的事实。风险是自信的捏造。

本课程构建两者，并指出各自独有的失败模式。

## 概念

![抽取式 TextRank vs 生成式 Transformer](../assets/summarization.svg)

**抽取式。** 将文章视为一个图，其中节点是句子，边是相似度。在图之上运行 PageRank（或类似算法），根据句子与其他所有句子的连接程度对句子打分。得分最高的句子就是摘要。经典实现是 **TextRank**（Mihalcea and Tarau, 2004）。

**生成式。** 在文档-摘要对上微调 Transformer 编码器-解码器（BART、T5、Pegasus）。在推理时，模型读取文档并通过交叉注意力逐词元生成摘要。Pegasus 特别使用一种间隙句子预训练目标，使其在不需要大量微调的情况下在摘要任务上表现出色。

使用 **ROUGE**（面向摘要评估的召回率导向的替身）进行评估。ROUGE-1 和 ROUGE-2 对 unigram 和 bigram 重叠打分。ROUGE-L 对最长公共子序列打分。越高越好，但 40 ROUGE-L 是"好"，50 是"优秀"。每篇论文都报告全部三个。使用 `rouge-score` 包。

## 构建

### 第1步：TextRank（抽取式）

```python
import math  # 导入数学模块
import re  # 导入正则表达式
from collections import Counter  # 导入计数器

def sentence_split(text):
    # 将文本按句子分割
    return re.split(r"(?<=[.!?])\s+", text.strip())

def similarity(s1, s2):
    # 计算两个句子的相似度（日志归一化的词重叠）
    w1 = Counter(s1.lower().split())
    w2 = Counter(s2.lower().split())
    intersection = sum((w1 & w2).values())  # 交集大小
    denom = math.log(len(w1) + 1) + math.log(len(w2) + 1)  # 归一化因子
    if denom == 0:
        return 0.0
    return intersection / denom

def textrank(text, top_k=3, damping=0.85, iterations=50, epsilon=1e-4):
    # TextRank 算法：基于 PageRank 的抽取式摘要
    sentences = sentence_split(text)
    n = len(sentences)
    if n <= top_k:
        return sentences

    # 计算句子相似度矩阵
    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                sim[i][j] = similarity(sentences[i], sentences[j])

    # PageRank 迭代
    scores = [1.0] * n
    for _ in range(iterations):
        new_scores = [1 - damping] * n
        for i in range(n):
            total_out = sum(sim[i]) or 1e-9
            for j in range(n):
                if sim[i][j] > 0:
                    new_scores[j] += damping * sim[i][j] / total_out * scores[i]
        if max(abs(s - ns) for s, ns in zip(scores, new_scores)) < epsilon:
            scores = new_scores
            break
        scores = new_scores

    # 选取得分最高的 top_k 个句子
    ranked = sorted(range(n), key=lambda k: scores[k], reverse=True)[:top_k]
    ranked.sort()
    return [sentences[i] for i in ranked]
```

两个值得注意的点。相似度函数使用对数归一化的词重叠，这是原始的 TextRank 变体。TF-IDF 向量的余弦也有效。阻尼因子 0.85 和迭代次数是 PageRank 默认值。

### 第2步：使用 BART 进行生成式摘要

```python
from transformers import pipeline  # 导入流水线

# 使用 BART-large-CNN 进行摘要
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

article = """(长新闻文章)"""

summary = summarizer(article, max_length=120, min_length=60, do_sample=False)  # 生成摘要
print(summary[0]["summary_text"])
```

BART-large-CNN 在 CNN/DailyMail 语料库上进行了微调。它开箱即用地产生新闻风格的摘要。对于其他领域（科学论文、对话、法律），使用相应的 Pegasus 检查点或在你的目标数据上微调。

### 第3步：ROUGE 评估

```python
from rouge_score import rouge_scorer  # 导入 ROUGE 评分器

# 创建评分器，启用词干提取
scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
scores = scorer.score(reference_summary, generated_summary)  # 评分
print({k: round(v.fmeasure, 3) for k, v in scores.items()})  # 打印 F1 分数
```

始终使用词干提取。没有它，"running" 和 "run" 被视为不同的词，ROUGE 会低估。

### 超越 ROUGE（2026 年摘要评估）

ROUGE 二十年来一直是主要的摘要指标，但在 2026 年它本身是不足够的。对 NLG 论文的大规模元分析显示：

- **BERTScore**（上下文嵌入相似度）在 2023 年获得关注，现已在大多数摘要论文中与 ROUGE 一起报告。
- **BARTScore** 将评估视为生成：通过预训练 BART 在给定源的情况下分配给摘要的概率来评分摘要。
- **MoverScore**（上下文嵌入上的推土机距离）在 2025 年摘要基准测试中达到最高位置，因为它比 ROUGE 更好地捕捉语义重叠。
- **FactCC** 和 **基于 QA 的忠实度** 在 2021-2023 年很常见，现在常被 **G-Eval**（一个 GPT-4 提示链，通过思维链推理对连贯性、一致性、流畅性、相关性打分）取代。
- **G-Eval** 和类似的 LLM 裁判方法在评分标准设计良好时与人类判断的一致性约为 80%。

生产建议：报告 ROUGE-L 用于遗留比较，BERTScore 用于语义重叠，G-Eval 用于连贯性和事实性。用 50-100 个人工标注摘要校准。

### 第4步：事实性问题

生成式摘要容易产生幻觉。抽取式摘要的幻觉风险低得多，因为输出是从源文本逐字摘取的，但如果源句子被去语境化、过时或引用顺序不当，它们仍然可能误导。这是生产系统在合规相关内容上仍然偏爱抽取式方法的唯一最大原因。

值得命名的幻觉类型：

- **实体交换。** 源说"John Smith。" 摘要说"John Brown。"
- **数字漂移。** 源说"25,000。" 摘要说"25 million。"
- **极性翻转。** 源说"rejected the offer。" 摘要说"accepted the offer。"
- **事实发明。** 源没有提到 CEO。摘要说 CEO 批准了。

有效的评估方法：

- **FactCC。** 一个在源句子和摘要句子之间蕴涵关系上训练的二分类器。预测事实/非事实。
- **基于 QA 的事实性。** 向 QA 模型提问，答案在源文本中。如果摘要支持不同的答案，标记。
- **实体级 F1。** 比较源和摘要中的命名实体。仅出现在摘要中的实体值得怀疑。

对于任何面向用户的事实性重要的内容（新闻、医疗、法律、金融），抽取式是更安全的默认选择。生成式需要在循环中加入事实性检查。

## 使用

2026 年的方案：

| 用例 | 推荐 |
|---------|-------------|
| 新闻，3-5 句摘要，英语 | `facebook/bart-large-cnn` |
| 科学论文 | `google/pegasus-pubmed` 或微调的 T5 |
| 多文档、长文本 | 任何有 32k+ 上下文的 LLM，通过提示 |
| 对话摘要 | `philschmid/bart-large-cnn-samsum` |
| 抽取式、低幻觉风险 | TextRank 或 `sumy` 的 LSA / LexRank |

在计算不是约束时，具有长上下文的 LLM 在 2026 年通常胜过专门模型。权衡是成本和可复现性；专门模型产生更一致的输出。

## 交付

保存为 `outputs/skill-summary-picker.md`：

```markdown
---
name: summary-picker
description: 选择抽取式或生成式、命名库、事实性检查。
version: 1.0.0
phase: 5
lesson: 12
tags: [nlp, summarization]
---

给定任务（文档类型、合规要求、长度、计算预算），输出：

1. 方法。抽取式或生成式。一句话解释原因。
2. 起始模型/库。命名它。`sumy.TextRankSummarizer`、`facebook/bart-large-cnn`、`google/pegasus-pubmed` 或 LLM 提示。
3. 评估计划。ROUGE-1、ROUGE-2、ROUGE-L（使用带词干提取的 rouge-score）。如果是生成式，加上事实性检查。
4. 需要探测的一个失败模式。实体交换是生成式新闻摘要中最常见的；标记源实体未出现在摘要中的样本。

拒绝在医疗、法律、金融或受监管内容上使用生成式摘要而不通过事实性门控。标记超过模型上下文窗口的输入需要分块 map-reduce 摘要（不仅仅是截断）。
```

## 关键术语

| 术语 | 人们说的意思 | 实际含义 |
|------|-----------------|-----------------------|
| Extractive | 挑选句子 | 从源文本逐字返回句子。从不产生幻觉。 |
| Abstractive | 改写 | 根据源文本生成新文本。可能产生幻觉。 |
| ROUGE | 摘要指标 | 系统输出和参考之间的 n-gram / LCS 重叠。 |
| TextRank | 基于图的抽取式 | 句子相似度图上的 PageRank。 |
| Factuality | 是否正确 | 摘要中的声明是否受源文本支持。 |
| Hallucination | 捏造内容 | 源文本不支持的摘要中的内容。 |

## 延伸阅读

- [Mihalcea and Tarau (2004). TextRank: Bringing Order into Texts](https://aclanthology.org/W04-3252/) —— 抽取式经典论文。
- [Lewis et al. (2019). BART: Denoising Sequence-to-Sequence Pre-training](https://arxiv.org/abs/1910.13461) —— BART 论文。
- [Zhang et al. (2019). PEGASUS: Pre-training with Extracted Gap-sentences](https://arxiv.org/abs/1912.08777) —— Pegasus 和间隙句子目标。
- [Lin (2004). ROUGE: A Package for Automatic Evaluation of Summaries](https://aclanthology.org/W04-1013/) —— ROUGE 论文。
- [Maynez et al. (2020). On Faithfulness and Factuality in Abstractive Summarization](https://arxiv.org/abs/2005.00661) —— 事实性全景论文。



---

# 05-nlp-foundations-to-advanced/13-question-answering

# 问答系统（Question Answering Systems）

> 三个系统塑造了现代 QA。抽取式找出了答案范围。检索增强将其锚定在文档中。生成式产生了答案。每个现代 AI 助手都是这三者的混合。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段 5 · 11（机器翻译），阶段 5 · 10（注意力机制）
**时间：** 约75分钟

## 问题

用户输入 "When did the first iPhone launch?" 并期望得到 "June 29, 2007。" 而不是 "Apple's history is long and varied。" 也不是孤立的 "2007" 没有句子上下文。一个直接、有依据、正确的答案。

在过去十年中，三种架构主导了 QA。

- **抽取式 QA。** 给定一个问题和已知包含答案的段落，找到答案跨度在段落中的开始和结束索引。SQuAD 是经典基准。
- **开放域 QA。** 段落没有给出。先检索相关段落，然后提取或生成答案。这是今天每个 RAG 流水线的基础。
- **生成式 / 闭书 QA。** 大型语言模型从其参数化记忆中回答。没有检索步骤。推理最快，事实最不可靠。

2026 年的趋势是混合型：检索最好的几个段落，然后提示生成模型基于这些段落给出答案。这就是 RAG，课程 14 深入介绍了检索部分。本课程构建 QA 部分。

## 概念

![QA 架构：抽取式、检索增强、生成式](../assets/qa.svg)

**抽取式。** 用 Transformer（BERT 家族）一起编码问题和段落。训练两个头来预测答案的开始和结束词元索引。损失是有效位置上的交叉熵。输出是来自段落的一个跨度。从不产生幻觉（通过构造），从不处理段落无法回答的问题（通过构造）。

**检索增强（RAG）。** 两个阶段。首先，检索器从语料库中找到 top-`k` 段落。其次，阅读器（抽取式或生成式）使用这些段落产生答案。检索器-阅读器的分离使得每个部分可以独立训练和评估。现代 RAG 通常在它们之间添加一个重排序器。

**生成式。** 一个仅解码器的 LLM（GPT、Claude、Llama）从学习到的权重中回答。没有检索步骤。在常识知识上表现出色，在罕见或近期事实上灾难性失败。幻觉率与预训练数据中的事实频率成反比。

## 构建

### 第1步：使用预训练模型进行抽取式 QA

```python
from transformers import pipeline  # 导入流水线

# 加载 SQuAD 2.0 上微调的 QA 模型
qa = pipeline("question-answering", model="deepset/roberta-base-squad2")

passage = (
    "Apple Inc. released the first iPhone on June 29, 2007. "
    "The device was announced by Steve Jobs at Macworld in January 2007."
)
question = "When was the first iPhone released?"

answer = qa(question=question, context=passage)  # 回答问题
print(answer)
```

```python
{'score': 0.98, 'start': 57, 'end': 70, 'answer': 'June 29, 2007'}
```

`deepset/roberta-base-squad2` 在 SQuAD 2.0 上训练，其中包括不可回答的问题。默认情况下，`question-answering` 流水线返回得分最高的跨度，即使模型的空值得分更高 —— 它*不会*自动返回空答案。要获得显式的"无答案"行为，在流水线调用中传递 `handle_impossible_answer=True`：流水线仅在空值得分超过每个跨度得分时返回空答案。无论如何，始终检查 `score` 字段。

### 第2步：检索增强流水线（示意）

```python
from sentence_transformers import SentenceTransformer  # 导入句子 Transformer
import numpy as np  # 导入 NumPy

encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")  # 编码器

corpus = [
    "Apple Inc. released the first iPhone on June 29, 2007.",
    "Macworld 2007 featured the iPhone announcement by Steve Jobs.",
    "Android launched in 2008 as Google's mobile operating system.",
    "The first iPod was released in 2001.",
]
corpus_embeddings = encoder.encode(corpus, normalize_embeddings=True)  # 编码并归一化

def retrieve(question, top_k=2):
    # 检索与问题最相关的段落
    q_emb = encoder.encode([question], normalize_embeddings=True)
    sims = (corpus_embeddings @ q_emb.T).squeeze()  # 计算余弦相似度
    order = np.argsort(-sims)[:top_k]  # 排序取 top_k
    return [corpus[i] for i in order]

def answer(question):
    # 检索 + 阅读流水线
    passages = retrieve(question, top_k=2)
    combined = " ".join(passages)
    return qa(question=question, context=combined)  # 在检索结果上回答问题

print(answer("When was the first iPhone released?"))
```

两阶段流水线。稠密检索器（Sentence-BERT）通过语义相似性找到相关段落。抽取式阅读器（RoBERTa-SQuAD）从组合的 top 段落中提取答案跨度。适用于小语料库。对于百万文档的语料库，使用 FAISS 或向量数据库。

### 第3步：带 RAG 的生成式

```python
def rag_generate(question, llm):
    # 带 RAG 的生成式问答
    passages = retrieve(question, top_k=3)
    prompt = f"""Context:
{chr(10).join('- ' + p for p in passages)}

Question: {question}

Answer using only the context above. If the context does not contain the answer, say "I don't know."
"""
    return llm(prompt)
```

提示模式很重要。明确告诉模型以上下文为基础，并在上下文不够时返回 "I don't know"，与朴素提示相比，可将幻觉率降低 40-60%。更复杂的模式添加引用、置信度分数和结构化提取。

### 第4步：反映真实世界的评估

SQuAD 使用**精确匹配（EM）** 和**词元级 F1**。EM 是在规范化之后（小写、去除标点、移除冠词）的严格匹配 —— 要么预测完全匹配，要么得 0 分。F1 是在预测和参考之间的词元重叠上计算的，给予部分分数。两者都低估了改写："June 29, 2007" vs "June 29th, 2007" 通常得 0 EM（序数破坏了规范化），但因重叠词元仍可获得可观的 F1。

对于生产 QA：

- **答案准确率**（LLM 判断或人工判断，因为指标无法捕捉语义等价性）。
- **引用准确率。** 被引用的段落是否实际支持答案？通过生成的引用和检索段落之间的字符串匹配可以轻松自动检查。
- **拒绝校准。** 当答案不在检索到的段落中时，系统是否正确地说"I don't know"？衡量错误自信率。
- **检索召回率。** 在评估阅读器之前，衡量检索器是否将正确的段落放入了 top-`k`。阅读器无法修复缺失的段落。

### RAGAS：2026 年生产评估框架

`RAGAS` 是专为 RAG 系统构建的，是 2026 年发布的默认选择。它无需金标准参考即可对四个维度评分：

- **忠实度（Faithfulness）。** 答案中的每个声明是否来自检索到的上下文？通过基于 NLI 的蕴涵测量。你的主要幻觉指标。
- **答案相关性（Answer relevance）。** 答案是否针对问题？通过从答案生成假设性问题并与真实问题比较来测量。
- **上下文精确率（Context precision）。** 在检索到的块中，有多少比例实际上是相关的？低精确率 = 提示中的噪声。
- **上下文召回率（Context recall）。** 检索到的集合是否包含所有需要的信息？低召回率 = 阅读器无法成功。

无参考评分让你可以在没有精心策划的金标准答案的情况下评估生产实时流量。在 LLM 作为裁判层之上用于开放性问题，其中精确匹配指标是无用的。

`pip install ragas`。插入你的检索器 + 阅读器。每个查询获得四个标量。对回归发出警报。

## 使用

2026 年的方案。

| 用例 | 推荐 |
|---------|-------------|
| 给定段落，找答案跨度 | `deepset/roberta-base-squad2` |
| 在固定语料库上，无法接受闭书 | RAG：稠密检索器 + LLM 阅读器 |
| 在文档存储上实时检索 | 带混合（BM25 + 稠密）检索器 + 重排序器的 RAG（课程 14） |
| 对话式 QA（后续问题） | 带对话历史的 LLM + 每轮 RAG |
| 高度事实性、受监管领域 | 权威语料库上的抽取式；绝不单独使用生成式 |

抽取式 QA 在 2026 年不再时尚，因为带 LLM 的 RAG 能处理更多情况。它在需要逐字引用的上下文中仍然发布：法律研究、法规合规、审计工具。

## 交付

保存为 `outputs/skill-qa-architect.md`：

```markdown
---
name: qa-architect
description: 选择 QA 架构、检索策略和评估计划。
version: 1.0.0
phase: 5
lesson: 13
tags: [nlp, qa, rag]
---

给定需求（语料库大小、问题类型、事实性约束、延迟预算），输出：

1. 架构。抽取式、带抽取式阅读器的 RAG、带生成式阅读器的 RAG、或闭书 LLM。一句话理由。
2. 检索器。无、BM25、稠密（命名编码器）或混合。
3. 阅读器。SQuAD 微调模型、按名称指定的 LLM、或"领域微调 DistilBERT"。
4. 评估。抽取式基准用 EM + F1；生产用答案准确率 + 引用准确率 + 拒绝校准。说明你在测量什么以及如何测量。

拒绝在监管或合规敏感问题上使用闭书 LLM 回答。拒绝任何没有检索召回率基线的 QA 系统（你无法在不了解检索器是否找到了正确段落的情况下评估阅读器）。标记需要多跳推理的问题需要使用专门的 HotpotQA 训练的多跳检索器。
```

## 关键术语

| 术语 | 人们说的意思 | 实际含义 |
|------|-----------------|-----------------------|
| Extractive QA | 找到答案跨度 | 预测给定段落中答案的开始和结束索引。 |
| Open-domain QA | 跨语料库 QA | 没有给定段落；必须先检索然后回答。 |
| RAG | 检索后生成 | 检索增强生成。检索器 + 阅读器流水线。 |
| SQuAD | 经典基准 | 斯坦福问答数据集。EM + F1 指标。 |
| Hallucination | 捏造的答案 | 阅读器输出不受检索到的上下文支持。 |
| Refusal calibration | 知道何时闭嘴 | 系统在无法回答时正确地说"I don't know"。 |

## 延伸阅读

- [Rajpurkar et al. (2016). SQuAD: 100,000+ Questions for Machine Comprehension of Text](https://arxiv.org/abs/1606.05250) —— 基准论文。
- [Karpukhin et al. (2020). Dense Passage Retrieval for Open-Domain QA](https://arxiv.org/abs/2004.04906) —— DPR，用于 QA 的经典稠密检索器。
- [Lewis et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) —— 命名 RAG 的论文。
- [Gao et al. (2023). Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997) —— 全面的 RAG 综述。



---

# 05-nlp-foundations-to-advanced/14-information-retrieval-search

# 信息检索与搜索（Information Retrieval and Search）

> BM25 精确但脆弱。稠密检索覆盖面广但会错过关键词。混合是 2026 年的默认选择。其他都是调优。

**类型：** 构建
**语言：** Python
**前置知识：** 阶段 5 · 02（BoW + TF-IDF），阶段 5 · 04（GloVe、FastText、子词）
**时间：** 约75分钟

## 问题

用户输入 "what happens if someone lies to get money" 并期望找到实际涵盖这一点的法规："Section 420 IPC。" 关键词搜索完全错过（没有共享词汇）。语义搜索也会错过，如果嵌入没有在法律文本上训练的话。真正的搜索必须同时处理两者。

IR 是每个 RAG 系统、每个搜索栏、每个文档站点的模糊查找下的流水线。2026 年在生产中工作的架构不是单一方法。它是一个互补方法的链条，每个方法捕捉前一个方法的失败。

本课程构建每个部分并指出每个方法捕捉的失败。

## 概念

![混合检索：BM25 + 稠密 + RRF + 交叉编码器重排序](../assets/retrieval.svg)

四层。选择你需要的。

1. **稀疏检索（BM25）。** 快速、精确匹配准确、语义上糟糕。在倒排索引上运行。在数百万文档上每查询低于 10ms。正确获得法规引用、产品代码、错误消息、命名实体。
2. **稠密检索。** 将查询和文档编码为向量。最近邻搜索。捕捉释义和语义相似性。错过相差一个字符的精确关键词匹配。使用 FAISS 或向量数据库每查询 50-200ms。
3. **融合。** 合并来自稀疏和稠密的排序列表。倒数排序融合（RRF）是简单的默认选择，因为它忽略原始分数（它们存在于不同的尺度）而只使用排序位置。当你知道一个信号在你的领域中占主导地位时，加权融合是一个选项。
4. **交叉编码器重排序。** 取融合结果中的 top-30。运行交叉编码器（查询 + 文档一起，对每对打分）。保留 top-5。交叉编码器每对比双编码器慢，但远更准确。你通过在 top-30 上运行它们来分摊成本。

三路检索（BM25 + 稠密 + 学习稀疏如 SPLADE）在 2026 年基准测试中优于两路，但需要学习稀疏索引的基础设施。对大多数团队来说，两路加交叉编码器重排序是最佳点。

## 构建

### 第1步：从头实现 BM25

```python
import math  # 导入数学模块
import re  # 导入正则表达式
from collections import Counter  # 导入计数器

TOKEN_RE = re.compile(r"[a-z0-9]+")  # 分词正则表达式

def tokenize(text):
    # 简单分词：小写 + 字母数字
    return TOKEN_RE.findall(text.lower())

class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        if not corpus:
            raise ValueError("corpus must not be empty")
        self.corpus = [tokenize(d) for d in corpus]  # 分词后的语料库
        self.k1 = k1  # 词频饱和度参数
        self.b = b  # 长度归一化参数
        self.n_docs = len(self.corpus)  # 文档数量
        self.avg_dl = sum(len(d) for d in self.corpus) / self.n_docs  # 平均文档长度
        self.df = Counter()  # 文档频率
        for doc in self.corpus:
            for term in set(doc):
                self.df[term] += 1

    def idf(self, term):
        # 计算逆文档频率
        n = self.df.get(term, 0)
        return math.log(1 + (self.n_docs - n + 0.5) / (n + 0.5))

    def score(self, query, doc_idx):
        # 计算 BM25 分数
        q_tokens = tokenize(query)
        doc = self.corpus[doc_idx]
        dl = len(doc)
        freq = Counter(doc)
        score = 0.0
        for term in q_tokens:
            f = freq.get(term, 0)
            if f == 0:
                continue
            numerator = f * (self.k1 + 1)
            denominator = f + self.k1 * (1 - self.b + self.b * dl / self.avg_dl)
            score += self.idf(term) * numerator / denominator
        return score

    def rank(self, query, top_k=10):
        # 对文档排序
        scored = [(self.score(query, i), i) for i in range(self.n_docs)]
        scored.sort(reverse=True)
        return scored[:top_k]
```

两个值得知道的参数。`k1=1.5` 控制词频饱和度；越高意味着词重复的权重越大。`b=0.75` 控制长度归一化；0 忽略文档长度，1 完全归一化。默认值来自 Robertson 在原始论文中的建议，很少需要调整。

### 第2步：使用双编码器进行稠密检索

```python
from sentence_transformers import SentenceTransformer  # 导入句子 Transformer
import numpy as np  # 导入 NumPy

def build_dense_index(corpus, model_id="sentence-transformers/all-MiniLM-L6-v2"):
    # 构建稠密检索索引
    encoder = SentenceTransformer(model_id)
    embeddings = encoder.encode(corpus, normalize_embeddings=True)  # 编码并归一化
    return encoder, embeddings

def dense_search(encoder, embeddings, query, top_k=10):
    # 稠密检索：余弦相似度搜索
    q_emb = encoder.encode([query], normalize_embeddings=True)  # 编码查询
    sims = (embeddings @ q_emb.T).flatten()  # 计算所有相似度
    order = np.argsort(-sims)[:top_k]  # 取 top_k
    return [(float(sims[i]), int(i)) for i in order]
```

L2 归一化嵌入，使得点积等于余弦。`all-MiniLM-L6-v2` 是 384 维、快速且对大多数英语检索足够强大。对于多语言工作，使用 `paraphrase-multilingual-MiniLM-L12-v2`。对于最高准确率，使用 `bge-large-en-v1.5` 或 `e5-large-v2`。

### 第3步：倒数排序融合（RRF）

```python
def reciprocal_rank_fusion(rankings, k=60):
    # 倒数排序融合：合并多个排序列表
    scores = {}
    for ranking in rankings:
        for rank, (_, doc_idx) in enumerate(ranking):
            # 每个文档的分数是 1/(k + rank + 1) 的和
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank + 1)
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(score, doc_idx) for doc_idx, score in fused]
```

`k=60` 常量来自原始 RRF 论文。更高的 `k` 会扁平化排序差异的贡献；更低的 `k` 使顶级排序占主导。60 是已发布的默认值，很少需要调整。

### 第4步：混合搜索 + 重排序

```python
from sentence_transformers import CrossEncoder  # 导入交叉编码器

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")  # 加载重排序器

def hybrid_search(query, bm25, encoder, dense_embeddings, corpus, top_k=5, pool_size=30, reranker=reranker):
    # 混合搜索：BM25 + 稠密 + RRF + 交叉编码器重排序
    sparse_ranking = bm25.rank(query, top_k=pool_size)  # BM25 检索
    dense_ranking = dense_search(encoder, dense_embeddings, query, top_k=pool_size)  # 稠密检索
    fused = reciprocal_rank_fusion([sparse_ranking, dense_ranking])[:pool_size]  # RRF 融合

    pairs = [(query, corpus[doc_idx]) for _, doc_idx in fused]  # 准备重排序对
    scores = reranker.predict(pairs)  # 交叉编码器打分
    reranked = sorted(zip(scores, [doc_idx for _, doc_idx in fused]), reverse=True)  # 按分数排序
    return reranked[:top_k]
```

三个阶段组成。BM25 找到词汇匹配。稠密找到语义匹配。RRF 合并两个排序而不需要分数校准。交叉编码器使用查询-文档对一起重新对 top-30 打分，捕捉双编码器错过的细粒度相关性。保留 top-5。

### 第5步：评估

| 指标 | 含义 |
|--------|---------|
| Recall@k | 在正确文档存在的查询中，它出现在 top-k 中的频率是多少？ |
| MRR（平均倒数排名） | 第一个相关文档的 1/排名 的平均值。 |
| nDCG@k | 考虑相关性等级，而不仅仅是二元相关/不相关。 |

对于 RAG 特别来说，检索器的 **Recall@k** 是最重要的数字。如果正确的段落不在检索到的集合中，你的阅读器无法回答。

调试提示：对于失败的查询，对比稀疏和稠密排序。如果一个找到了正确的文档而另一个没有，你就有一个词汇不匹配（修复：添加缺失的一半）或一个语义歧义（修复：更好的嵌入或重排序器）。

## 使用

2026 年的方案：

| 规模 | 方案 |
|-------|-------|
| 1k-100k 文档 | 内存中的 BM25 + `all-MiniLM-L6-v2` 嵌入 + RRF。无需独立数据库。 |
| 100k-10M 文档 | 稠密用 FAISS 或 pgvector + BM25 用 Elasticsearch / OpenSearch。并行运行。 |
| 10M+ 文档 | Qdrant / Weaviate / Vespa / Milvus 带混合支持。在 top-30 上交叉编码器重排序。 |
| 最佳质量前沿 | 三路（BM25 + 稠密 + SPLADE）+ ColBERT 晚期交互重排序 |

无论你选择什么，都要为评估预留预算。在基准测试端到端 RAG 准确率之前，先基准测试检索召回率。阅读器无法修复检索器遗漏的内容。

### 2026 年生产 RAG 的硬核经验教训

- **80% 的 RAG 失败可追溯到摄入和分块，而不是模型。** 团队花费数周时间更换 LLM 和调整提示，而检索器每三次查询就默默地返回错误的上下文。首先修复分块。
- **分块策略比分块大小更重要。** 固定大小的分割会破坏表格、代码和嵌套标题。句子感知是默认的；语义或基于 LLM 的分块对技术文档和产品手册有回报。
- **父文档模式。** 检索小的"子"块以获得精确性。当多个子块来自同一父节时，替换为父块以保留上下文。这持续提升答案质量，无需重新训练。
- **k_rerank=3 通常是最优的。** 超过这个的每个额外块都会增加词元成本和生成延迟，而不提升答案质量。如果对你来说 k=8 仍然优于 k=3，那么重排序器表现不佳。
- **HyDE / 查询扩展。** 从查询中生成一个假设性答案，嵌入它，进行检索。桥接了短问题和长文档之间的措辞差距。无需训练的免费精确率提升。
- **上下文预算低于 8K 词元。** 在该限制下持续命中意味着重排序器阈值太宽松。
- **对一切进行版本控制。** 提示、分块规则、嵌入模型、重排序器。任何漂移都会静默地破坏答案质量。CI 门控基于忠实度、上下文精确率和未回答率在用户看到之前阻止回归。
- **三路检索（BM25 + 稠密 + 学习稀疏如 SPLADE）优于两路**，在 2026 年基准测试中，特别是对于混合专有名词和语义的查询。当基础设施支持 SPLADE 索引时发布。

根据 2026 年行业测量，正确的检索设计可将幻觉减少 70-90%。大多数 RAG 性能提升来自更好的检索，而不是模型微调。

## 交付

保存为 `outputs/skill-retrieval-picker.md`：

```markdown
---
name: retrieval-picker
description: 为给定的语料库和查询模式选择检索方案。
version: 1.0.0
phase: 5
lesson: 14
tags: [nlp, retrieval, rag, search]
---

给定需求（语料库大小、查询模式、延迟预算、质量要求、基础设施约束），输出：

1. 方案。仅 BM25、仅稠密、混合（BM25 + 稠密 + RRF）、混合 + 交叉编码器重排序、或三路（BM25 + 稠密 + 学习稀疏）。
2. 稠密编码器。指定具体模型。匹配语言、领域和上下文长度。
3. 重排序器。如果使用，指定具体的交叉编码器模型。标记重排序会在 top-30 上增加 30-100ms 延迟。
4. 评估计划。Recall@10 是主要的检索器指标。多答案用 MRR。先基线，然后衡量增量改进。

拒绝在具有命名实体、错误代码或产品 SKU 的语料库上仅推荐稠密检索，除非用户有证据表明稠密能处理精确匹配。拒绝在高风险检索（法律、医学）中跳过重排序，其中最终的 top-5 决定了用户的答案。
```

## 关键术语

| 术语 | 人们说的意思 | 实际含义 |
|------|-----------------|-----------------------|
| BM25 | 关键词搜索 | Okapi BM25。按词频、IDF 和长度对文档评分。 |
| Dense retrieval | 向量搜索 | 将查询和文档编码为向量，找最近邻。 |
| Bi-encoder | 嵌入模型 | 独立编码查询和文档。查询时速度快。 |
| Cross-encoder | 重排序器模型 | 一起编码查询和文档。慢但准确。 |
| RRF | 排序融合 | 通过求和 `1/(k + rank)` 合并两个排序。 |
| Recall@k | 检索指标 | 相关文档在 top-k 中的查询比例。 |

## 延伸阅读

- [Robertson and Zaragoza (2009). The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf) —— BM25 的权威处理。
- [Karpukhin et al. (2020). Dense Passage Retrieval for Open-Domain QA](https://arxiv.org/abs/2004.04906) —— DPR，经典双编码器。
- [Formal et al. (2021). SPLADE: Sparse Lexical and Expansion Model](https://arxiv.org/abs/2107.05720) —— 缩小与稠密之间差距的学习稀疏检索器。
- [Cormack, Clarke, Buttcher (2009). Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) —— RRF 论文。
- [Khattab and Zaharia (2020). ColBERT: Efficient and Effective Passage Search](https://arxiv.org/abs/2004.12832) —— 晚期交互检索。



---

# 05-nlp-foundations-to-advanced/15-topic-modeling

# 主题建模（Topic Modeling）—— LDA 和 BERTopic

> LDA：文档是主题的混合，主题是词上的分布。BERTopic：文档在嵌入空间中聚类，聚类就是主题。相同目标，不同原语。

**类型：** 学习
**语言：** Python
**前置知识：** 阶段 5 · 02（BoW + TF-IDF），阶段 5 · 03（Word2Vec）
**时间：** 约45分钟

## 问题

你有一万个客户支持工单、五万篇新闻文章或二十万条推文。你需要在不阅读的情况下知道集合是关于什么的。你没有标注的类别。你甚至不知道有多少个类别存在。

主题建模在无监督的情况下回答了这个问题。给它一个语料库，返回一小套连贯的主题，以及每个文档在这些主题上的分布。

两个算法家族占主导地位。LDA（2003）将每个文档视为潜在主题的混合，每个主题视为词上的分布。推理是贝叶斯的。它在需要混合成员身份主题分配和可解释的词级概率分布的生产环境中仍然被使用。

BERTopic（2020）用 BERT 编码文档，用 UMAP 降维，用 HDBSCAN 聚类，并通过基于类别的 TF-IDF 提取主题词。它在短文本、社交媒体以及语义相似性比词重叠更重要的任何地方胜出。一个文档得到一个主题，这对长文本内容来说是一个限制。

本课程为两者建立直觉，并指出在给定语料库时选择哪一个。

## 概念

![LDA 混合模型 vs BERTopic 聚类](../assets/topic-modeling.svg)

**LDA 生成故事。** 每个主题是词上的分布。每个文档是主题的混合。为了生成文档中的一个词，从文档的混合中采样一个主题，然后从该主题的分布中采样一个词。推理逆转了这一过程：给定观察到的词，推断每个文档的主题分布和每个主题的词分布。折叠吉布斯采样或变分贝叶斯完成了数学工作。

关键的 LDA 输出：

- `doc_topic`：矩阵 `(n_docs, n_topics)`，每行和为 1（文档的主题混合）。
- `topic_word`：矩阵 `(n_topics, vocab_size)`，每行和为 1（主题的词分布）。

**BERTopic 流水线。**

1. 用句子 Transformer（如 `all-MiniLM-L6-v2`）编码每个文档。384 维向量。
2. 用 UMAP 降维到约 5 维。BERT 嵌入对于聚类来说维度太高。
3. 用 HDBSCAN 聚类。基于密度的，产生可变大小的聚类和一个"离群点"标签。
4. 对每个聚类，基于聚类的文档计算基于类别的 TF-IDF 以提取 top 词。

输出是每个文档一个主题（加上一个 -1 离群点标签）。可选地，通过 HDBSCAN 的概率向量实现软成员身份。

## 构建

### 第1步：通过 scikit-learn 使用 LDA

```python
from sklearn.feature_extraction.text import CountVectorizer  # 导入计数向量化器
from sklearn.decomposition import LatentDirichletAllocation  # 导入 LDA
import numpy as np  # 导入 NumPy

def fit_lda(documents, n_topics=5, max_features=1000):
    # 拟合 LDA 模型
    cv = CountVectorizer(
        max_features=max_features,  # 最大特征数
        stop_words="english",  # 移除英语停用词
        min_df=2,  # 最小文档频率
        max_df=0.9,  # 最大文档频率
    )
    X = cv.fit_transform(documents)  # 文档-词矩阵
    lda = LatentDirichletAllocation(
        n_components=n_topics,  # 主题数
        random_state=42,
        max_iter=50,
        learning_method="online",  # 在线学习
    )
    doc_topic = lda.fit_transform(X)  # 拟合并转换
    feature_names = cv.get_feature_names_out()  # 获取特征名称
    return lda, cv, doc_topic, feature_names

def print_top_words(lda, feature_names, n_top=10):
    # 打印每个主题的 top 词
    for idx, topic in enumerate(lda.components_):
        top_idx = np.argsort(-topic)[:n_top]  # 选取概率最高的词
        words = [feature_names[i] for i in top_idx]
        print(f"topic {idx}: {' '.join(words)}")
```

注意：移除了停用词，min_df 和 max_df 过滤了罕见和普遍存在的词，使用 CountVectorizer（不是 TfidfVectorizer），因为 LDA 期望原始计数。

### 第2步：BERTopic（生产环境）

```python
from bertopic import BERTopic  # 导入 BERTopic

topic_model = BERTopic(
    embedding_model="sentence-transformers/all-MiniLM-L6-v2",  # 嵌入模型
    min_topic_size=15,  # 最小主题大小
    verbose=True,  # 详细输出
)

topics, probs = topic_model.fit_transform(documents)  # 拟合模型
info = topic_model.get_topic_info()  # 获取主题信息
print(info.head(20))  # 打印前20个主题
valid_topics = info[info["Topic"] != -1]["Topic"].tolist()  # 排除离群主题
for topic_id in valid_topics[:5]:
    print(f"topic {topic_id}: {topic_model.get_topic(topic_id)[:10]}")
```

对 `Topic != -1` 的过滤去掉了 BERTopic 的离群值桶（HDBSCAN 无法聚类的文档）。`min_topic_size` 控制 HDBSCAN 的最小聚类大小；BERTopic 的库默认值是 10。本示例为了课程规模明确设置为 15。对于超过 10000 个文档的语料库，增加到 50 或 100。

### 第3步：评估

两种方法都输出主题词。问题在于这些词是否连贯。

- **主题连贯性（c_v）。** 结合滑动窗口上下文中 top 词对的 NPMI（归一化逐点互信息），将分数聚合成主题向量，并通过余弦相似度比较这些向量。越高越好。使用 `gensim.models.CoherenceModel` 并设置 `coherence="c_v"`。
- **主题多样性。** 所有主题的 top 词中唯一词的比例。越高越好（主题不重叠）。
- **定性检查。** 阅读每个主题的 top 词。它们是否命名了一个真实的东西？人类判断仍然是最后一道防线。

## 何时选择哪个

| 场景 | 选择 |
|-----------|------|
| 短文本（推文、评论、标题） | BERTopic |
| 带主题混合的长文档 | LDA |
| 无 GPU / 有限计算 | LDA 或 NMF |
| 需要文档级多主题分布 | LDA |
| 用于主题标注的 LLM 集成 | BERTopic（直接支持） |
| 资源受限的边缘部署 | LDA |
| 最大语义连贯性 | BERTopic |

最大的实际考虑因素是文档长度。BERT 嵌入会截断；LDA 计数在任何长度上都有效。对于比嵌入模型上下文更长的文档，要么分块 + 聚合，要么使用 LDA。

## 使用

2026 年的方案：

- **BERTopic。** 短文本和任何语义重要的情况的默认选择。
- **`gensim.models.LdaModel`。** 经典 LDA 用于生产，成熟、经过实战检验。
- **`sklearn.decomposition.LatentDirichletAllocation`。** 实验用的简单 LDA。
- **NMF。** 非负矩阵分解。LDA 的快速替代品，在短文本上有相当的质量。
- **Top2Vec。** 与 BERTopic 类似的设计。社区较小，但在一些基准测试上表现良好。
- **FASTopic。** 较新，在非常大的语料库上比 BERTopic 更快。
- **基于 LLM 的标注。** 运行任何聚类，然后提示模型命名每个聚类。

## 交付

保存为 `outputs/skill-topic-picker.md`：

```markdown
---
name: topic-picker
description: 为语料库选择 LDA 或 BERTopic。指定库、参数、评估。
version: 1.0.0
phase: 5
lesson: 15
tags: [nlp, topic-modeling]
---

给定语料库描述（文档数量、平均长度、领域、语言、计算预算），输出：

1. 算法。LDA / NMF / BERTopic / Top2Vec / FASTopic。一句话理由。
2. 配置。主题数：`推荐 = max(5, round(sqrt(n_docs)))`，在 40000 文档以下的语料库上限为 200；仅在语料库真正大（>40k）且注意增加的计算成本时才允许超过 200。`min_df` / `max_df` 过滤器和神经方法的嵌入模型也属于此处。
3. 评估。通过 `gensim.models.CoherenceModel` 的主题连贯性（c_v）、主题多样性和 20 个样本的人工阅读。
4. 需要探测的失败模式。对于 LDA，"垃圾主题"吸收了停用词和频繁词。对于 BERTopic，-1 离群点聚类吞没了模糊文档。

拒绝在文档长度超过嵌入模型上下文窗口时推荐 BERTopic，除非有分块策略。拒绝在非常短的文本（推文、10 词元以下的评论）上推荐 LDA，因为连贯性会崩溃。标记任何低于 5 的主题数选择可能错误；标记 40000 文档以下语料库超过 200 个主题为可能过度分割。
```

## 关键术语

| 术语 | 人们说的意思 | 实际含义 |
|------|-----------------|-----------------------|
| Topic | 语料库所涉及的一个事物 | 词上的概率分布（LDA）或相似文档的聚类（BERTopic）。 |
| Mixed membership | 文档有多个主题 | LDA 为每个文档分配在所有主题上的分布。 |
| UMAP | 降维 | 保留局部结构的流形学习；用于 BERTopic。 |
| HDBSCAN | 密度聚类 | 发现可变大小的聚类；为离群点产生"噪声"标签（-1）。 |
| c_v coherence | 主题质量指标 | 滑动窗口内 top 主题词的平均逐点互信息。 |

## 延伸阅读

- [Blei, Ng, Jordan (2003). Latent Dirichlet Allocation](https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf) —— LDA 论文。
- [Grootendorst (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure](https://arxiv.org/abs/2203.05794) —— BERTopic 论文。
- [Roder, Both, Hinneburg (2015). Exploring the Space of Topic Coherence Measures](https://svn.aksw.org/papers/2015/WSDM_Topic_Evaluation/public.pdf) —— 介绍了 c_v 及其相关指标的论文。
- [BERTopic documentation](https://maartengr.github.io/BERTopic/) —— 生产参考。优秀的示例。



---

# 05-nlp-foundations-to-advanced/16-text-generation-pre-transformer

# 预Transformer时代的文本生成 — N-gram语言模型

> 如果一个词令人意外，说明模型不好。困惑度(Perplexity)将意外量化为一个数字。平滑(Smoothing)使其保持有限。

**类型：** 动手实践
**语言：** Python
**前置知识：** 阶段5·01（文本处理），阶段2·14（朴素贝叶斯）
**预计时间：** ~45分钟

## 问题背景

在Transformer之前，在RNN之前，在词嵌入之前，语言模型通过统计一个词在其前`n-1`个词之后出现的次数来预测下一个词。统计"the cat" → "sat"出现了47次，"the cat" → "jumped"出现了12次，"the cat" → "refrigerator"出现了0次。归一化即可得到概率分布。

这就是n-gram语言模型。从1980年到2015年，它运行在每个语音识别器、每个拼写检查器和每个基于短语的机器翻译系统中。当你需要廉价的设备端语言建模时，它至今仍在运行。

有趣的问题是如何处理未见过的n-gram。一个基于原始计数的模型会将任何未见过的事件赋予零概率，这是灾难性的，因为句子很长，几乎所有长句子都包含至少一个未见过的序列。五十年的平滑(Smoothing)研究解决了这个问题。Kneser-Ney平滑是其成果，现代深度学习继承了这个经验传统。

## 核心概念

![N-gram模型：计数、平滑、生成](../assets/ngram.svg)

**N-gram概率：** `P(w_i | w_{i-n+1}, ..., w_{i-1})`。固定`n`（通常trigram取3，4-gram取4）。从计数中计算：

```text
P(w | context) = count(context, w) / count(context)
```

**零计数问题。** 任何在训练中未见过的n-gram概率为零。2007年对Brown语料库的一项研究发现，即使是一个4-gram模型，也有30%的保留4-gram在训练中未见过。如果不做平滑(Smoothing)，你无法在真实文本上进行评估。

**平滑方法，按复杂度排序：**

1. **Laplace（加一平滑）。** 给每个计数加1。简单，但对稀有事件效果很差。
2. **Good-Turing。** 根据"频次的频次"，将概率质量从高频事件重新分配给未见过的事件。
3. **插值法(Interpolation)。** 结合n-gram、(n-1)-gram等估计值，使用可调权重。
4. **回退法(Backoff)。** 如果n-gram计数为零，则回退到(n-1)-gram。Katz回退法对此进行了归一化。
5. **绝对折扣法(Absolute discounting)。** 从所有计数中减去固定折扣`D`，重新分配给未见过的事件。
6. **Kneser-Ney。** 绝对折扣法加上一个巧妙的低阶模型选择：使用*延续概率(continuation probability)*（一个词出现在多少种不同上下文中）而不是原始频率。

Kneser-Ney的洞察非常深刻。"San Francisco"是一个常见的bigram。单字"Francisco"主要出现在"San"之后。朴素的绝对折扣法会给"Francisco"很高的单字概率（因为计数很高）。Kneser-Ney发现"Francisco"只出现在一个上下文中，因此相应地降低了它的延续概率。结果：一个以"Francisco"结尾的新奇bigram获得了适当的低概率。

**评估：困惑度(Perplexity)。** 在保留测试集上，每个词的平均负对数似然的指数。越低越好。困惑度为100意味着模型就像在100个词中均匀随机选择一样困惑。

```text
perplexity = exp(- (1/N) * Σ log P(w_i | context_i))
```

## 动手实践

### 第1步：trigram计数

```python
from collections import Counter, defaultdict


def train_ngram(corpus_tokens, n=3):
    ngrams = Counter()       # 存储n-gram计数
    contexts = Counter()     # 存储上下文计数
    for sentence in corpus_tokens:
        padded = ["<s>"] * (n - 1) + sentence + ["</s>"]  # 添加句子边界标记
        for i in range(len(padded) - n + 1):
            ctx = tuple(padded[i:i + n - 1])     # 获取前n-1个词作为上下文
            word = padded[i + n - 1]              # 获取当前词
            ngrams[ctx + (word,)] += 1            # n-gram计数加1
            contexts[ctx] += 1                     # 上下文计数加1
    return ngrams, contexts


def raw_probability(ngrams, contexts, context, word):
    ctx = tuple(context)
    if contexts.get(ctx, 0) == 0:    # 如果上下文未出现，返回0
        return 0.0
    return ngrams.get(ctx + (word,), 0) / contexts[ctx]  # 计算原始概率
```

输入是分词后的句子列表。输出是n-gram计数和上下文计数。`<s>`和`</s>`是句子边界标记。

### 第2步：Laplace平滑

```python
def laplace_probability(ngrams, contexts, vocab_size, context, word):
    ctx = tuple(context)
    numerator = ngrams.get(ctx + (word,), 0) + 1      # 分子加1
    denominator = contexts.get(ctx, 0) + vocab_size     # 分母加词汇表大小
    return numerator / denominator
```

给每个计数加1。可以平滑但过度分配概率质量给未见过事件，同时损害了已知的稀有事件。

### 第3步：Kneser-Ney（bigram，插值版）

```python
def kneser_ney_bigram_model(corpus_tokens, discount=0.75):
    unigrams = Counter()          # 存储单字计数
    bigrams = Counter()           # 存储bigram计数
    unigram_contexts = defaultdict(set)  # 存储每个词出现的上下文集合

    for sentence in corpus_tokens:
        padded = ["<s>"] + sentence + ["</s>"]  # 添加句子边界
        for i, w in enumerate(padded):
            unigrams[w] += 1                     # 单字计数加1
            if i > 0:
                prev = padded[i - 1]
                bigrams[(prev, w)] += 1          # bigram计数加1
                unigram_contexts[w].add(prev)     # 记录该词出现过的上下文

    total_unique_bigrams = sum(len(ctx_set) for ctx_set in unigram_contexts.values())
    continuation_prob = {
        w: len(ctx_set) / total_unique_bigrams for w, ctx_set in unigram_contexts.items()
    }  # 延续概率：词出现在多少种不同上下文中

    context_totals = Counter()
    for (prev, w), count in bigrams.items():
        context_totals[prev] += count  # 每个上文的总计数

    unique_follow = defaultdict(set)
    for (prev, w) in bigrams:
        unique_follow[prev].add(w)     # 每个上文后出现过的不同词

    def prob(prev, w):
        count = bigrams.get((prev, w), 0)
        denom = context_totals.get(prev, 0)
        if denom == 0:
            return continuation_prob.get(w, 1e-9)  # 未见上下文，返回延续概率
        first_term = max(count - discount, 0) / denom  # 折扣后的主项
        lambda_prev = discount * len(unique_follow[prev]) / denom  # 折扣释放的概率质量
        return first_term + lambda_prev * continuation_prob.get(w, 1e-9)

    return prob
```

三个活动部件。`continuation_prob`捕捉"这个词出现在多少种不同上下文中？"（Kneser-Ney的创新点）。`lambda_prev`是折扣释放出的质量，用于加权回退项。最终概率是折扣后的主项加上加权的延续项。

### 第4步：通过采样生成文本

```python
import random


def generate(prob_fn, vocab, prefix, max_len=30, seed=0):
    rng = random.Random(seed)       # 使用固定种子确保可重复性
    tokens = list(prefix)            # 以给定前缀开始
    for _ in range(max_len):
        candidates = [(w, prob_fn(tokens[-1], w)) for w in vocab]  # 计算每个词的概率
        total = sum(p for _, p in candidates)
        r = rng.random() * total     # 在总概率质量中随机选一点
        acc = 0.0  # 累积概率
        for w, p in candidates:
            acc += p  # 累加概率
            if r <= acc:             # 累积概率超过随机值，选择该词
                tokens.append(w)
                break
        if tokens[-1] == "</s>":     # 遇到句子结束符则停止
            break
    return tokens
```

按概率比例采样。不同种子会生成不同的输出。如需类似beam-search的输出，每一步选取argmax（贪心策略）并添加一个小的随机控制旋钮（温度系数temperature）。

### 第5步：困惑度

```python
import math


def perplexity(prob_fn, sentences):
    total_log_prob = 0.0  # 累计对数概率
    total_tokens = 0  # 累计token总数
    for sentence in sentences:
        padded = ["<s>"] + sentence + ["</s>"]  # 添加句子边界
        for i in range(1, len(padded)):
            p = prob_fn(padded[i - 1], padded[i])  # 计算前一个词到当前词的概率
            total_log_prob += math.log(max(p, 1e-12))  # 累加对数概率，防止log(0)
            total_tokens += 1
    return math.exp(-total_log_prob / total_tokens)  # 计算困惑度
```

越低越好。对于Brown语料库，调整良好的4-gram Kneser-Ney模型困惑度约为140。同样的测试集上，Transformer语言模型可以达到15-30。差距约为10倍。这就是该领域向前发展的原因。

## 应用实践

- **经典NLP教学。** 你能得到对平滑(Smoothing)、MLE和困惑度(Perplexity)最清晰的理解。
- **KenLM。** 生产级n-gram库。用于对延迟敏感的语音和机器翻译系统中的重打分。
- **设备端自动补全。** 键盘中的Trigram模型。至今仍在用。
- **基线对比。** 在宣布你的神经语言模型效果好之前，始终先计算一个n-gram LM的困惑度。如果你的Transformer没有大幅超过Kneser-Ney，说明有问题。

## 交付清单

保存为 `outputs/prompt-lm-baseline.md`：

```markdown
---
name: lm-baseline
description: 在训练神经LM之前，构建一个可复现的n-gram语言模型基线。
phase: 5
lesson: 16
---

给定一个语料库和目标用途（下一个词预测、重打分、困惑度基线），输出：

1. N-gram阶数。通用英语用Trigram，大规模语料用4-gram，语音重打分用5-gram。
2. 平滑方法。修改版Kneser-Ney是默认选择；仅教学用途用Laplace。
3. 库选择。生产环境用`kenlm`，教学用`nltk.lm`，仅为了学习才自己实现。
4. 评估。保留集上的困惑度，确保训练集和测试集使用一致的分词方式。

拒绝在比较不同系统时使用不同分词方式计算的困惑度——困惑度数值只有在完全相同分词条件下才可比较。标记测试集中的OOV率；Kneser-Ney对OOV处理较差，除非在训练期间预留特殊的<UNK>标记。
```

## 关键术语

| 术语 | 表面意思 | 实际含义 |
|------|---------|---------|
| N-gram | 词序列 | 由`n`个连续标记组成的序列。 |
| 平滑(Smoothing) | 避免零概率 | 重新分配概率质量，使未见过的事件获得非零概率。 |
| 困惑度(Perplexity) | LM质量指标 | 保留数据上的`exp(-平均对数概率)`。越低越好。 |
| 回退(Backoff) | 回退到更短的上下文 | 如果trigram计数为零，使用bigram。Katz回退法将其形式化。 |
| Kneser-Ney | 最佳的n-gram平滑方法 | 绝对折扣法 + 低阶模型的延续概率。 |
| 延续概率(Continuation probability) | Kneser-Ney特有 | `P(w)`按`w`出现的上下文数量加权，而非原始计数。 |

## 延伸阅读

- [Jurafsky and Martin — Speech and Language Processing, Chapter 3 (2026 draft)](https://web.stanford.edu/~jurafsky/slp3/3.pdf) — n-gram LM和平滑的权威论述。
- [Chen and Goodman (1998). An Empirical Study of Smoothing Techniques for Language Modeling](https://dash.harvard.edu/handle/1/25104739) — 确定Kneser-Ney为最佳n-gram平滑方法的论文。
- [Kneser and Ney (1995). Improved Backing-off for M-gram Language Modeling](https://ieeexplore.ieee.org/document/479394) — 原始Kneser-Ney论文。
- [KenLM](https://kheafield.com/code/kenlm/) — 快速生产级n-gram LM，2026年仍用于延迟敏感型应用。



---

# 05-nlp-foundations-to-advanced/17-chatbots-rule-to-neural

# 聊天机器人 — 从基于规则到神经网络再到LLM智能体

> ELIZA用模式匹配来回复。DialogFlow映射意图。GPT从权重中生成答案。Claude运行工具并进行验证。每个时代都解决了前一个时代最严重的失败。

**类型：** 理论学习
**语言：** Python
**前置知识：** 阶段5·13（问答系统），阶段5·14（信息检索）
**预计时间：** ~75分钟

## 问题背景

用户说"我想改签我的航班。"系统需要弄清楚他们想要什么，缺少哪些信息，如何获取这些信息，以及如何完成操作。然后用户说"等一下，如果我改成取消呢？"系统必须记住上下文，切换任务，并保持状态。

对话对于ML系统来说是困难的。输入是开放式的。输出必须在多轮对话中保持连贯。系统可能需要对现实世界采取行动（改签航班、扣款）。每一步错误用户都能看到。

聊天机器人架构经历了四种范式，每种范式的引入都是因为前一种范式失败得太明显。本课按顺序讲解它们。2026年的生产环境是最后两种范式的混合体。

## 核心概念

![聊天机器人演进：基于规则 → 检索式 → 神经式 → 智能体](../assets/chatbot.svg)

**基于规则（ELIZA、AIML、DialogFlow）。** 手工编写的模式匹配用户输入并生成响应。意图分类器将请求路由到预定义的流程。槽位填充状态机收集所需信息。在其设计的狭窄范围内表现出色。一旦超出范围立即失效。至今仍部署在对安全性要求极高的领域（银行认证、机票预订），这些领域不允许出现幻觉。

**检索式。** 类似FAQ的系统。对每一对（话语，回应）进行编码。运行时，对用户消息进行编码并检索最接近的已存储回应。可以想象为Zendesk经典的"相似文章"功能。比规则系统更好地处理同义改写。不生成内容，因此没有幻觉。

**神经式（seq2seq）。** 在对话日志上训练的编码器-解码器。从零开始生成回应。流畅但容易产生通用输出（"我不知道"）和事实偏离。永远不能可靠地保持在话题上。这就是Google、Facebook和Microsoft在2016-2019年都推出过令人失望的聊天机器人的原因。

**LLM智能体。** 一个语言模型被封装在一个循环中，该循环进行规划、调用工具和验证结果。不是带有长提示的聊天机器人。而是一个智能体循环：规划 → 调用工具 → 观察结果 → 决定下一步。以检索为先的 grounding（RAG）防止它产生幻觉。工具调用让它能真正执行操作。这就是2026年的架构。

这四种范式不是顺序替代关系。2026年的生产聊天机器人会遍历全部四种：用基于规则处理认证和破坏性操作，用检索式处理FAQ，用神经式生成自然的措辞，用LLM智能体处理模糊的开放式查询。

## 动手实践

### 第1步：基于规则的模式匹配

```python
import re


class RulePattern:
    def __init__(self, pattern, response_template):
        self.regex = re.compile(pattern, re.IGNORECASE)  # 编译正则，忽略大小写
        self.template = response_template                  # 响应模板


PATTERNS = [
    RulePattern(r"my name is (\w+)", "Nice to meet you, {0}."),
    RulePattern(r"i (need|want) (.+)", "Why do you {0} {1}?"),
    RulePattern(r"i feel (.+)", "Why do you feel {0}?"),
    RulePattern(r"(.*)", "Tell me more about that."),    # 兜底模式
]


def rule_based_respond(user_input):
    for pattern in PATTERNS:
        m = pattern.regex.match(user_input.strip())  # 匹配用户输入
        if m:
            return pattern.template.format(*m.groups())  # 用匹配结果填充模板
    return "I don't understand."
```

20行代码实现ELIZA。反射技巧（"I feel sad" → "Why do you feel sad"）是Weizenbaum 1966年经典的"心理治疗师"演示。至今仍有教学意义。

### 第2步：检索式（FAQ）

这个示例代码需要 `pip install sentence-transformers`（会拉入torch）。本课程可运行的`code/main.py`使用stdlib的Jaccard相似度，因此无需外部依赖即可运行。

```python
from sentence_transformers import SentenceTransformer
import numpy as np


FAQ = [
    ("how do i reset my password", "Go to Settings > Security > Reset Password."),
    ("how do i cancel my order", "Go to Orders, find the order, click Cancel."),
    ("what is your return policy", "30-day returns on unused items, original packaging."),
]


encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")  # 加载句子编码器
faq_questions = [q for q, _ in FAQ]         # 提取FAQ问题列表
faq_embeddings = encoder.encode(faq_questions, normalize_embeddings=True)  # 编码FAQ问题


def faq_respond(user_input, threshold=0.5):
    q_emb = encoder.encode([user_input], normalize_embeddings=True)[0]  # 编码用户输入
    sims = faq_embeddings @ q_emb           # 计算所有FAQ的相似度
    best = int(np.argmax(sims))             # 找到最相似的FAQ
    if sims[best] < threshold:              # 如果低于阈值，拒绝回答
        return None
    return FAQ[best][1]                     # 返回对应的答案
```

基于阈值的拒绝是关键设计选择。如果最佳匹配不够接近，返回`None`让系统升级处理。

### 第3步：神经式生成（基线）

使用一个小型指令微调的编码器-解码器（FLAN-T5）或微调后的对话模型。2026年单独使用无法用于生产（矛盾、偏离主题、事实性错误），但作为混合系统的一部分用于自然措辞。DialoGPT风格的纯解码器模型需要显式的轮次分隔符和EOS处理才能生成连贯回复；FLAN-T5的text2text管道开箱即用，适合教学示例。

```python
from transformers import pipeline

chatbot = pipeline("text2text-generation", model="google/flan-t5-small")  # 加载预训练模型

response = chatbot("Respond politely to: Hi there!", max_new_tokens=40)  # 生成回复
print(response[0]["generated_text"])
```

### 第4步：LLM智能体循环

2026年生产环境的形态：

```python
def agent_loop(user_message, tools, llm, max_steps=5):
    history = [{"role": "user", "content": user_message}]  # 初始化对话历史
    for _ in range(max_steps):
        response = llm(history, tools=tools)   # 调用LLM，传入历史记录和工具
        tool_call = response.get("tool_call")   # 检查LLM是否想要调用工具
        if tool_call:
            tool_name = tool_call.get("name")
            args = tool_call.get("arguments")
            if not isinstance(tool_name, str) or tool_name not in tools:
                history.append({"role": "assistant", "tool_call": tool_call})
                history.append({"role": "tool", "name": str(tool_name), "content": f"error: unknown tool {tool_name!r}"})
                continue  # 未知工具，继续下一次迭代
            if not isinstance(args, dict):
                history.append({"role": "assistant", "tool_call": tool_call})
                history.append({"role": "tool", "name": tool_name, "content": f"error: arguments must be a dict, got {type(args).__name__}"})
                continue  # 参数格式错误，继续下一次迭代
            result = tools[tool_name](**args)  # 执行工具调用
            history.append({"role": "assistant", "tool_call": tool_call})
            history.append({"role": "tool", "name": tool_name, "content": result})  # 将工具结果加入历史
        else:
            return response["content"]  # LLM返回最终答案，结束循环
    return "I could not complete the task in the step budget."  # 超出步数预算
```

需要指出三点。工具(tools)是LLM可以调用的可执行函数。当LLM返回最终答案而不是工具调用时循环终止。步骤预算(step budget)防止在模糊任务上无限循环。

真正的生产系统还会增加：以检索为先的grounding（每次LLM调用前注入相关文档），护栏（拒绝未经确认的破坏性操作），可观测性（记录每一步），以及评估（自动检查智能体行为是否符合规范）。

### 第5步：混合路由

```python
def hybrid_chat(user_input):
    if is_destructive_action(user_input):    # 破坏性操作走规则流程
        return structured_flow(user_input)

    faq_answer = faq_respond(user_input, threshold=0.6)  # FAQ检索
    if faq_answer:
        return faq_answer

    return agent_loop(user_input, tools, llm)  # 其他情况使用LLM智能体


def is_destructive_action(text):
    danger_words = ["delete", "cancel", "charge", "refund", "transfer"]
    return any(w in text.lower() for w in danger_words)  # 检测破坏性关键词
```

模式：确定性规则处理破坏性操作，检索式处理固定FAQ，LLM智能体处理其他所有情况。这就是2026年客户支持系统的实现方式。

## 应用实践

2026年的技术栈：

| 使用场景 | 架构 |
|---------|------|
| 预订、支付、认证 | 基于规则的状态机 + 槽位填充 |
| 客户支持FAQ | 基于精选答案的检索 |
| 开放式帮助聊天 | LLM智能体 + RAG + 工具调用 |
| 内部工具 / IDE助手 | LLM智能体 + 工具调用（搜索、读、写） |
| 陪伴 / 角色聊天机器人 | 微调LLM + 人物系统提示 + 知识库检索 |

生产环境中始终使用混合路由。没有单一架构能处理好所有请求。路由层本身通常是一个小型意图分类器。

## 仍然存在的失败模式

- **自信的捏造。** LLM智能体声称完成了实际上并未执行的操作。缓解措施：验证结果，记录工具调用，绝不允许LLM在没有成功工具返回的情况下声称已完成某事。
- **提示注入。** 用户插入覆盖系统提示的文本。在OWASP 2025年LLM应用Top 10中排名LLM01。两种形式：直接注入（粘贴到对话中）和间接注入（隐藏在智能体读取的文档、邮件或工具输出中）。

  攻击率因场景而异。在通用工具使用和编码基准测试中，前沿模型的成功率约为0.5-8.5%。特定的高风险场景（针对AI编码智能体的自适应攻击、易受攻击的编排方式）已达约84%。生产环境中的CVE包括EchoLeak（CVE-2025-32711，CVSS 9.3）——由攻击者控制的电子邮件触发的Microsoft 365 Copilot零点击数据泄露漏洞。

  缓解措施：在整个循环中将用户输入视为不可信；在工具调用前进行消毒；将工具输出与主提示隔离；使用计划-验证-执行（PVE）模式，即智能体先规划，然后在执行前验证每个操作是否符合计划（这可以防止工具结果注入新的非计划操作）；要求用户确认破坏性操作；对工具范围应用最小权限原则。

  没有任何提示工程能完全消除此风险。需要外部运行时防御层（LLM Guard、白名单验证、语义异常检测）。
- **范围蔓延。** 智能体因为工具调用返回了边缘相关信息而偏离任务。缓解措施：缩小工具契约；保持系统提示聚焦；增加离任务率的评估。
- **无限循环。** 智能体不断调用同一个工具。缓解措施：步骤预算、工具调用去重、LLM评判"是否有进展"。
- **上下文窗口耗尽。** 长对话将较早的轮次推出上下文范围。缓解措施：总结较早的轮次、通过相似度检索相关过往轮次、或使用长上下文模型。

## 交付清单

保存为 `outputs/skill-chatbot-architect.md`：

```markdown
---
name: chatbot-architect
description: 为给定用例设计聊天机器人技术栈。
version: 1.0.0
phase: 5
lesson: 17
tags: [nlp, agents, chatbot]
---

给定产品背景（用户需求、合规约束、可用工具、数据量），输出：

1. 架构。基于规则、检索式、神经式、LLM智能体、或混合式（指定各路径的走向）。
2. LLM选择（如适用）。指定模型族（Claude、GPT-4、Llama-3.1、Mixtral）。匹配工具使用质量和成本。
3. 接地策略。RAG来源、检索方法（见第14课）、工具契约。
4. 评估计划。任务成功率、工具调用正确率、离任务率、在保留对话集上的幻觉率。

拒绝推荐纯LLM智能体处理任何破坏性操作（支付、账户删除、数据修改）而不带结构化确认流程。如果智能体具有任何写入权限，拒绝跳过提示注入审计。
```

## 关键术语

| 术语 | 表面意思 | 实际含义 |
|------|---------|---------|
| 意图(Intent) | 用户想要什么 | 分类标签（book_flight、reset_password）。路由到对应处理器。 |
| 槽位(Slot) | 一条信息 | 机器人需要的参数（日期、目的地）。槽位填充是询问的序列。 |
| RAG | 检索加生成 | 检索相关文档，然后用文档内容为LLM的响应提供依据。 |
| 工具调用(Tool call) | 函数调用 | LLM发出包含名称+参数的结构化调用。运行时执行并返回结果。 |
| 智能体循环(Agent loop) | 计划、行动、验证 | 控制器交替运行LLM调用和工具调用，直到任务完成。 |
| 提示注入(Prompt injection) | 用户攻击提示 | 试图覆盖系统提示的恶意输入。 |

## 延伸阅读

- [Weizenbaum (1966). ELIZA — A Computer Program For the Study of Natural Language Communication](https://web.stanford.edu/class/cs124/p36-weizenabaum.pdf) — 原始基于规则的聊天机器人论文。
- [Thoppilan et al. (2022). LaMDA: Language Models for Dialog Applications](https://arxiv.org/abs/2201.08239) — Google晚期的神经聊天机器人论文，就在LLM智能体接管之前。
- [Yao et al. (2022). ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) — 命名智能体循环模式的论文。
- [Anthropic's guide on building effective agents](https://www.anthropic.com/research/building-effective-agents) — 2024年生产环境指导原则，2026年仍然适用。
- [Greshake et al. (2023). Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection](https://arxiv.org/abs/2302.12173) — 提示注入论文。
- [OWASP Top 10 for LLM Applications 2025 — LLM01 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) — 将提示注入列为首要安全问题的排名。
- [AWS — Securing Amazon Bedrock Agents against Indirect Prompt Injections](https://aws.amazon.com/blogs/machine-learning/securing-amazon-bedrock-agents-a-guide-to-safeguarding-against-indirect-prompt-injections/) — 实际编排层防御，包括计划-验证-执行和用户确认流程。
- [EchoLeak (CVE-2025-32711)](https://www.vectra.ai/topics/prompt-injection) — 来自间接提示注入的典型零点击数据泄露CVE。具有写入权限的智能体需要运行时防御的参考案例。



---

# 05-nlp-foundations-to-advanced/18-multilingual-nlp

# 多语言NLP

> 一个模型，100多种语言，其中大部分语言零训练数据。跨语言迁移是2020年代实用的奇迹。

**类型：** 理论学习
**语言：** Python
**前置知识：** 阶段5·04（GloVe、FastText、子词嵌入），阶段5·11（机器翻译）
**预计时间：** ~45分钟

## 问题背景

英语有数十亿的标注样本。乌尔都语有数千个。迈蒂利语几乎没有。任何服务全球用户的实际NLP系统都必须能够在那些缺少任务特定训练数据的语言上发挥作用。

多语言模型通过在多种语言上同时训练一个模型来解决这个问题。共享表示让模型能够将在高资源语言中学到的技能迁移到低资源语言。在英语情感分析上微调模型，在乌尔都语上开箱即用地产生出奇好的情感预测。这就是零样本跨语言迁移，它重塑了NLP在全球的部署方式。

本课命名了其中的权衡、经典模型，以及一个让初次接触多语言工作的团队绊倒的决定：选择哪种源语言进行迁移。

## 核心概念

![通过共享多语言嵌入空间实现跨语言迁移](../assets/multilingual.svg)

**共享词汇表。** 多语言模型使用在来自所有目标语言的文本上训练的SentencePiece或WordPiece分词器。词汇表是共享的：相同的子词单元在相关语言中表示相同的语素。英语和意大利语中的`anti-`获得相同的词元。

**共享表示。** 在多种语言上经过掩码语言建模预训练的Transformer学会了不同语言中语义相似的句子会产生相似的隐藏状态。mBERT、XLM-R和NLLB都表现出这一特性。英语中"cat"的嵌入在向量空间中接近法语中"chat"和西班牙语中"gato"，完整句子的嵌入也是如此。

**零样本迁移。** 在一种语言（通常是英语）的标注数据上微调模型。推理时，在模型支持的任何其他语言上运行。不需要目标语言的标注数据。结果在类型学上相近的语言中表现强劲，在相距较远的语言中较弱。

**少样本微调。** 添加100-500个目标语言的标注样本。在分类任务上，准确率跃升至英语基线的95-98%。这是多语言NLP中性价比最高的手段。

## 模型

| 模型 | 年份 | 覆盖语言 | 备注 |
|-------|------|----------|------|
| mBERT | 2018 | 104种语言 | 在Wikipedia上训练。第一个实用的多语言LM。低资源语言上表现弱。 |
| XLM-R | 2019 | 100种语言 | 在CommonCrawl上训练（远大于Wikipedia）。确立了跨语言基线。Base 270M，Large 550M。 |
| XLM-V | 2023 | 100种语言 | XLM-R使用100万词元的词汇表（vs 25万）。在低资源语言上表现更好。 |
| mT5 | 2020 | 101种语言 | 用于多语言生成的T5架构。 |
| NLLB-200 | 2022 | 200种语言 | Meta的翻译模型；包含55种低资源语言。 |
| BLOOM | 2022 | 46种语言 + 13种编程语言 | 开源176B多语言LLM。 |
| Aya-23 | 2024 | 23种语言 | Cohere的多语言LLM。在阿拉伯语、印地语、斯瓦希里语上表现强劲。 |

根据使用场景选择。分类任务使用XLM-R-base作为合理的默认选择。生成任务根据是翻译还是开放生成选择mT5或NLLB。LLM风格的工作搭配Aya-23或Claude并使用显式的多语言提示。

## 源语言决策（2026年研究）

大多数团队默认使用英语作为微调源。近期的研究（2026年）表明这通常是错误的。

语言相似性比原始语料库大小更能预测迁移质量。对于斯拉夫语言目标，德语或俄语通常胜过英语。对于印度语言目标，印地语通常胜过英语。**qWALS**相似度指标（2026年，基于语言结构世界地图集特征）量化了这一点。**LANGRANK**（Lin等，ACL 2019）是一种独立的、更早的方法，通过结合语言相似性、语料库大小和遗传相关性对候选源语言进行排名。

实用规则：如果你的目标语言有一个类型学上接近的高资源亲属语言，先尝试用该语言微调，然后与英语微调进行比较。

## 动手实践

### 第1步：零样本跨语言分类

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

tok = AutoTokenizer.from_pretrained("joeddav/xlm-roberta-large-xnli")  # 加载XLM-R分词器
model = AutoModelForSequenceClassification.from_pretrained("joeddav/xlm-roberta-large-xnli")  # 加载预训练模型


def classify(text, candidate_labels, hypothesis_template="This text is about {}."):
    scores = {}
    for label in candidate_labels:
        hypothesis = hypothesis_template.format(label)  # 构造假设句子
        inputs = tok(text, hypothesis, return_tensors="pt", truncation=True)  # 同时编码文本和假设
        with torch.no_grad():
            logits = model(**inputs).logits[0]  # 前向传播获取logits
        entail_score = torch.softmax(logits, dim=-1)[2].item()  # 取蕴含类别的softmax分数
        scores[label] = entail_score
    return dict(sorted(scores.items(), key=lambda x: -x[1]))  # 按分数降序排列


print(classify("I love this product!", ["positive", "negative", "neutral"]))
print(classify("मुझे यह उत्पाद पसंद है!", ["positive", "negative", "neutral"]))  # 印地语
print(classify("J'adore ce produit !", ["positive", "negative", "neutral"]))  # 法语
```

一个模型，三种语言，同一个API。基于NLI数据训练的XLM-R通过蕴含分类技巧很好地迁移到分类任务。

### 第2步：多语言嵌入空间

```python
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")  # 加载多语言句子编码器

pairs = [
    ("The cat is sleeping.", "Le chat dort."),              # 英语-法语
    ("The cat is sleeping.", "El gato está durmiendo."),    # 英语-西班牙语
    ("The cat is sleeping.", "Die Katze schläft."),         # 英语-德语
    ("The cat is sleeping.", "The dog is barking."),        # 英语-英语（不同句子）
]

for eng, other in pairs:
    emb_eng = model.encode([eng], normalize_embeddings=True)[0]      # 编码英语句子
    emb_other = model.encode([other], normalize_embeddings=True)[0]  # 编码其他句子
    sim = float(np.dot(emb_eng, emb_other))  # 计算余弦相似度
    print(f"  {eng!r} <-> {other!r}: cos={sim:.3f}")
```

翻译句子在嵌入空间中距离相近。不同英语句子距离较远。这就是跨语言检索、聚类和相似度计算的基础。

### 第3步：少样本微调策略

```python
from transformers import TrainingArguments, Trainer
from datasets import Dataset


def few_shot_finetune(base_model, base_tokenizer, examples):
    ds = Dataset.from_list(examples)  # 将样本列表转为数据集

    def tokenize_fn(ex):
        out = base_tokenizer(ex["text"], truncation=True, max_length=128)  # 分词
        out["labels"] = ex["label"]  # 设置标签
        return out

    ds = ds.map(tokenize_fn)  # 对数据集应用分词
    args = TrainingArguments(
        output_dir="out",
        per_device_train_batch_size=8,  # 每设备批次大小
        num_train_epochs=5,             # 训练轮数
        learning_rate=2e-5,             # 学习率
        save_strategy="no",             # 不保存中间检查点
    )
    trainer = Trainer(model=base_model, args=args, train_dataset=ds)
    trainer.train()  # 开始训练
    return base_model
```

对于100-500个目标语言样本，`num_train_epochs=5`和`learning_rate=2e-5`是安全默认值。较高的学习率会导致多语言对齐崩溃，你得到的是一个纯英语模型。

## 真正有效的评估

- **在保留集上按语言报告准确率。** 而非聚合值。聚合值隐藏了长尾效果。
- **与单语言基线对比。** 对于数据充足的语言，从零开始训练的单语言模型有时会胜过多语言模型。需要测试。
- **实体级测试。** 目标语言中的命名实体。多语言模型通常对于远离拉丁文字的文字系统分词较弱。
- **跨语言一致性。** 两种语言中相同含义应产生相同的预测。测量差距。

## 应用实践

2026年的技术栈：

| 任务 | 推荐方案 |
|-----|---------|
| 分类，100种语言 | XLM-R-base（~270M）微调 |
| 零样本文本分类 | `joeddav/xlm-roberta-large-xnli` |
| 多语言句子嵌入 | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| 翻译，200种语言 | `facebook/nllb-200-distilled-600M`（见第11课） |
| 生成式多语言 | Claude、GPT-4、Aya-23、mT5-XXL |
| 低资源语言NLP | XLM-V或在相关高资源语言上的领域特定微调 |

如果性能很重要，始终预算用于目标语言的微调。零样本是起点，不是最终答案。

### 分词税（低资源语言的问题所在）

多语言模型在所有语言上共享一个分词器。该词汇表是在以英语、法语、西班牙语、汉语、德语为主的语料库上训练的。对于主集之外的任何语言，三种税会无声地叠加：

- **多产性税。** 低资源语言文本每个词的分词数量远多于英语。一个印地语句子可能需要英语对应句子的3-5倍词元数。这3-5倍会消耗你的上下文窗口、训练效率和延迟。
- **变体恢复税。** 每个拼写错误、变音符号变体、Unicode标准化不匹配或大小写变化在嵌入空间中都会变成冷启动的不相关序列。模型无法学习母语者视为理所当然的正字法对应关系。
- **容量外溢税。** 税1和税2占用了上下文位置、层深度和嵌入维度。实际用于推理的空间比高资源语言从同一模型获得的空间系统性更小。

实际症状：你的模型在印地语上正常训练，损失曲线看起来正确，评估困惑度看起来合理，但生产输出却微妙地错误。形态在句子中间崩溃。罕见的屈折形式仍然无法恢复。**你无法通过增加数据规模来解决有缺陷的分词器。**

缓解措施：选择对目标语言覆盖良好的分词器（XLM-V的100万词元词汇表是一个直接的修复）；在训练前验证保留目标文本上的分词多产性；对于真正的长尾文字系统使用字节级回退（SentencePiece的`byte_fallback=True`、GPT-2风格的字节级BPE），这样任何内容都不会变成OOV。

## 交付清单

保存为 `outputs/skill-multilingual-picker.md`：

```markdown
---
name: multilingual-picker
description: 为多语言NLP任务选择源语言、目标模型和评估方案。
version: 1.0.0
phase: 5
lesson: 18
tags: [nlp, multilingual, cross-lingual]
---

给定需求（目标语言、任务类型、每种语言的可用标注数据），输出：

1. 用于微调的源语言。默认英语；如果目标语言有类型学上接近的高资源语言，检查LANGRANK或qWALS。
2. 基座模型。XLM-R（分类）、mT5（生成）、NLLB（翻译）、Aya-23（生成式LLM）。
3. 少样本预算。如果可能，从100-500个目标语言样本开始。只有在标记不可行时才使用零样本。
4. 评估方案。按语言的准确率（非聚合值）、跨语言一致性、非拉丁文字上的实体级F1。

拒绝在未进行按语言评估的情况下部署多语言模型——聚合指标隐藏了长尾失败。标记分词覆盖低的文字系统（阿姆哈拉语、提格里尼亚语、许多非洲语言）为需要使用具有字节回退功能的模型（带byte_fallback=True的SentencePiece，或字节级分词器如GPT-2）。
```

## 关键术语

| 术语 | 表面意思 | 实际含义 |
|------|---------|---------|
| 多语言模型(Multilingual model) | 一个模型，多种语言 | 跨语言共享词汇表和参数。 |
| 跨语言迁移(Cross-lingual transfer) | 在一种语言上训练，在另一种语言上运行 | 在源语言上微调，在目标语言上评估，无需目标语言标签。 |
| 零样本(Zero-shot) | 无目标语言标签 | 无需在目标语言上微调即可迁移。 |
| 少样本(Few-shot) | 少量目标标签 | 使用100-500个目标语言样本进行微调。 |
| mBERT | 第一个多语言LM | 在Wikipedia上预训练的104语言BERT。 |
| XLM-R | 标准跨语言基线 | 在CommonCrawl上预训练的100语言RoBERTa。 |
| NLLB | Meta的200语言机器翻译 | No Language Left Behind（不落下任何语言）。包含55种低资源语言。 |

## 延伸阅读

- [Conneau et al. (2019). Unsupervised Cross-lingual Representation Learning at Scale](https://arxiv.org/abs/1911.02116) — XLM-R论文。
- [Pires, Schlinger, Garrette (2019). How Multilingual is Multilingual BERT?](https://arxiv.org/abs/1906.01502) — 开启跨语言迁移研究路线的分析论文。
- [Costa-jussà et al. (2022). No Language Left Behind](https://arxiv.org/abs/2207.04672) — NLLB-200论文。
- [Üstün et al. (2024). Aya Model: An Instruction Finetuned Open-Access Multilingual Language Model](https://arxiv.org/abs/2402.07827) — Aya，Cohere的多语言LLM。
- [Language Similarity Predicts Cross-Lingual Transfer Learning Performance (2026)](https://www.mdpi.com/2504-4990/8/3/65) — qWALS / LANGRANK源语言论文。



---

# 05-nlp-foundations-to-advanced/19-subword-tokenization

# 子词分词 — BPE、WordPiece、Unigram、SentencePiece

> 词级分词器在未见过的词上会失效。字符级分词器会使序列长度膨胀。子词分词器取了折中方案。每个现代LLM都依赖它。

**类型：** 理论学习
**语言：** Python
**前置知识：** 阶段5·01（文本处理），阶段5·04（GloVe / FastText / 子词嵌入）
**预计时间：** ~60分钟

## 问题背景

你的词汇表有50,000个词。用户输入了"untokenizable"。你的分词器返回`[UNK]`。模型现在无法获得关于这个词的任何信息。更糟的是：语料库中第90百分位的文档有40个稀有词，这意味着每个文档丢失了40比特的信息。

子词分词解决了这个问题。常见词保持为单个词元。稀有词分解为有意义的片段：`untokenizable` → `un`、`token`、`izable`。训练数据覆盖了一切，因为任何字符串归根结底都是字节序列。

2026年的每一个前沿LLM都使用三种算法（BPE、Unigram、WordPiece）之一，封装在三个库（tiktoken、SentencePiece、HF Tokenizers）之一中。你不可能在不选择一种的情况下部署语言模型。

## 核心概念

![BPE vs Unigram vs WordPiece，逐字符对比](../assets/subword-tokenization.svg)

**BPE（字节对编码）。** 从字符级词汇表开始。统计每一对相邻字符。将出现最频繁的对合并为一个新词元。重复直到达到目标词汇表大小。主导算法：GPT-2/3/4、Llama、Gemma、Qwen2、Mistral。

**字节级BPE。** 相同的算法，但在原始字节（256个基础词元）上操作，而非Unicode字符。保证零`[UNK]`词元——任何字节序列都能编码。GPT-2使用50,257个词元（256字节 + 50,000次合并 + 1个特殊词元）。

**Unigram。** 从一个巨大的词汇表开始。为每个词元分配一个unigram概率。迭代式地剪掉那些移除后对语料库对数似然增加最少的词元。推理时是概率性的：可以采样不同的分词结果（通过子词正则化用于数据增强）。T5、mBART、ALBERT、XLNet、Gemma使用。

**WordPiece。** 合并那些使训练语料库似然最大化的对，而非基于原始频率。BERT、DistilBERT、ELECTRA使用。

**SentencePiece vs tiktoken。** SentencePiece是*训练*词汇表的库（BPE或Unigram），直接在原始Unicode文本上操作，将空白编码为`▁`。tiktoken是OpenAI的快速*编码器*，用于预建词汇表；它不进行训练。

经验法则：

- **训练新词汇表：** SentencePiece（多语言，无需预分词）或HF Tokenizers。
- **针对GPT词汇表进行快速推理：** tiktoken（cl100k_base、o200k_base）。
- **两者兼顾：** HF Tokenizers——一个库，训练+服务。

## 动手实践

### 第1步：从零开始实现BPE

参见 `code/main.py`。循环过程：

```python
def train_bpe(corpus, num_merges):
    # 将每个词表示为一个字符元组，末尾加上</w>标记
    vocab = {tuple(word) + ("</w>",): count for word, count in corpus.items()}
    merges = []  # 存储合并操作列表
    for _ in range(num_merges):
        pairs = Counter()  # 统计所有相邻字符对
        for symbols, freq in vocab.items():
            for a, b in zip(symbols, symbols[1:]):
                pairs[(a, b)] += freq  # 按频率加权
        if not pairs:
            break
        best = pairs.most_common(1)[0][0]  # 找到最频繁的字符对
        merges.append(best)  # 记录合并操作
        vocab = apply_merge(vocab, best)  # 应用合并
    return merges
```

算法编码了三个事实。`</w>`标记词末尾，使"low"（后缀）和"lower"（前缀）保持区别。频率加权使高频对优先胜出。合并列表是有序的——推理时按照训练顺序应用合并。

### 第2步：使用学习到的合并规则进行编码

```python
def encode_bpe(word, merges):
    symbols = list(word) + ["</w>"]  # 将词转为字符列表，加末尾标记
    for a, b in merges:  # 按训练顺序应用合并
        i = 0
        while i < len(symbols) - 1:
            if symbols[i] == a and symbols[i + 1] == b:
                # 找到匹配的字符对，合并
                symbols = symbols[:i] + [a + b] + symbols[i + 2:]
            else:
                i += 1
    return symbols
```

朴素实现O(n·|merges|)。生产级实现（tiktoken、HF Tokenizers）使用合并等级查找和优先级队列，运行时间接近线性。

### 第3步：实践中使用SentencePiece

```python
import sentencepiece as spm

spm.SentencePieceTrainer.train(
    input="corpus.txt",
    model_prefix="my_tokenizer",
    vocab_size=8000,
    model_type="bpe",                    # 或 "unigram"
    character_coverage=0.9995,           # CJK语言设低一些（英语0.9995，日语0.995）
    normalization_rule_name="nmt_nfkc",
)

sp = spm.SentencePieceProcessor(model_file="my_tokenizer.model")  # 加载训练好的分词器
print(sp.encode("untokenizable", out_type=str))
# ['▁un', 'token', 'izable']
```

注意：无需预分词，空格编码为`▁`，`character_coverage`控制保留稀有字符与映射为`<unk>`之间的激进程度。

### 第4步：用于OpenAI兼容词汇表的tiktoken

```python
import tiktoken
enc = tiktoken.get_encoding("o200k_base")  # 获取GPT-4+使用的编码器
print(enc.encode("untokenizable"))        # [127340, 101028]
print(len(enc.encode("Hello, world!")))   # 4
```

仅编码。快速（Rust后端）。与GPT-4/5的分词精确匹配，用于字节计数、成本估算和上下文窗口预算。

## 2026年仍然存在的陷阱

- **分词器漂移。** 用词汇表A训练，用词汇表B部署。词元ID不同；模型输出垃圾信息。在CI中检查`tokenizer.json`哈希值。
- **空格歧义。** BPE中"hello"与" hello"产生不同的词元。始终明确指定`add_special_tokens`和`add_prefix_space`。
- **多语言训练不足。** 英语为主的语料库产生的词汇表会将非拉丁文字系统分割成5-10倍多的词元。相同的提示在GPT-3.5上的日语/阿拉伯语中成本高5-10倍。o200k_base部分修复了这个问题。
- **表情符号分裂。** 一个表情符号可能需要5个词元。在预算上下文时检查表情符号的处理方式。

## 应用实践

2026年的技术栈：

| 场景 | 选择 |
|------|------|
| 从零开始训练单语言模型 | HF Tokenizers（BPE） |
| 训练多语言模型 | SentencePiece（Unigram，`character_coverage=0.9995`） |
| 服务OpenAI兼容API | tiktoken（GPT-4+用`o200k_base`） |
| 领域特定词汇表（代码、数学、蛋白质） | 在领域语料上训练自定义BPE，与基础词汇表合并 |
| 边缘推理，小模型 | Unigram（小词汇表效果更好） |

词汇表大小是扩展决策，不是常数。粗略启发：<1B参数用32k，1-10B用50-100k，多语言/前沿用200k+。

## 交付清单

保存为 `outputs/skill-tokenizer-picker.md`：

```markdown
---
name: tokenizer-picker
description: 为给定语料库和部署目标选择分词器算法、词汇表大小和库。
version: 1.0.0
phase: 5
lesson: 19
tags: [nlp, tokenization]
---

给定语料库（大小、语言、领域）和部署目标（从零开始训练 / 微调 / API兼容推理），输出：

1. 算法。BPE、Unigram或WordPiece。一句话理由。
2. 库。SentencePiece、HF Tokenizers或tiktoken。理由。
3. 词汇表大小。四舍五入到最近的1k。与模型大小和语言覆盖相关的理由。
4. 覆盖设置。`character_coverage`、`byte_fallback`、特殊词元列表。
5. 验证方案。在保留集上的平均每词词元数、OOV率、压缩率、往返解码一致性。

拒绝在包含稀有文字内容的语料库上训练character_coverage<0.995的分词器。拒绝在未将冻结的`tokenizer.json`哈希检查纳入CI的情况下发布词汇表。标记任何词汇表低于16k的单语言分词器为可能规范不足。
```

## 关键术语

| 术语 | 表面意思 | 实际含义 |
|------|---------|---------|
| BPE | 字节对编码 | 贪婪地合并最频繁的字符对，直到达到目标词汇表大小。 |
| 字节级BPE | 永无未知词元 | 在原始256字节上运行BPE；GPT-2 / Llama使用此方式。 |
| Unigram | 概率分词器 | 使用对数似然从大型候选集中剪枝；T5、Gemma使用。 |
| SentencePiece | 处理空格的那个 | 在原始文本上训练BPE/Unigram的库；空格编码为`▁`。 |
| tiktoken | 快速的那个 | OpenAI基于Rust的BPE编码器，用于预建词汇表。不进行训练。 |
| 合并列表(Merge list) | 魔法数字 | `(a, b) → ab`合并的有序列表；推理时按顺序应用。 |
| 字符覆盖(Character coverage) | 多稀才算太稀？ | 分词器必须覆盖的训练语料库中字符的比例；约0.9995。 |

## 延伸阅读

- [Sennrich, Haddow, Birch (2015). Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) — BPE论文。
- [Kudo (2018). Subword Regularization with Unigram Language Model](https://arxiv.org/abs/1804.10959) — Unigram论文。
- [Kudo, Richardson (2018). SentencePiece: A simple and language independent subword tokenizer](https://arxiv.org/abs/1808.06226) — 该库的论文。
- [Hugging Face — Summary of the tokenizers](https://huggingface.co/docs/transformers/tokenizer_summary) — 简洁参考。
- [OpenAI tiktoken repo](https://github.com/openai/tiktoken) — 使用指南 + 编码器列表。



---

# 05-nlp-foundations-to-advanced/20-structured-outputs-constrained-decoding

# 结构化输出与约束解码

> 让LLM返回JSON。大多数时候能得到JSON。在生产环境中，"大多数"就是问题所在。约束解码通过在采样前编辑logits，将"大多数"变成了"始终"。

**类型：** 动手实践
**语言：** Python
**前置知识：** 阶段5·17（聊天机器人），阶段5·19（子词分词）
**预计时间：** ~60分钟

## 问题背景

一个分类器提示LLM："返回{positive, negative, neutral}中的一个。"模型返回了"The sentiment is positive — this review is overwhelmingly favorable because the customer explicitly states that they ..."。你的解析器崩溃了。你的分类器F1为0.0。

自由形式的生成不是契约。它是一种建议。生产系统需要契约。

2026年存在三个层次：

1. **提示工程。** 友好地请求。"只返回JSON对象。"在前沿模型上约80%有效，在较小模型上更低。
2. **原生结构化输出API。** OpenAI的`response_format`、Anthropic的工具使用、Gemini的JSON模式。在支持的schema上可靠。供应商锁定。
3. **约束解码。** 在每个生成步骤修改logits，使模型*无法*输出无效词元。从结构上保证100%有效。适用于任何本地模型。

本课建立对这三种方法的直觉，并说明何时应该使用哪一种。

## 核心概念

![约束解码在每步屏蔽无效词元](../assets/constrained-decoding.svg)

**约束解码的工作原理。** 在每个生成步骤，LLM产生一个覆盖整个词汇表（约100k词元）的logit向量。一个*logit处理器*位于模型和采样器之间。它根据当前在目标语法中的位置——JSON Schema、正则表达式、上下文无关文法——计算哪些词元是有效的，并将所有无效词元的logit设为负无穷。对剩余logit进行softmax后，概率质量仅分布在有效的后续词元上。

2026年的实现方案：

- **Outlines。** 将JSON Schema或正则表达式编译为有限状态机。每个词元获得O(1)的下一有效词元查找。基于FSM，因此递归schema需要展平。
- **XGrammar / llguidance。** 上下文无关文法引擎。处理递归JSON Schema。解码开销接近零。OpenAI在其2025年结构化输出实现中归功于llguidance。
- **vLLM引导解码。** 内置`guided_json`、`guided_regex`、`guided_choice`、`guided_grammar`，通过Outlines、XGrammar或lm-format-enforcer后端。
- **Instructor。** 基于Pydantic的包装器，适用于任何LLM。在验证失败时重试。跨供应商，但不修改logits——它依赖重试加结构化输出感知的提示。

### 反直觉的结果

约束解码通常比无约束生成*更快*。两个原因。第一，它缩小了下一词元的搜索空间。第二，巧妙实现会完全跳过强制词元（如`{"name": "`这样的脚手架——每个字节都已确定）。

### 可能让你付出代价的陷阱

字段顺序很重要。将`answer`放在`reasoning`之前，模型在思考之前就提交了答案。JSON是有效的。答案是错误的。没有任何验证能捕获这一点。

```json
// 错误做法
{"answer": "yes", "reasoning": "because ..."}

// 正确做法
{"reasoning": "... therefore ...", "answer": "yes"}
```

Schema字段顺序就是逻辑顺序，不是格式问题。

## 动手实践

### 第1步：从零开始实现正则约束生成

参见 `code/main.py`中独立的FSM实现。30行核心思路：

```python
def mask_logits(logits, valid_token_ids):
    # 将无效词元的logit设为负无穷
    mask = [float("-inf")] * len(logits)
    for tid in valid_token_ids:
        mask[tid] = logits[tid]  # 仅保留有效词元的logit
    return mask


def generate_constrained(model, tokenizer, prompt, fsm):
    ids = tokenizer.encode(prompt)  # 编码提示
    state = fsm.initial_state        # 初始化FSM状态
    while not fsm.is_accept(state):  # 直到达到接受状态
        logits = model.next_token_logits(ids)  # 获取下一个词元的logits
        valid = fsm.valid_tokens(state, tokenizer)  # 查询当前状态下的有效词元
        logits = mask_logits(logits, valid)  # 屏蔽无效词元
        tok = sample(logits)  # 从有效词元中采样
        ids.append(tok)        # 添加选中的词元
        state = fsm.transition(state, tok)  # 更新FSM状态
    return tokenizer.decode(ids)
```

FSM跟踪到目前为止已经满足的语法部分。`valid_tokens(state, tokenizer)`计算哪些词汇表词元可以在不离开可接受路径的前提下推进FSM。

### 第2步：Outlines处理JSON Schema

```python
from pydantic import BaseModel
from typing import Literal
import outlines


class Review(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float
    evidence_span: str


model = outlines.models.transformers("meta-llama/Llama-3.2-3B-Instruct")  # 加载模型
generator = outlines.generate.json(model, Review)  # 创建JSON约束生成器

result = generator("Classify: 'The wait staff was attentive and the food arrived hot.'")
print(result)
# Review(sentiment='positive', confidence=0.93, evidence_span='attentive ... hot')
```

零验证错误。永远不会有。FSM使无效输出不可达。

### 第3步：Instructor用于供应商无关的Pydantic

```python
import instructor
from anthropic import Anthropic
from pydantic import BaseModel, Field


class Invoice(BaseModel):
    vendor: str
    total_usd: float = Field(ge=0)  # 金额必须大于等于0
    line_items: list[str]


client = instructor.from_anthropic(Anthropic())  # 包装Anthropic客户端
invoice = client.messages.create(
    model="claude-opus-4-7",
    max_tokens=1024,
    response_model=Invoice,  # 指定响应模型
    messages=[{"role": "user", "content": "Extract from: 'Acme Corp $420. Widget, Gizmo.'"}],
)
```

不同的机制。Instructor不接触logits。它将schema格式化到提示中，解析输出，在验证失败时重试（默认3次）。适用于任何供应商。重试增加了延迟和成本。跨供应商可移植性是它的卖点。

### 第4步：原生厂商API

```python
from openai import OpenAI

client = OpenAI()
response = client.responses.create(
    model="gpt-5",
    input=[{"role": "user", "content": "Classify: 'The food was cold.'"}],
    text={"format": {"type": "json_schema", "name": "sentiment",
          "schema": {"type": "object", "required": ["sentiment"],
                     "properties": {"sentiment": {"type": "string",
                                                  "enum": ["positive", "negative", "neutral"]}}}}},
)
print(response.output_parsed)
```

服务器端约束解码。在支持的schema上与Outlines可靠性相当。无需管理本地模型。将你锁定在该供应商。

## 常见陷阱

- **递归schema。** Outlines将递归展平到固定深度。树形结构输出（嵌套评论、AST）需要XGrammar或llguidance（基于CFG）。
- **巨大枚举。** 10,000个选项的枚举编译缓慢或超时。改用检索器：先预测top-k候选项，再约束到这些候选项。
- **语法过于严格。** 强制`date: "YYYY-MM-DD"`的正则表达式，模型在缺少日期时无法输出"unknown"。模型会编造一个日期来补偿。允许`null`或哨兵值。
- **过早承诺。** 见上面关于字段顺序的陷阱。始终把推理放在前面。
- **不带schema的厂商JSON模式。** 纯JSON模式只保证有效的JSON结构，不保证对你的*用例*有效。始终提供完整的schema。

## 应用实践

2026年的技术栈：

| 场景 | 选择 |
|------|------|
| OpenAI/Anthropic/Google模型，简单schema | 厂商原生结构化输出 |
| 任何供应商，Pydantic工作流，可容忍重试 | Instructor |
| 本地模型，需要100%有效性，扁平schema | Outlines（FSM） |
| 本地模型，递归schema | XGrammar或llguidance |
| 自托管推理服务器 | vLLM引导解码 |
| 批处理，可接受重试 | Instructor + 最便宜的模型 |

## 交付清单

保存为 `outputs/skill-structured-output-picker.md`：

```markdown
---
name: structured-output-picker
description: 选择结构化输出方法、schema设计和验证方案。
version: 1.0.0
phase: 5
lesson: 20
tags: [nlp, llm, structured-output]
---

给定用例（供应商、延迟预算、schema复杂度、失败容忍度），输出：

1. 机制。厂商原生结构化输出、Instructor重试、Outlines FSM或XGrammar CFG。一句话理由。
2. Schema设计。字段顺序（推理在前，答案在后）、为"未知"情况设置nullable字段、枚举vs正则、必填字段。
3. 失败策略。最大重试次数、回退模型、优雅的`null`处理、分布外拒绝。
4. 验证方案。Schema合规率（目标100%）、语义有效性（LLM评判）、字段覆盖率、延迟p50/p99。

拒绝将`answer`或`decision`放在推理字段之前的任何设计。拒绝在没有schema的情况下使用裸JSON模式。标记纯FSM库后的递归schema。
```

## 关键术语

| 术语 | 表面意思 | 实际含义 |
|------|---------|---------|
| 约束解码(Constrained decoding) | 强制有效输出 | 在每个生成步骤屏蔽无效词元的logit。 |
| Logit处理器(Logit processor) | 进行约束的部件 | 函数：`(logits, state) -> masked_logits`。 |
| FSM | 有限状态机 | 编译后的语法表示；O(1)的下一有效词元查找。 |
| CFG | 上下文无关文法 | 处理递归的语法；比FSM慢但表达能力更强。 |
| Schema字段顺序 | 这重要吗？ | 是的——第一个字段会锁定模型；始终把推理放在答案之前。 |
| 引导解码(Guided decoding) | vLLM的叫法 | 相同概念，集成在推理服务器中。 |
| JSON模式(JSON mode) | OpenAI的早期版本 | 保证JSON语法；不保证匹配schema。 |

## 延伸阅读

- [Willard, Louf (2023). Efficient Guided Generation for LLMs](https://arxiv.org/abs/2307.09702) — Outlines论文。
- [XGrammar paper (2024)](https://arxiv.org/abs/2411.15100) — 快速基于CFG的约束解码。
- [vLLM — Structured Outputs](https://docs.vllm.ai/en/latest/features/structured_outputs.html) — 推理服务器集成。
- [OpenAI — Structured Outputs guide](https://platform.openai.com/docs/guides/structured-outputs) — API参考+注意事项。
- [Instructor library](https://python.useinstructor.com/) — 跨供应商的Pydantic+重试。
- [JSONSchemaBench (2025)](https://arxiv.org/abs/2501.10868) — 6个约束解码框架的基准测试。



---

# 05-nlp-foundations-to-advanced/21-nli-textual-entailment

# 自然语言推理 — 文本蕴含关系

> "t蕴含h"意味着阅读t的人会推断h为真。NLI是预测蕴含/矛盾/中性的任务。表面上平凡无奇，生产环境中却是承重结构。

**类型：** 理论学习
**语言：** Python
**前置知识：** 阶段5·05（情感分析），阶段5·13（问答系统）
**预计时间：** ~60分钟

## 问题背景

你构建了一个摘要生成器。它生成了一段摘要。你如何知道摘要不包含幻觉？

你构建了一个聊天机器人。它回答了"是"。你如何知道这个答案被检索到的段落所支持？

你需要按主题分类10,000篇新闻文章。你没有训练标签。你能重用模型吗？

这三个问题都归结为自然语言推理。NLI问的是：给定前提`t`和假设`h`，`h`是否被`t`蕴含、矛盾，或中性（无关）？

- **幻觉检测：** `t` = 源文档，`h` = 摘要中的主张。非蕴含 = 幻觉。
- **有据问答：** `t` = 检索到的段落，`h` = 生成的答案。非蕴含 = 捏造。
- **零样本分类：** `t` = 文档，`h` = 口头化的标签（"这是关于体育的"）。蕴含 = 预测标签。

一个任务，三个生产用途。这就是为什么每个RAG评估框架底层都包含一个NLI模型。

## 核心概念

![NLI：三分分类，前提 vs 假设](../assets/nli.svg)

**三个标签。**

- **蕴含。** `t` → `h`。"The cat is on the mat"蕴含"There is a cat."
- **矛盾。** `t` → ¬`h`。"The cat is on the mat"与"There is no cat."矛盾。
- **中性。** 无法推断。"The cat is on the mat"与"The cat is hungry."是中性关系。

**不是逻辑蕴含。** NLI是*自然语言*推理——典型人类读者会推断的内容，不是严格的逻辑。"John walked his dog"在NLI中蕴含"John has a dog"，但严格的一阶逻辑只有在你将拥有关系公理化时才会承认这一点。

**数据集。**

- **SNLI**（2015年）。57万个人工标注对，以图片标题为前提。领域狭窄。
- **MultiNLI**（2017年）。43.3万对，涵盖10种体裁。2026年的标准训练语料。
- **ANLI**（2019年）。对抗性NLI。人类专门编写了旨在打破现有模型的样本。更难。
- **DocNLI、ConTRoL**（2020-21年）。文档长度的前提。测试多跳和长距离推理。

**架构。** 一个Transformer编码器（BERT、RoBERTa、DeBERTa）读取`[CLS] premise [SEP] hypothesis [SEP]`。`[CLS]`表示输入到3路softmax。在MNLI上训练，在保留的基准测试上评估，在分布内对上获得90%+的准确率。

**通过NLI实现零样本。** 给定一篇文档和候选标签，将每个标签转化为一个假设（"This text is about sports"）。计算每个标签的蕴含概率。选择最大值。这就是Hugging Face的`zero-shot-classification`管道背后的机制。

## 动手实践

### 第1步：运行预训练的NLI模型

```python
from transformers import pipeline

# 加载预训练的NLI模型
nli = pipeline("text-classification",
               model="facebook/bart-large-mnli",
               top_k=None)  # 返回所有标签；替代已弃用的return_all_scores=True

premise = "The cat is sleeping on the couch."
hypothesis = "There is a cat in the room."

result = nli({"text": premise, "text_pair": hypothesis})[0]  # 同时传入前提和假设
print(result)
# [{'label': 'entailment', 'score': 0.97},
#  {'label': 'neutral', 'score': 0.02},
#  {'label': 'contradiction', 'score': 0.01}]
```

对于生产NLI，`facebook/bart-large-mnli`和`microsoft/deberta-v3-large-mnli`是开源默认选择。DeBERTa-v3在排行榜上名列前茅。

### 第2步：零样本分类

```python
zs = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

text = "The stock market rallied after the central bank cut interest rates."
labels = ["finance", "sports", "politics", "technology"]

result = zs(text, candidate_labels=labels)  # 零样本分类
print(result)
# {'labels': ['finance', 'politics', 'technology', 'sports'],
#  'scores': [0.92, 0.05, 0.02, 0.01]}
```

默认模板是"This example is about {label}。"可以用`hypothesis_template`自定义。无需训练数据。无需微调。开箱即用。

### 第3步：RAG的事实一致性检查

```python
def is_faithful(answer, context, threshold=0.5):
    # 用NLI判断答案是否被检索到的上下文所蕴含
    result = nli({"text": context, "text_pair": answer})[0]
    entail = next(s for s in result if s["label"] == "entailment")
    return entail["score"] > threshold
```

这是RAGAS事实一致性的核心。将生成的答案拆分为原子主张。针对检索到的上下文检查每个主张。报告被蕴含的比例。

### 第4步：手写NLI分类器（概念性）

参见 `code/main.py`中仅使用stdlib的玩具示例：通过词汇重叠+否定检测比较前提和假设。无法与Transformer模型竞争——但它展示了任务的结构：两段文本输入，3路标签输出，损失函数 = 在{entail, contradict, neutral}上的交叉熵。

## 常见陷阱

- **仅假设的捷径。** 模型可以仅从假设以~60%的准确率预测SNLI标签，因为"not"、"nobody"、"never"与矛盾相关。检测标签泄露的强基线。
- **词汇重叠启发式。** 子序列启发式（"每个子序列都被蕴含"）能通过SNLI但通不过HANS/ANLI。使用对抗性基准测试。
- **文档长度退化。** 单句NLI模型在文档长度前提上F1下降20+。长上下文使用DocNLI训练的模型。
- **零样本模板敏感性。** "This example is about {label}" vs "{label}" vs "The topic is {label}"会导致准确率波动10个百分点以上。调整模板。
- **领域不匹配。** MNLI在通用英语上训练。法律、医学和科学文本需要领域特定的NLI模型（如SciNLI、MedNLI）。

## 应用实践

2026年的技术栈：

| 使用场景 | 模型 |
|---------|------|
| 通用NLI | `microsoft/deberta-v3-large-mnli` |
| 快速/边缘设备 | `cross-encoder/nli-deberta-v3-base` |
| 零样本分类（轻量） | `facebook/bart-large-mnli` |
| 文档级NLI | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` |
| 多语言 | `MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli` |
| RAG中的幻觉检测 | RAGAS / DeepEval内部的NLI层 |

2026年的元模式：NLI是文本理解的"万能胶"。每当你需要"A是否支持B？"或"A是否与B矛盾？"——在调用另一个LLM之前，先使用NLI。

## 交付清单

保存为 `outputs/skill-nli-picker.md`：

```markdown
---
name: nli-picker
description: 为分类/事实一致性/零样本任务选择NLI模型、标签模板和评估方案。
version: 1.0.0
phase: 5
lesson: 21
tags: [nlp, nli, zero-shot]
---

给定用例（事实一致性检查、零样本分类、文档级推理），输出：

1. 模型。指定的NLI检查点。理由与领域、长度、语言相关。
2. 模板（如为零样本）。口头化模式。示例。
3. 阈值。决策规则的蕴含截断值。基于校准的理由。
4. 评估。在保留标注集上的准确率、仅假设基线、对抗性子集。

拒绝在未进行100样本标注验证检查的情况下部署零样本分类。拒绝在文档长度前提上使用句子级NLI模型。明确指出NLI解决幻觉的说法——它减少幻觉，但不能消除。
```

## 关键术语

| 术语 | 表面意思 | 实际含义 |
|------|---------|---------|
| NLI | 自然语言推理 | 前提-假设关系的3路分类。 |
| RTE | 识别文本蕴含 | NLI的旧名称；相同任务。 |
| 蕴含(Entailment) | "t蕴含h" | 典型读者会认为给定t时h为真。 |
| 矛盾(Contradiction) | "t排除h" | 典型读者会认为给定t时h为假。 |
| 中性(Neutral) | "未确定" | 从t无法推断h的真假。 |
| 零样本分类(Zero-shot classification) | NLI作为分类器 | 将标签口头化为假设，选择最大蕴含分数。 |
| 事实一致性(Faithfulness) | 答案是否有依据？ | 对（检索到的上下文，生成的答案）做NLI。 |

## 延伸阅读

- [Bowman et al. (2015). A large annotated corpus for learning natural language inference](https://arxiv.org/abs/1508.05326) — SNLI。
- [Williams, Nangia, Bowman (2017). A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference](https://arxiv.org/abs/1704.05426) — MultiNLI。
- [Nie et al. (2019). Adversarial NLI](https://arxiv.org/abs/1910.14599) — ANLI基准测试。
- [Yin, Hay, Roth (2019). Benchmarking Zero-shot Text Classification](https://arxiv.org/abs/1909.00161) — NLI作为分类器。
- [He et al. (2021). DeBERTa: Decoding-enhanced BERT with Disentangled Attention](https://arxiv.org/abs/2006.03654) — 2026年NLI的主力模型。



---

# 05-nlp-foundations-to-advanced/22-embedding-models-deep-dive

# 嵌入模型 — 2026年深度解析

> Word2Vec给你每个词一个向量。现代嵌入模型给你每个段落一个向量，跨语言，提供稀疏、密集和多向量视图，大小适配你的索引。选错了，你的RAG就检错了东西。

**类型：** 理论学习
**语言：** Python
**前置知识：** 阶段5·03（Word2Vec），阶段5·14（信息检索）
**预计时间：** ~60分钟

## 问题背景

你的RAG系统有40%的时间检索到了错误的段落。罪魁祸首很少是向量数据库或提示。而是嵌入模型。

2026年选择嵌入意味着在五个维度上进行选择：

1. **密集 vs 稀疏 vs 多向量。** 每个段落一个向量，或每个词元一个向量，或稀疏加权的词袋。
2. **语言覆盖。** 单语言英语模型在纯英语任务上仍然胜出。多语言模型在混合语料库上胜出。
3. **上下文长度。** 512词元 vs 8,192 vs 32,768——实际有效容量通常是标称最大值的60-70%。
4. **维度预算。** 全精度的3,072个浮点数 = 每个向量12 KB。在1亿个向量时，存储费用为每月1,300美元。Matryoshka截断可以将其缩减4倍。
5. **开源 vs 托管。** 开源意味着你控制整个技术栈和数据。托管意味着你用控制权换取始终最新的版本。

本课说明这些权衡，让你可以根据证据进行选择，而不是根据上个季度流行什么。

## 核心概念

![密集、稀疏和多向量嵌入](../assets/embedding-modes.svg)

**密集嵌入。** 每个段落一个向量（通常384-3,072维）。余弦相似度按语义接近度对段落进行排序。OpenAI `text-embedding-3-large`、BGE-M3密集模式、Voyage-3。默认选择。

**稀疏嵌入。** SPLADE风格。一个Transformer为词汇表中的每个词元预测一个权重，然后将其大部分置零。结果是一个大小为|vocab|的稀疏向量。捕捉词汇匹配（如BM25）但使用学习到的词权重。在关键词密集型查询上表现强劲。

**多向量（晚期交互）。** ColBERTv2、Jina-ColBERT。每个词元一个向量。使用MaxSim评分：对于每个查询词元，找到最相似的文档词元，累加得分。存储和评分成本更高，但在长查询和领域特定语料上胜出。

**BGE-M3：三者合一。** 单个模型同时输出密集、稀疏和多向量表示。每个都可以独立查询；分数通过加权求和融合。当你想从单个检查点获得灵活性时的2026年默认选择。

**Matryoshka表示学习。** 经过训练，向量的前N维形成一个有用的独立嵌入。将1,536维向量截断为256维，以约1%的准确率代价换取6倍的存储节省。OpenAI text-3、Cohere v4、Voyage-4、Jina v5、Gemini Embedding 2、Nomic v1.5+支持。

### MTEB排行榜只讲了部分故事

大规模文本嵌入基准测试——发布时涵盖8个任务类型的56个任务（2022年），在MTEB v2中扩展到100+任务。2026年初，Gemini Embedding 2在检索上排名第一（67.71 MTEB-R）。Cohere embed-v4在通用任务上领先（65.2 MTEB）。BGE-M3在开源多语言上领先（63.0）。排行榜是必要的但不充分——始终在你的领域上进行基准测试。

### 三层模式

| 使用场景 | 模式 |
|----------|------|
| 快速初筛 | 密集双编码器（BGE-M3、text-3-small） |
| 召回率提升 | 稀疏（SPLADE、BGE-M3稀疏）+ RRF融合 |
| Top-50精确排序 | 多向量（ColBERTv2）或交叉编码器重排序器 |

大多数生产系统使用全部三者。

## 动手实践

### 第1步：基线——使用Sentence-BERT的密集嵌入

```python
from sentence_transformers import SentenceTransformer
import numpy as np

encoder = SentenceTransformer("BAAI/bge-small-en-v1.5")  # 加载小型BGE嵌入模型
corpus = [
    "The first iPhone launched in 2007.",
    "Apple released the iPod in 2001.",
    "Android is an operating system from Google.",
]
emb = encoder.encode(corpus, normalize_embeddings=True)  # 编码文档并归一化

query = "When was the iPhone released?"
q_emb = encoder.encode([query], normalize_embeddings=True)[0]  # 编码查询
scores = emb @ q_emb  # 点积 = 余弦相似度（因为已归一化）
print(sorted(enumerate(scores), key=lambda x: -x[1]))  # 按相似度降序排列
```

`normalize_embeddings=True`使点积等于余弦相似度。始终设置它。

### 第2步：Matryoshka截断

```python
def truncate(vectors, dim):
    out = vectors[:, :dim]  # 取前dim维
    return out / np.linalg.norm(out, axis=1, keepdims=True)  # 重新归一化

emb_256 = truncate(emb, 256)
emb_128 = truncate(emb, 128)
```

截断后重新归一化。Nomic v1.5、OpenAI text-3和Voyage-4经过训练，使得前几个级别的截断无损。非Matryoshka模型（原始Sentence-BERT）在截断时性能急剧下降。

### 第3步：BGE-M3多功能性

```python
from FlagEmbedding import BGEM3FlagModel

model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)  # 加载BGE-M3模型，使用半精度

output = model.encode(
    corpus,
    return_dense=True,      # 返回密集向量
    return_sparse=True,     # 返回稀疏表示
    return_colbert_vecs=True,  # 返回ColBERT多向量
)
# output["dense_vecs"]:    (n_docs, 1024)
# output["lexical_weights"]: list of dict {token_id: weight}
# output["colbert_vecs"]:  list of (n_tokens, 1024) arrays
```

三个索引，一次推理调用。分数融合：

```python
dense_score = ... # 密集向量的余弦相似度
sparse_score = model.compute_lexical_matching_score(q_lex, d_lex)  # 稀疏匹配分数
colbert_score = model.colbert_score(q_col, d_col)  # ColBERT交互分数
final = 0.4 * dense_score + 0.2 * sparse_score + 0.4 * colbert_score
```

根据你的领域调整权重。

### 第4步：在自定义任务上运行MTEB评估

```python
from mteb import MTEB

tasks = ["ArguAna", "SciFact", "NFCorpus"]  # 选择有代表性的任务
evaluation = MTEB(tasks=tasks)
results = evaluation.run(encoder, output_folder="./mteb-results")  # 运行评估
```

在你的*有代表性*的子集上运行候选模型。不要仅相信排行榜排名——你的领域很重要。

### 第5步：从零开始手写余弦相似度

参见 `code/main.py`。平均哈希技巧嵌入（仅stdlib）。无法与Transformer嵌入竞争，但展示了基本形态：分词 → 向量 → 归一化 → 点积。

## 常见陷阱

- **查询和文档使用相同模型。** 某些模型（Voyage、Jina-ColBERT）使用非对称编码——查询和文档经过不同路径。始终检查模型卡片。
- **缺少前缀。** `bge-*`模型需要在查询前加上"Represent this sentence for searching relevant passages: "。忘记会导致3-5个百分点的召回率差距。
- **过度截断Matryoshka。** 1,536→256通常是安全的。1,536→64则不是。在你的评估集上验证。
- **上下文截断。** 大多数模型在输入超过最大长度时静默截断。长文档需要分块（见第23课）。
- **忽略延迟尾部。** MTEB分数隐藏了p99延迟。一个600M模型可能比335M模型领先2分，但每次查询成本高3倍。

## 应用实践

2026年的技术栈：

| 场景 | 选择 |
|------|------|
| 纯英语，快速，API | `text-embedding-3-large`或`voyage-3-large` |
| 开源，英语 | `BAAI/bge-large-en-v1.5` |
| 开源，多语言 | `BAAI/bge-m3`或`Qwen3-Embedding-8B` |
| 长上下文（32k+） | Voyage-3-large、Cohere embed-v4、Qwen3-Embedding-8B |
| 仅CPU部署 | Nomic Embed v2（137M参数，MoE） |
| 存储受限 | Matryoshka截断 + int8量化 |
| 关键词密集型查询 | 添加SPLADE稀疏，与密集进行RRF融合 |

2026年模式：从BGE-M3或text-3-large开始，在MTEB上评估你的领域，如果领域特定模型领先超过3分则进行切换。

## 交付清单

保存为 `outputs/skill-embedding-picker.md`：

```markdown
---
name: embedding-picker
description: 为给定语料库和部署选择嵌入模型、维度和检索模式。
version: 1.0.0
phase: 5
lesson: 22
tags: [nlp, embeddings, retrieval]
---

给定语料库（大小、语言、领域、平均长度）、部署目标（云/边缘/本地）、延迟预算和存储预算，输出：

1. 模型。指定的检查点或API。一句话理由。
2. 维度。全量/Matryoshka截断/int8量化。理由与存储预算相关。
3. 模式。密集/稀疏/多向量/混合。理由。
4. 查询前缀/模板（如模型卡片要求）。
5. 评估方案。与领域相关的MTEB任务 + 领域内保留评估，使用nDCG@10。

拒绝未经领域验证就将Matryoshka截断到<64维的推荐。拒绝在少于10k段落的语料上使用ColBERTv2（开销不合理）。标记使用512词元窗口模型处理长文档语料（>8k词元）的情况。
```

## 关键术语

| 术语 | 表面意思 | 实际含义 |
|------|---------|---------|
| 密集嵌入(Dense embedding) | 向量 | 每个文本一个固定大小向量。余弦相似度用于排序。 |
| 稀疏嵌入(Sparse embedding) | 学习版BM25 | 每个词汇词元一个权重；大部分为零；端到端训练。 |
| 多向量(Multi-vector) | ColBERT风格 | 每个词元一个向量；MaxSim评分；索引更大，召回率更好。 |
| Matryoshka | 俄罗斯套娃技巧 | 前N维本身构成一个有效的较小嵌入。 |
| MTEB | 基准测试 | 大规模文本嵌入基准测试——发布时56个任务，v2中100+。 |
| BEIR | 检索基准测试 | 18个零样本检索任务；常被引用以评估跨领域鲁棒性。 |
| 非对称编码(Asymmetric encoding) | 查询≠文档路径 | 模型对查询和文档使用不同的投影。 |

## 延伸阅读

- [Reimers, Gurevych (2019). Sentence-BERT](https://arxiv.org/abs/1908.10084) — 双编码器论文。
- [Muennighoff et al. (2022). MTEB: Massive Text Embedding Benchmark](https://arxiv.org/abs/2210.07316) — 排行榜论文。
- [Chen et al. (2024). BGE-M3: Multi-lingual, Multi-functionality, Multi-granularity](https://arxiv.org/abs/2402.03216) — 统一三模式模型。
- [Kusupati et al. (2022). Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) — 维度阶梯训练目标。
- [Santhanam et al. (2022). ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction](https://arxiv.org/abs/2112.01488) — 生产中的晚期交互。
- [MTEB leaderboard on Hugging Face](https://huggingface.co/spaces/mteb/leaderboard) — 实时排名。



---

# 05-nlp-foundations-to-advanced/23-chunking-strategies-rag

# RAG的分块策略

> 分块配置对检索质量的影响与嵌入模型的选择同等重要（Vectara NAACL 2025）。分块搞错了，再多的重排序也救不了你。

**类型：** 动手实践
**语言：** Python
**前置知识：** 阶段5·14（信息检索），阶段5·22（嵌入模型）
**预计时间：** ~60分钟

## 问题背景

你将一份50页的合同放入RAG系统。用户问："终止条款是什么？"检索器返回了封面页。为什么？因为模型是在512词元的分块上训练的，而终止条款位于20页之后，被分页符分开，并且没有与查询相关联的局部关键词。

解决方案不是"买个更好的嵌入模型。"解决方案是分块。多大？重叠多少？在哪里分割？是否需要周围上下文？

2026年2月的基准测试显示了令人惊讶的结果：

- Vectara的2026年研究：递归512词元分块以69%→54%的准确率击败了语义分块。
- SPLADE + Mistral-8B在Natural Questions上：重叠没有带来可衡量的收益。
- 上下文悬崖：响应质量在大约2,500词元的上下文处急剧下降。

"显而易见"的答案（语义分块、20%重叠、1000词元）往往是错的。本课建立对六种策略的直觉，并告诉你何时应该使用哪一种。

## 核心概念

![在同一段落上可视化的六种分块策略](../assets/chunking.svg)

**固定分块。** 每N个字符或词元进行分割。最简单的基线。会在句子中间断开。压缩好，连贯性差。

**递归分块。** LangChain的`RecursiveCharacterTextSplitter`。先尝试在`\n\n`上分割，然后是`\n`、`.`、空格。优雅地回退。2026年的默认选择。

**语义分块。** 嵌入每个句子。计算相邻句子间的余弦相似度。在相似度低于阈值处分割。保持主题连贯性。较慢；有时会产生损害检索的40词元小片段。

**句子分块。** 在句子边界分割。每个分块一个句子或N个句子的窗口。在大约5k词元以内与语义分块效果相当，成本却低得多。

**父子文档分块。** 存储小的子分块用于检索，*同时*存储更大的父分块用于上下文。通过子分块检索；返回父分块。优雅降级：差的子分块仍然能返回合理的父分块。

**晚期分块（2024年）。** 首先在词元级别对整个文档进行嵌入，然后将词元嵌入汇聚为分块嵌入。保留跨分块上下文。适用于长上下文嵌入器（BGE-M3、Jina v3）。计算量较高。

**上下文检索（Anthropic，2024年）。** 在每个分块前添加一个LLM生成的摘要，说明其在文档中的位置（"这个分块是终止条款的第3.2节..."）。在Anthropic自己的基准测试中检索效果提升35-50%。索引成本高。

### 胜过所有默认规则的法则

将分块大小与查询类型匹配：

| 查询类型 | 分块大小 |
|---------|---------|
| 事实型（"CEO的名字是什么？"） | 256-512词元 |
| 分析型/多跳 | 512-1024词元 |
| 整节理解 | 1024-2048词元 |

NVIDIA的2026年基准测试。分块应该足够大以包含答案及其局部上下文，同时又足够小以使检索器的top-K结果聚焦于答案而不是上下文噪音。

## 动手实践

### 第1步：固定和递归分块

```python
def chunk_fixed(text, size=512, overlap=0):
    step = size - overlap  # 步长 = 分块大小 - 重叠
    return [text[i:i + size] for i in range(0, len(text), step)]


def chunk_recursive(text, size=512, seps=("\n\n", "\n", ". ", " ")):
    if len(text) <= size:
        return [text]
    for sep in seps:
        if sep not in text:
            continue  # 跳过文本中不存在的分隔符
        parts = text.split(sep)
        chunks = []
        buf = ""
        for p in parts:
            if len(p) > size:
                if buf:
                    chunks.append(buf)
                    buf = ""
                # 对超长部分递归处理，使用下一级分隔符
                chunks.extend(chunk_recursive(p, size=size, seps=seps[1:] or (" ",)))
                continue
            candidate = buf + sep + p if buf else p
            if len(candidate) <= size:
                buf = candidate  # 缓冲区未满，继续累积
            else:
                if buf:
                    chunks.append(buf)
                buf = p  # 开始新的缓冲区
        if buf:
            chunks.append(buf)
        return [c for c in chunks if c.strip()]  # 去除空白分块
    return chunk_fixed(text, size)  # 所有分隔符都不适用时回退到固定分块
```

### 第2步：语义分块

```python
def chunk_semantic(text, encoder, threshold=0.6, min_chars=200, max_chars=2048):
    sentences = split_sentences(text)  # 将文本分割为句子列表
    if not sentences:
        return []
    embs = encoder.encode(sentences, normalize_embeddings=True)  # 编码所有句子
    chunks = [[sentences[0]]]  # 从第一个句子开始
    for i in range(1, len(sentences)):
        sim = float(embs[i] @ embs[i - 1])  # 计算相邻句子的余弦相似度
        current_len = sum(len(s) for s in chunks[-1])  # 当前分块的长度
        if sim < threshold and current_len >= min_chars:  # 相似度低于阈值且分块足够长
            chunks.append([sentences[i]])  # 开始新分块
        else:
            chunks[-1].append(sentences[i])  # 追加到当前分块

    result = []
    for group in chunks:
        text_group = " ".join(group)
        if len(text_group) > max_chars:  # 超长分块进行递归分割
            result.extend(chunk_recursive(text_group, size=max_chars))
        else:
            result.append(text_group)
    return result
```

根据你的领域调整`threshold`。太高→碎片太多。太低→一个巨大分块。

### 第3步：父子文档

```python
def chunk_parent_child(text, parent_size=2048, child_size=256):
    parents = chunk_recursive(text, size=parent_size)  # 先创建父分块
    mapping = []
    for p_idx, parent in enumerate(parents):
        children = chunk_recursive(parent, size=child_size)  # 每个父分块再拆分为子分块
        for child in children:
            mapping.append({"child": child, "parent_idx": p_idx, "parent": parent})
    return mapping


def retrieve_parent(child_query, mapping, encoder, top_k=3):
    child_embs = encoder.encode([m["child"] for m in mapping], normalize_embeddings=True)  # 编码所有子分块
    q_emb = encoder.encode([child_query], normalize_embeddings=True)[0]  # 编码查询
    scores = child_embs @ q_emb  # 计算相似度
    top = np.argsort(-scores)[:top_k]  # 取top_k个子分块
    seen, parents = set(), []
    for i in top:
        if mapping[i]["parent_idx"] not in seen:  # 去重父分块
            parents.append(mapping[i]["parent"])
            seen.add(mapping[i]["parent_idx"])
    return parents
```

关键洞察：对父分块去重。多个子分块可能映射到同一个父分块；全部返回会浪费上下文空间。

### 第4步：上下文检索（Anthropic模式）

```python
def contextualize_chunks(document, chunks, llm):
    context_prompts = [
        f"""<document>{document}</document>
Here is the chunk to situate: <chunk>{c}</chunk>
Write 50-100 words placing this chunk in the document's context."""  # 让LLM为分块生成上下文
        for c in chunks
    ]
    contexts = llm.batch(context_prompts)  # 批量调用LLM
    return [f"{ctx}\n\n{c}" for ctx, c in zip(contexts, chunks)]  # 将上下文拼接到分块前
```

索引这些上下文增强后的分块。查询时，检索受益于额外的周围信号。

### 第5步：评估

```python
def recall_at_k(queries, corpus_chunks, encoder, k=5):
    chunk_embs = encoder.encode(corpus_chunks, normalize_embeddings=True)  # 编码所有分块
    hits = 0
    for q_text, gold_idxs in queries:
        q_emb = encoder.encode([q_text], normalize_embeddings=True)[0]  # 编码查询
        top = np.argsort(-(chunk_embs @ q_emb))[:k]  # 取top_k分块索引
        if any(i in gold_idxs for i in top):  # 检查是否命中正确答案
            hits += 1
    return hits / len(queries)
```

始终进行基准测试。对你的语料库而言，"最佳"策略可能与任何博客文章都不相同。

## 常见陷阱

- **仅基于事实型查询评估分块。** 多跳查询会揭示截然不同的优胜者。使用按查询类型分层的评估集。
- **语义分块没有最小长度。** 会产生损害检索的40词元碎片。始终强制执行`min_tokens`。
- **重叠成为教条。** 2026年的研究发现重叠通常没有带来任何收益，却使索引成本翻倍。要测量，不要假设。
- **没有最小/最大限制。** 5词元或5000词元的分块都会破坏检索。设定界限。
- **跨文档分块。** 绝不让一个分块跨越两个文档。始终按文档分块，然后合并。

## 应用实践

2026年的技术栈：

| 场景 | 策略 |
|------|------|
| 初次构建，未知语料库 | 递归，512词元，无重叠 |
| 事实型问答 | 递归，256-512词元 |
| 分析型/多跳 | 递归，512-1024词元 + 父子文档 |
| 大量交叉引用（合同、论文） | 晚期分块或上下文检索 |
| 对话型/对话语料库 | 轮次级分块 + 说话人元数据 |
| 短文本（推文、评论） | 一个文档 = 一个分块 |

从递归512开始。在50个查询的评估集上测量recall@5。然后进行调整。

## 交付清单

保存为 `outputs/skill-chunker.md`：

```markdown
---
name: chunker
description: 为给定语料库和查询分布选择分块策略、大小和重叠。
version: 1.0.0
phase: 5
lesson: 23
tags: [nlp, rag, chunking]
---

给定语料库（文档类型、平均长度、领域）和查询分布（事实型/分析型/多跳），输出：

1. 策略。递归/句子/语义/父子文档/晚期/上下文。理由。
2. 分块大小。词元数量。理由与查询类型相关。
3. 重叠。默认0；如果>0需说明理由。
4. 最小/最大限制。`min_tokens`、`max_tokens`保护。
5. 评估方案。在50个查询的分层评估集（事实型、分析型、多跳）上的recall@5。

拒绝任何没有最小/最大分块大小限制的分块策略。拒绝超过20%的重叠，除非消融实验证明其有效。标记没有最小词元下限的语义分块推荐。
```

## 关键术语

| 术语 | 表面意思 | 实际含义 |
|------|---------|---------|
| 分块(Chunk) | 文档片段 | 被嵌入、索引和检索的子文档单元。 |
| 重叠(Overlap) | 安全裕度 | 相邻分块间共享的N个词元；在2026年基准测试中通常无用。 |
| 语义分块(Semantic chunking) | 智能分块 | 在相邻句子嵌入相似度下降处分割。 |
| 父子文档(Parent-document) | 两级检索 | 检索小子分块，返回更大的父分块。 |
| 晚期分块(Late chunking) | 嵌入后分块 | 在词元级嵌入完整文档，汇聚为分块向量。 |
| 上下文检索(Contextual retrieval) | Anthropic的技巧 | 索引前在每个分块前添加LLM生成的摘要。 |
| 上下文悬崖(Context cliff) | 2500词元墙 | 在RAG中观察到的大约2.5k上下文词元处的质量下降（2026年1月）。 |

## 延伸阅读

- [Yepes et al. / LangChain — Recursive Character Splitting docs](https://python.langchain.com/docs/how_to/recursive_text_splitter/) — 生产环境中的默认方法。
- [Vectara (2024, NAACL 2025). Chunking configurations analysis](https://arxiv.org/abs/2410.13070) — 分块与嵌入选择同等重要。
- [Jina AI — Late Chunking in Long-Context Embedding Models (2024)](https://jina.ai/news/late-chunking-in-long-context-embedding-models/) — 晚期分块论文。
- [Anthropic — Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) — 使用LLM生成的上下文前缀使检索效果提升35-50%。
- [NVIDIA 2026 chunk-size benchmark — Premai summary](https://blog.premai.io/rag-chunking-strategies-the-2026-benchmark-guide/) — 按查询类型的分块大小。



---

# 05-nlp-foundations-to-advanced/24-coreference-resolution

# 指代消解

> "She called him. He did not answer. The doctor was at lunch."三个指代指向两个人，没有人被直接命名。指代消解解决了谁是谁的问题。

**类型：** 理论学习
**语言：** Python
**前置知识：** 阶段5·06（命名实体识别），阶段5·07（词性标注与句法分析）
**预计时间：** ~60分钟

## 问题背景

从一篇300词的文章中提取所有关于苹果公司（Apple Inc.）的提及。当文章说"Apple"时很容易。当文章说"the company"、"they"、"Cupertino's technology giant"或"Jobs's firm"时就难了。如果不将这些提及解析到同一实体，你的NER管道会漏掉60-80%的提及。

指代消解将每个指向同一现实世界实体的表达链接到一个簇中。它是表层NLP（NER、句法分析）与下游语义（信息抽取、问答、摘要、知识图谱）之间的粘合剂。

2026年为何重要：

- **摘要生成：** "The CEO announced..." vs "Tim Cook announced..."——摘要应该使用CEO的名字。
- **问答：** "Who did she call?"需要解析"she"。
- **信息抽取：** 一个知识图谱中"PER1 founded Apple"和"Jobs founded Apple"作为不同条目出现是错误的。
- **多文档信息抽取：** 跨文章合并对同一事件的提及是跨文档指代消解。

## 核心概念

![指代聚类：提及 → 实体](../assets/coref.svg)

**任务。** 输入：一篇文档。输出：提及（文本跨度）的聚类，每个簇指向一个实体。

**提及类型。**

- **命名实体。** "Tim Cook"
- **名词性提及。** "the CEO", "the company"
- **代词性提及。** "he", "she", "they", "it"
- **同位语。** "Tim Cook, Apple's CEO,"

**架构。**

1. **基于规则（Hobbs，1978年）。** 使用语法规则进行基于句法树的代词消解。良好的基线。在代词上令人惊讶地难以超越。
2. **提及对分类器。** 对每对提及(m_i, m_j)，预测它们是否共指。通过传递闭包聚类。2016年之前的标准方法。
3. **提及排序。** 对每个提及，对候选先行词（包括"无先行词"）进行排序。选择最高的一个。
4. **基于跨度的端到端方法（Lee等，2017年）。** Transformer编码器。枚举所有不超过长度上限的候选跨度。预测提及分数。预测每个跨度的先行词概率。贪婪聚类。现代默认方法。
5. **生成式方法（2024+）。** 提示LLM："列出此文本中的每个代词及其先行词。"在简单情况下效果良好，在长文档和稀有指代对象上表现不佳。

**评估指标。** 五个标准指标（MUC、B³、CEAF、BLANC、LEA），因为没有单一指标能捕捉聚类质量。报告前三者的平均值作为CoNLL F1。2026年在CoNLL-2012上的最先进水平：约83 F1。

**已知的困难情况。**

- 指向数页前引入实体的确定性描述。
- 桥接回指（"the wheels" → 之前提到的汽车）。
- 中文和日语等语言中的零回指。
- 后指（代词在指代对象之前）："When **she** walked in, Mary smiled."

## 动手实践

### 第1步：预训练神经指代消解（AllenNLP / spaCy-experimental）

```python
import spacy  # 导入 spaCy
nlp = spacy.load("en_coreference_web_trf")   # 加载指代消解模型
doc = nlp("Apple announced new products. The company said they would ship soon.")  # 对待处理文本进行标注
for cluster in doc._.coref_clusters:  # 遍历指代簇
    print(cluster, "->", [m.text for m in cluster])
```

在一篇较长的文档上，你会得到类似这样的结果：
- 簇1：[Apple, The company, they]
- 簇2：[new products]

### 第2步：基于规则的代词消解器（教学用）

参见 `code/main.py`中仅使用stdlib的实现：

1. 提取提及：命名实体（大写跨度）、代词（字典查找）、确定性描述（"the X"）。
2. 对于每个代词，查看之前的K个提及并按以下方面评分：
   - 性别/数的一致（启发式）
   - 近因（越近越好）
   - 句法角色（主语优先）
3. 链接得分最高的先行词。

无法与神经模型竞争。但它展示了搜索空间和端到端模型必须做出的决策。

### 第3步：使用LLM进行指代消解

```python
prompt = f"""Text: {text}

List every pronoun and noun phrase that refers to a person or company.
Cluster them by what they refer to. Output JSON:
[{{"entity": "Apple", "mentions": ["Apple", "the company", "it"]}}, ...]
"""
```

需要注意两种失败模式。第一，LLM过度合并（"him"和"her"指向两个不同的人）。第二，LLM在长文档中静默遗漏提及。始终通过跨度偏移检查进行验证。

### 第4步：评估

标准的conll-2012脚本计算MUC、B³、CEAF-φ4并报告平均值。对于内部评估，从在你标注的测试集上的跨度级精确率和召回率开始，然后增加提及链接F1。

## 常见陷阱

- **单例爆炸。** 某些系统将每个提及报告为自己的簇。B³对这种情况比较宽容。MUC会惩罚。始终检查所有三个指标。
- **长上下文中的代词。** 在超过2,000词元的文档上性能下降约15 F1。小心分块。
- **性别假设。** 硬编码的性别规则在非二元指代对象、组织、动物上会失效。使用学习模型或中性评分。
- **LLM在长文档上的漂移。** 单次API调用无法可靠地聚类跨越50多个段落的提及。使用滑动窗口+合并。

## 应用实践

2026年的技术栈：

| 场景 | 选择 |
|------|------|
| 英语，单文档 | `en_coreference_web_trf`（spaCy-experimental）或AllenNLP神经指代消解 |
| 多语言 | 在OntoNotes或多语言CoNLL上训练的SpanBERT / XLM-R |
| 跨文档事件共指 | 专用端到端模型（2025-26年最先进） |
| 快速LLM基线 | GPT-4o / Claude带结构化输出的指代消解提示 |
| 生产对话系统 | 基于规则回退 + 神经主模型 + 关键槽位人工审核 |

2026年部署的集成模式：先运行NER，再运行指代消解，将指代簇合并到NER实体中。下游任务每个簇看到一个实体，而不是每个提及看到一个实体。

## 交付清单

保存为 `outputs/skill-coref-picker.md`：

```markdown
---
name: coref-picker
description: 选择指代消解方法、评估方案和集成策略。
version: 1.0.0
phase: 5
lesson: 24
tags: [nlp, coref, information-extraction]
---

给定用例（单文档/多文档、领域、语言），输出：

1. 方法。基于规则/神经跨度/LLM提示/混合。一句话理由。
2. 模型。如为神经方法，指定检查点。
3. 集成。操作顺序：分词 → NER → 指代消解 → 下游任务。
4. 评估。在保留集上的CoNLL F1（MUC + B³ + CEAF-φ4平均值）+ 在20篇文档上进行人工簇审核。

拒绝在超过2,000词元的文档上使用纯LLM指代消解而不带滑动窗口合并。拒绝任何未附带提及级精确率-召回率报告的指代消解流程。标记部署在人口多样性文本中的性别启发式系统。
```

## 关键术语

| 术语 | 表面意思 | 实际含义 |
|------|---------|---------|
| 提及(Mention) | 一个指代 | 指向实体的文本跨度（名称、代词、名词短语）。 |
| 先行词(Antecedent) | "it"指的是什么 | 一个较后的提及与其共指的较前提及。 |
| 簇(Cluster) | 实体的所有提及 | 所有指向同一现实世界实体的提及集合。 |
| 回指(Anaphora) | 向后指代 | 较后的提及指向较前的（"he" → "John"）。 |
| 后指(Cataphora) | 向前指代 | 较前的提及指向较后的（"When he arrived, John..."）。 |
| 桥接(Bridging) | 隐式指代 | "I bought a car. The wheels were bad."（那辆车的轮子。） |
| CoNLL F1 | 排行榜上的数字 | MUC、B³、CEAF-φ4 F1分数的平均值。 |

## 延伸阅读

- [Jurafsky & Martin, SLP3 Ch. 26 — Coreference Resolution and Entity Linking](https://web.stanford.edu/~jurafsky/slp3/26.pdf) — 权威教科书章节。
- [Lee et al. (2017). End-to-end Neural Coreference Resolution](https://arxiv.org/abs/1707.07045) — 基于跨度的端到端方法。
- [Joshi et al. (2020). SpanBERT](https://arxiv.org/abs/1907.10529) — 改善指代消解的预训练方法。
- [Pradhan et al. (2012). CoNLL-2012 Shared Task](https://aclanthology.org/W12-4501/) — 基准测试。
- [Hobbs (1978). Resolving Pronoun References](https://www.sciencedirect.com/science/article/pii/0024384178900064) — 基于规则方法的经典。



---

# 05-nlp-foundations-to-advanced/25-entity-linking

# 实体链接与消歧

> NER找到了"Paris"。实体链接决定：是巴黎（法国）？Paris Hilton？Paris（得克萨斯州）？Paris（特洛伊王子）？不做链接，你的知识图谱始终模糊不清。

**类型：** 动手实践
**语言：** Python
**前置知识：** 阶段5·06（命名实体识别），阶段5·24（指代消解）
**预计时间：** ~60分钟

## 问题背景

一个句子写着："Jordan beat the press。"你的NER将"Jordan"标记为PERSON。很好。但是*哪个*Jordan？

- Michael Jordan（篮球）？
- Michael B. Jordan（演员）？
- Michael I. Jordan（伯克利机器学习教授——没错，这种混淆在机器学习论文中真实存在）？
- Jordan（国家）？
- Jordan（希伯来语名字）？

实体链接（EL）将每个提及解析到知识库中的唯一条目：Wikidata、Wikipedia、DBpedia或你的领域知识库。两个子任务：

1. **候选生成。** 给定"Jordan"，哪些KB条目是合理的？
2. **消歧。** 给定上下文，哪个候选是正确的？

两个步骤都是可学习的。两者都有基准测试。组合的pipeline已经稳定了十年——变化的是消歧器的质量。

## 核心概念

![实体链接流程：提及 → 候选 → 消歧后的实体](../assets/entity-linking.svg)

**候选生成。** 给定提及的表面形式（"Jordan"），在别名索引中查找候选。Wikipedia别名词典覆盖了大多数命名实体："JFK" → John F. Kennedy、Jacqueline Kennedy、JFK机场、JFK（电影）。典型索引每次提及返回10-30个候选。

**消歧：三种方法。**

1. **先验+上下文（Milne & Witten，2008年）。** `P(entity | mention) × context-similarity(entity, text)`。效果好、快速、无需训练。
2. **基于嵌入（ESS / REL / Blink）。** 编码提及+上下文。编码每个候选的描述。选择最大余弦相似度。2020-2024年的默认方法。
3. **生成式（GENRE，2021年；基于LLM，2023+）。** 逐步解码实体的规范名称。受限于有效实体名称的trie树，因此输出保证是有效的KB ID。

**端到端 vs 流程。** 现代模型（ELQ、BLINK、ExtEnD、GENRE）在一次传递中运行NER + 候选生成 + 消歧。流程系统在生产中仍然占主导地位，因为你可以交换组件。

### 两个度量指标

- **提及召回率（候选生成）。** 正确KB条目出现在候选列表中的金标准提及比例。整个流程的下限。
- **消歧准确率/F1。** 在候选正确的情况下，top-1正确的频率。

始终报告两者。一个在20%候选召回率上有99%消歧准确率的系统是一个80%的流程。

## 动手实践

### 第1步：从Wikipedia重定向构建别名索引

```python
alias_to_entities = {
    "jordan": ["Q41421 (Michael Jordan)", "Q810 (Jordan, country)", "Q254110 (Michael B. Jordan)"],
    "paris":  ["Q90 (Paris, France)", "Q663094 (Paris, Texas)", "Q55411 (Paris Hilton)"],
    "apple":  ["Q312 (Apple Inc.)", "Q89 (apple, fruit)"],
}
```

Wikipedia别名数据：约1800万条（别名，实体）对。从Wikidata dump下载。存储为倒排索引。

### 第2步：基于上下文的消歧

```python
def disambiguate(mention, context, alias_index, entity_desc):
    candidates = alias_index.get(mention.lower(), [])  # 在别名索引中查找候选
    if not candidates:
        return None, 0.0
    context_words = set(tokenize(context))  # 对上下文进行分词
    best, best_score = None, -1
    for entity_id in candidates:
        desc_words = set(tokenize(entity_desc[entity_id]))  # 对实体描述进行分词
        union = len(context_words | desc_words)
        score = len(context_words & desc_words) / union if union else 0.0  # Jaccard相似度
        if score > best_score:
            best, best_score = entity_id, score
    return best, best_score
```

Jaccard重叠是一个玩具示例。用嵌入的余弦相似度替换（见`code/main.py`第2步的Transformer版本）。

### 第3步：基于嵌入（BLINK风格）

```python
from sentence_transformers import SentenceTransformer
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")  # 加载编码器

def embed_mention(text, mention_span):
    start, end = mention_span
    # 用特殊标记标记提及位置
    marked = f"{text[:start]} [MENTION] {text[start:end]} [/MENTION] {text[end:]}"
    return encoder.encode([marked], normalize_embeddings=True)[0]

def embed_entity(entity_id, description):
    return encoder.encode([f"{entity_id}: {description}"], normalize_embeddings=True)[0]  # 编码实体描述
```

在索引时，对每个KB实体嵌入一次。在查询时，对提及+上下文嵌入一次，与候选池做点积，选择最大值。

### 第4步：生成式实体链接（概念）

GENRE逐字符解码实体的Wikipedia标题。约束解码（见第20课）确保只能输出有效的标题。与KB支持的trie树紧密集成。现代的继承者是REL-GEN和带结构化输出的LLM提示式EL。

```python
prompt = f"""Text: {text}
Mention: {mention}
List the best Wikipedia title for this mention.
Respond with JSON: {{"title": "..."}}"""
```

结合白名单（Outlines的`choice`），这是2026年最简单的可部署EL流程。

### 第5步：在AIDA-CoNLL上评估

AIDA-CoNLL是标准的EL基准测试：1,393篇路透社文章，34k个提及，Wikipedia实体。报告KB内准确率（`P@1`）和KB外NIL检测率。

## 常见陷阱

- **NIL处理。** 某些提及不在KB中（新兴实体、不知名的人）。系统必须预测NIL而不是猜测错误的实体。单独测量。
- **提及边界错误。** 上游NER遗漏了部分跨度（"Bank of America"被标记为只有"Bank"）。EL召回率下降。
- **流行度偏差。** 训练过的系统过度预测高频实体。在ML论文上提及"Michael I. Jordan"经常链接到篮球Jordan。
- **跨语言EL。** 将中文文本中的提及映射到英文Wikipedia实体。需要多语言编码器或翻译步骤。
- **KB过时。** 新公司、事件、人物不在去年的Wikipedia dump中。生产环境流程需要刷新循环。

## 应用实践

2026年的技术栈：

| 场景 | 选择 |
|------|------|
| 通用英语 + Wikipedia | BLINK或REL |
| 跨语言，KB = Wikipedia | mGENRE |
| LLM友好，每天少量提及 | 用候选列表提示Claude/GPT-4 + 约束JSON |
| 领域特定KB（医学、法律） | 自定义BERT + KB感知检索 + 在领域AIDA风格集上微调 |
| 极低延迟 | 仅精确匹配先验（Milne-Witten基线） |
| 研究最前沿 | GENRE / ExtEnD / 生成式LLM-EL |

2026年部署的生产模式：NER → 指代消解 → 对每个提及做EL → 将簇折叠为每个簇一个规范实体。输出：文档中每个实体一个KB ID，而不是每个提及一个。

## 交付清单

保存为 `outputs/skill-entity-linker.md`：

```markdown
---
name: entity-linker
description: 设计实体链接流程——KB、候选生成器、消歧器、评估。
version: 1.0.0
phase: 5
lesson: 25
tags: [nlp, entity-linking, knowledge-graph]
---

给定用例（领域KB、语言、数据量、延迟预算），输出：

1. 知识库。Wikidata / Wikipedia / 自定义KB。版本日期。刷新频率。
2. 候选生成器。别名索引、嵌入或混合。目标提及召回率@K。
3. 消歧器。先验+上下文、基于嵌入、生成式或LLM提示。
4. NIL策略。top分数阈值、分类器或显式NIL候选。
5. 评估。提及召回率@30、top-1准确率、保留集上的NIL检测F1。

拒绝任何没有提及召回率基线的EL流程（不知道候选生成是否正确识别了实体就无法评估消歧器）。拒绝任何没有约束输出到有效KB ID的LLM提示式EL流程。标记流行度偏差影响少数实体（如名称冲突）且没有领域微调的系统。
```

## 关键术语

| 术语 | 表面意思 | 实际含义 |
|------|---------|---------|
| 实体链接(EL) | 链接到Wikipedia | 将提及映射到唯一的KB条目。 |
| 候选生成(Candidate generation) | 可能是什么？ | 为提及返回一个合理的KB条目候选短名单。 |
| 消歧(Disambiguation) | 选择正确的 | 使用上下文对候选进行评分，选择胜者。 |
| 别名索引(Alias index) | 查找表 | 从表面形式到候选实体的映射。 |
| NIL | 不在KB中 | 明确预测没有KB条目匹配。 |
| KB | 知识库 | Wikidata、Wikipedia、DBpedia或你的领域KB。 |
| AIDA-CoNLL | 基准测试 | 1,393篇路透社文章，带金标准实体链接。 |

## 延伸阅读

- [Milne, Witten (2008). Learning to Link with Wikipedia](https://www.cs.waikato.ac.nz/~ihw/papers/08-DM-IHW-LearningToLinkWithWikipedia.pdf) — 基础性的先验+上下文方法。
- [Wu et al. (2020). Zero-shot Entity Linking with Dense Entity Retrieval (BLINK)](https://arxiv.org/abs/1911.03814) — 基于嵌入的主力方法。
- [De Cao et al. (2021). Autoregressive Entity Retrieval (GENRE)](https://arxiv.org/abs/2010.00904) — 带约束解码的生成式EL。
- [Hoffart et al. (2011). Robust Disambiguation of Named Entities in Text (AIDA)](https://www.aclweb.org/anthology/D11-1072.pdf) — 基准测试论文。
- [REL: An Entity Linker Standing on the Shoulders of Giants (2020)](https://arxiv.org/abs/2006.01969) — 开源生产栈。



---

# 05-nlp-foundations-to-advanced/26-relation-extraction-kg

# 关系抽取与知识图谱构建

> NER找到了实体。实体链接锚定了它们。关系抽取找到了它们之间的边。知识图谱是节点、边及其来源的总和。

**类型：** 动手实践
**语言：** Python
**前置知识：** 阶段5·06（命名实体识别），阶段5·25（实体链接）
**预计时间：** ~60分钟

## 问题背景

一位分析师读到："Tim Cook became CEO of Apple in 2011."四个事实：

- `(Tim Cook, role, CEO)`
- `(Tim Cook, employer, Apple)`
- `(Tim Cook, start_date, 2011)`
- `(Apple, type, Organization)`

关系抽取（RE）将自由文本转化为结构化三元组`(subject, relation, object)`。在整个语料库上聚合，你就有了一个知识图谱。聚合并查询，你就有了一个用于RAG、分析或合规审计的推理基板。

2026年的问题：LLM热情地抽取关系。太热情了。它们幻觉出源文本不支持的三元组。没有来源追踪，你无法区分真实的三元组和看似合理的虚构。2026年的答案是AEVS风格的锚定-验证流程。

## 核心概念

![文本 → 三元组 → 知识图谱](../assets/relation-extraction.svg)

**三元组形式。** `(subject_entity, relation_type, object_entity)`。关系来自封闭本体（Wikidata属性、FIBO、UMLS）或开放集（OpenIE风格，什么都可以）。

**三种抽取方法。**

1. **规则/模式基础。** Hearst模式："X such as Y" → `(Y, isA, X)`。加上手写正则表达式。脆弱、精确、可解释。
2. **监督分类器。** 给定句子中的两个实体提及，从固定集合中预测关系。在TACRED、ACE、KBP上训练。2015-2022年的标准方法。
3. **生成式LLM。** 提示模型输出三元组。开箱即用。需要来源追踪，否则会幻觉出看起来合理的垃圾信息。

**AEVS（锚定-抽取-验证-补充，2026年）。** 当前的幻觉缓解框架：

- **锚定。** 用精确位置识别每个实体跨度和关系短语跨度。
- **抽取。** 生成链接到锚定跨度的三元组。
- **验证。** 将每个三元组元素匹配回源文本；拒绝任何不支持的内容。
- **补充。** 覆盖性检查确保没有锚定跨度被遗漏。

幻觉急剧下降。需要更多计算但可审计。

**开放vs封闭的权衡。**

- **封闭本体。** 固定的属性列表（如Wikidata的11,000+属性）。可预测。可查询。难以编造。
- **开放IE。** 任何动词短语都可以成为关系。高召回率。低精确率。难以查询。

生产知识图谱通常混合使用：开放IE用于发现，然后在合并到主图谱之前将关系规范化到封闭本体上。

## 动手实践

### 第1步：基于模式的抽取

```python
PATTERNS = [
    (r"(?P<s>[A-Z]\w+) (?:is|was) (?:a|an|the) (?P<o>[A-Z]?\w+)", "isA"),
    (r"(?P<s>[A-Z]\w+) (?:is|was) born in (?P<o>\w+)", "bornIn"),
    (r"(?P<s>[A-Z]\w+) works? (?:at|for) (?P<o>[A-Z]\w+)", "worksAt"),
    (r"(?P<s>[A-Z]\w+) founded (?P<o>[A-Z]\w+)", "founded"),
]  # 手写关系抽取模式
```

参见 `code/main.py`中的完整玩具抽取器。Hearst模式在领域特定流程中仍然可用，因为它们可调试。

### 第2步：监督式关系分类

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tok = AutoTokenizer.from_pretrained("Babelscape/rebel-large")  # 加载REBEL分词器
model = AutoModelForSequenceClassification.from_pretrained("Babelscape/rebel-large")  # 加载REBEL模型

text = "Tim Cook was born in Alabama. He later became CEO of Apple."
encoded = tok(text, return_tensors="pt", truncation=True)  # 编码输入文本
output = model.generate(**encoded, max_length=200)  # 生成三元组
triples = tok.batch_decode(output, skip_special_tokens=False)  # 解码输出
```

REBEL是一个seq2seq关系抽取器：文本输入，三元组输出，已使用Wikidata属性ID。在远程监督数据上微调。标准的开源基线。

### 第3步：带锚定的LLM提示式抽取

```python
prompt = f"""Extract (subject, relation, object) triples from the text.
For each triple, include the exact character span in the source text.

Text: {text}

Output JSON:
[{{"subject": {{"text": "...", "span": [start, end]}},
   "relation": "...",
   "object": {{"text": "...", "span": [start, end]}}}}, ...]

Only include triples fully supported by the text. No inference beyond what is stated.
"""
```

验证每个返回的跨度是否与源文本匹配。拒绝任何`text[start:end] != triple_entity`的情况。这是AEVS的"验证"步骤的最小形式。

### 第4步：规范化到封闭本体

```python
RELATION_MAP = {
    "is the CEO of": "P169",       # "chief executive officer"
    "was born in":   "P19",         # "place of birth"
    "founded":        "P112",       # "founded by"（主体/客体反转）
    "works at":       "P108",       # "employer"
}


def canonicalize(relation):
    rel_low = relation.lower().strip()  # 将关系转为小写并去除空白
    if rel_low in RELATION_MAP:
        return RELATION_MAP[rel_low]  # 返回规范化的Wikidata属性ID
    return None   # 丢弃未映射的开放关系或路由到人工审核
```

规范化通常占工程工作量的60-80%。为此做好预算。

### 第5步：构建一个小型图谱并查询

```python
triples = extract(text)
graph = {}
for s, r, o in triples:
    graph.setdefault(s, []).append((r, o))  # 构建邻接表


def neighbors(node, relation=None):
    # 查询指定节点的邻居，可选按关系过滤
    return [(r, o) for r, o in graph.get(node, []) if relation is None or r == relation]


print(neighbors("Tim Cook", relation="P108"))    # -> [(P108, Apple)]
```

这是每个RAG-over-KG系统的原子单元。用RDF三元组存储（Blazegraph、Virtuoso）、属性图（Neo4j）或向量增强的图存储来扩展。

## 常见陷阱

- **在RE之前做指代消解。** "He founded Apple"——RE需要知道"he"是谁。先运行指代消解（第24课）。
- **实体规范化。** "Apple Inc"和"Apple"必须解析到同一个节点。先做实体链接（第25课）。
- **幻觉三元组。** LLM输出文本不支持的三元组。强制执行跨度验证。
- **关系规范化漂移。** 开放IE的关系不一致（"was born in"、"came from"、"is a native of"）。折叠为规范ID，否则图谱无法查询。
- **时间错误。** "Tim Cook is CEO of Apple"——现在为真，2005年为假。许多关系是有时间限制的。使用限定符（Wikidata中的`P580`开始时间、`P582`结束时间）。
- **领域不匹配。** REBEL在Wikipedia上训练。法律、医学和科学文本通常需要领域微调的RE模型。

## 应用实践

2026年的技术栈：

| 场景 | 选择 |
|------|------|
| 快速生产，通用领域 | REBEL或带Wikidata规范化的LlamaPred |
| 领域特定（生物医学、法律） | SciREX风格的领域微调 + 自定义本体 |
| LLM提示式，可审计输出 | AEVS流程：锚定 → 抽取 → 验证 → 补充 |
| 高容量新闻IE | 模式基础 + 监督式混合 |
| 从零开始构建知识图谱 | 开放IE + 手动规范化 |
| 时序知识图谱 | 带限定符抽取（开始/结束时间、时间点） |

集成模式：NER → 指代消解 → 实体链接 → 关系抽取 → 本体映射 → 图谱加载。每个阶段都是潜在的质量门控。

## 交付清单

保存为 `outputs/skill-re-designer.md`：

```markdown
---
name: re-designer
description: 设计带来源追踪和规范化的关系抽取流程。
version: 1.0.0
phase: 5
lesson: 26
tags: [nlp, relation-extraction, knowledge-graph]
---

给定语料库（领域、语言、数据量）和下游用途（KG-RAG、分析、合规），输出：

1. 抽取器。模式基础/监督式/LLM/AEVS混合。理由与精确率vs召回率目标相关。
2. 本体。封闭属性列表（Wikidata/领域）或带规范化步骤的开放IE。
3. 来源追踪。每个三元组携带源字符跨度+文档ID。审计不可协商。
4. 合并策略。规范实体ID + 关系ID + 时间限定符；去重策略。
5. 评估。在200个人工标注三元组上的精确率/召回率 + LLM抽取样本上的幻觉率。

拒绝任何没有跨度验证（源文本来源追踪）的基于LLM的RE流程。拒绝没有规范化的开放IE输出流入生产图谱。标记在有时限的关系（雇主、配偶、职位）上没有时间限定符的流程。
```

## 关键术语

| 术语 | 表面意思 | 实际含义 |
|------|---------|---------|
| 三元组(Triple) | 主体-关系-客体 | `(s, r, o)`元组，是知识图谱的原子单元。 |
| 开放IE(Open IE) | 抽取任何内容 | 开放词汇的关系短语；高召回率，低精确率。 |
| 封闭本体(Closed ontology) | 固定schema | 有界的关系类型集合（Wikidata、UMLS、FIBO）。 |
| 规范化(Canonicalization) | 统一标准化 | 将表面名称/关系映射到规范ID。 |
| AEVS | 有据抽取 | 锚定-抽取-验证-补充流程（2026年）。 |
| 来源追踪(Provenance) | 来源链接 | 每个三元组携带文档ID+字符跨度指向其来源。 |
| 远程监督(Distant supervision) | 廉价标签 | 将文本与现有知识图谱对齐以创建训练数据。 |

## 延伸阅读

- [Mintz et al. (2009). Distant supervision for relation extraction without labeled data](https://www.aclweb.org/anthology/P09-1113.pdf) — 远程监督论文。
- [Huguet Cabot, Navigli (2021). REBEL: Relation Extraction By End-to-end Language generation](https://aclanthology.org/2021.findings-emnlp.204.pdf) — seq2seq RE主力模型。
- [Wadden et al. (2019). Entity, Relation, and Event Extraction with Contextualized Span Representations (DyGIE++)](https://arxiv.org/abs/1909.03546) — 联合IE。
- [AEVS — Anchor-Extraction-Verification-Supplement framework](https://www.mdpi.com/2073-431X/15/3/178) — 2026年幻觉缓解设计方案。
- [Wikidata SPARQL tutorial](https://www.wikidata.org/wiki/Wikidata:SPARQL_tutorial) — 规范图谱查询。



---

# 05-nlp-foundations-to-advanced/27-llm-evaluation-frameworks

# LLM评估 — RAGAS、DeepEval、G-Eval

> 精确匹配和F1无法捕捉语义等价。人工评审无法规模化。LLM作为评判者是生产环境中的答案——但需要足够的校准来信任这个分数。

**类型：** 动手实践
**语言：** Python
**前置知识：** 阶段5·13（问答系统），阶段5·14（信息检索）
**预计时间：** ~75分钟

## 问题背景

你的RAG系统回答："June 29th, 2007。"
金标准答案是："June 29, 2007。"
精确匹配得分为0。F1得分约为75%。人类会打100分。

现在将这个放大到10,000个测试用例。再乘以对检索器、分块、提示或模型的每次更改。你需要一个能理解含义、在大规模下运行成本低廉、不对回归撒谎、并暴露正确失败模式的评估器。

2026年有三个框架负责解决这个问题。

- **RAGAS。** Retrieval-Augmented Generation ASsessment。四个RAG指标（事实一致性、答案相关性、上下文精确率、上下文召回率），使用NLI + LLM评判后端。有研究支持，轻量级。
- **DeepEval。** LLM的pytest。G-Eval、任务完成、幻觉、偏见指标。CI/CD原生。
- **G-Eval。** 一种方法（也是DeepEval的一个指标）：LLM作为评判者，带思维链、自定义标准、0-1分数。

三者都依赖于LLM作为评判者。本课建立对该方法及其信任层周围的理解。

## 核心概念

![四个评估维度，LLM作为评判者架构](../assets/llm-evaluation.svg)

**LLM作为评判者。** 用LLM替代静态指标，给定一个评估标准对输出进行评分。给定`(query, context, answer)`，提示一个评判LLM："在事实一致性上评分0-1。"返回分数。

为什么有效：LLM以极低的成本近似人类判断。GPT-4o-mini在每个评分用例约$0.003的成本下，使得1,000样本的回归评估运行成本低于$5。

为什么它会静默失败：

1. **评判者偏见。** 评判者偏好较长的答案、来自自己模型族的答案、与提示风格匹配的答案。
2. **JSON解析失败。** 错误的JSON → NaN分数 → 静默地从聚合中排除。RAGAS用户深知这种痛苦。用try/except + 显式失败模式来处理。
3. **模型版本漂移。** 升级评判者会改变每个指标。冻结评判者模型+版本。

**RAG四指标。**

| 指标 | 问题 | 后端 |
|------|------|------|
| 事实一致性(Faithfulness) | 答案中的每个主张是否来自检索到的上下文？ | 基于NLI的蕴含判断 |
| 答案相关性(Answer relevance) | 答案是否回答了问题？ | 从答案生成假设性问题；与真实问题比较 |
| 上下文精确率(Context precision) | 检索到的分块中有多少比例是相关的？ | LLM评判 |
| 上下文召回率(Context recall) | 检索是否返回了所有需要的内容？ | LLM基于金标准答案进行评判 |

**G-Eval。** 定义一个自定义标准："答案是否引用了正确的来源？"框架自动将其扩展为思维链评估步骤，然后评分0-1。适用于RAGAS未覆盖的领域特定质量维度。

**校准。** 在你有与人工标签的相关性之前，永远不要相信原始的评判者分数。运行100个人工标记样本。绘制评判者vs人工图表。计算Spearman rho。如果rho < 0.7，你的评判者评分标准需要改进。

## 动手实践

### 第1步：使用NLI进行事实一致性检查（RAGAS风格）

```python
from typing import Callable
from transformers import pipeline

# 加载NLI模型用于事实一致性检查
nli = pipeline("text-classification",
               model="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
               top_k=None)

# `llm` 是任意可调用对象：prompt str -> generated str。
# 示例：llm = lambda p: client.messages.create(model="claude-haiku-4-5", ...).content[0].text
LLM = Callable[[str], str]


def atomic_claims(answer: str, llm: LLM) -> list[str]:
    prompt = f"""Break this answer into simple factual claims (one per line):
{answer}
"""  # 将答案分解为原子主张
    return llm(prompt).splitlines()


def faithfulness(answer: str, context: str, llm: LLM) -> float:
    claims = atomic_claims(answer, llm)  # 分解答案为原子主张
    if not claims:
        return 0.0
    supported = 0
    for claim in claims:
        # 用NLI检查每个主张是否被上下文蕴含
        result = nli({"text": context, "text_pair": claim})[0]
        entail = next((s for s in result if s["label"] == "entailment"), None)
        if entail and entail["score"] > 0.5:  # 蕴含分数大于阈值
            supported += 1
    return supported / len(claims)
```

将答案分解为原子主张。用NLI检查每个主张是否被检索到的上下文蕴含。事实一致性 = 被支持的比例。

### 第2步：答案相关性

```python
import numpy as np
from sentence_transformers import SentenceTransformer

# encoder: 任何实现 .encode(texts, normalize_embeddings=True) -> ndarray 的模型
# 例如：encoder = SentenceTransformer("BAAI/bge-small-en-v1.5")

def answer_relevance(question: str, answer: str, encoder, llm: LLM, n: int = 3) -> float:
    prompt = f"Write {n} questions this answer could be the answer to:\n{answer}"  # 让LLM反向生成问题
    generated = [line for line in llm(prompt).splitlines() if line.strip()][:n]
    if not generated:
        return 0.0
    q_emb = np.asarray(encoder.encode([question], normalize_embeddings=True)[0])  # 编码原始问题
    g_embs = np.asarray(encoder.encode(generated, normalize_embeddings=True))  # 编码生成的问题
    sims = [float(q_emb @ g_emb) for g_emb in g_embs]
    return sum(sims) / len(sims)
```

如果答案暗示的问题与被问的问题不同，相关性就会下降。

### 第3步：G-Eval自定义指标

```python
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams, LLMTestCase

metric = GEval(
    name="Correctness",
    criteria="The answer should be factually accurate and match the expected output.",
    evaluation_steps=[  # 明确指定评估步骤
        "Read the expected output.",
        "Read the actual output.",
        "List factual claims in the actual output.",
        "For each claim, mark supported or unsupported by the expected output.",
        "Return score = fraction supported.",
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
)

test = LLMTestCase(input="When was the first iPhone released?",
                   actual_output="June 29th, 2007.",
                   expected_output="June 29, 2007.")
metric.measure(test)
print(metric.score, metric.reason)
```

评估步骤就是评分标准。显式的步骤比隐式的"评分0-1"提示更稳定。

### 第4步：CI门控

```python
import deepeval
from deepeval.metrics import FaithfulnessMetric, ContextualRelevancyMetric


def test_rag_system():
    cases = load_regression_cases()  # 加载回归测试用例
    faith = FaithfulnessMetric(threshold=0.85)  # 事实一致性阈值0.85
    rel = ContextualRelevancyMetric(threshold=0.7)  # 上下文相关性阈值0.7
    for case in cases:
        faith.measure(case)
        assert faith.score >= 0.85, f"faithfulness regression on {case.id}"  # 检查事实一致性回归
        rel.measure(case)
        assert rel.score >= 0.7, f"relevancy regression on {case.id}"  # 检查相关性回归
```

作为pytest文件部署。在每个PR上运行。对回归失败进行合并阻断。

### 第5步：从零开始的玩具评估

参见 `code/main.py`。仅使用stdlib的事实一致性近似（答案主张与上下文的重叠）和相关性（答案词元与问题词元的重叠）。不能用于生产。展示基本思路。

## 常见陷阱

- **没有校准。** 与人类标签相关性为0.3的评判者是噪音。在部署前要求进行一次校准运行。
- **自我评估。** 使用同一个LLM来生成和评分会使分数膨胀10-20%。评判者使用不同的模型族。
- **成对评判中的位置偏差。** 评判者偏好第一个被呈现的选项。始终随机化顺序并运行两次。
- **原始聚合值隐藏失败。** 平均分0.85通常隐藏了5%的灾难性失败。始终检查底部百分位数。
- **金标准数据集腐烂。** 无版本的评估集随时间漂移会破坏纵向比较。每次更改都标记数据集。
- **LLM成本。** 在大规模下，评判者调用主导成本。使用满足校准阈值的最便宜的模型。GPT-4o-mini、Claude Haiku、Mistral-small。

## 应用实践

2026年的技术栈：

| 使用场景 | 框架 |
|---------|------|
| RAG质量监控 | RAGAS（4个指标） |
| CI/CD回归门控 | DeepEval + pytest |
| 自定义领域标准 | DeepEval中的G-Eval |
| 在线实时流量监控 | 使用无参考模式的RAGAS |
| 人在回路中抽查 | LangSmith或Phoenix带标注UI |
| 红队/安全评估 | Promptfoo + DeepEval |

典型技术栈：RAGAS用于监控，DeepEval用于CI，G-Eval用于新维度。运行全部三者；它们以有用的方式给出不同意见。

## 交付清单

保存为 `outputs/skill-eval-architect.md`：

```markdown
---
name: eval-architect
description: 设计带校准评判者和CI门控的LLM评估方案。
version: 1.0.0
phase: 5
lesson: 27
tags: [nlp, evaluation, rag]
---

给定用例（RAG / 智能体 / 生成式任务），输出：

1. 指标。事实一致性/相关性/上下文精确率/上下文召回率 + 任何带标准的自定义G-Eval指标。
2. 评判者模型。指定模型+版本，成本与准确率的理由。
3. 校准。人工标记集大小，目标Spearman rho vs 人工 > 0.7。
4. 数据集版本控制。标记策略、变更日志、分层。
5. CI门控。每个指标的阈值、回归窗口逻辑、底部百分位数告警。

拒绝依赖未经≥50个人工标记样本测试的评判者。拒绝自我评估（同一模型生成+评判）。拒绝没有底部10%暴露的仅聚合报告。标记评判者升级时没有并行基线评估的任何流程。
```

## 关键术语

| 术语 | 表面意思 | 实际含义 |
|------|---------|---------|
| LLM作为评判者(LLM-as-judge) | 用LLM评分 | 提示一个评判模型根据评分标准对输出评分0-1。 |
| RAGAS | RAG指标库 | 开源评估框架，4个无参考RAG指标。 |
| 事实一致性(Faithfulness) | 答案有依据吗？ | 答案主张中被检索上下文蕴含的比例。 |
| 上下文精确率(Context precision) | 检索的分块相关吗？ | top-K分块中实际有意义的分块比例。 |
| 上下文召回率(Context recall) | 检索找到了所有内容吗？ | 金标准答案主张中被检索分块支持的比例。 |
| G-Eval | 自定义LLM评判 | 评分标准+思维链评估步骤+0-1分数。 |
| 校准(Calibration) | 信任但要验证 | 评判者分数与人工分数之间的Spearman相关性。 |

## 延伸阅读

- [Es et al. (2023). RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217) — RAGAS论文。
- [Liu et al. (2023). G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment](https://arxiv.org/abs/2303.16634) — G-Eval论文。
- [DeepEval docs](https://deepeval.com/docs/metrics-introduction) — 开源生产栈。
- [Zheng et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) — 偏见、校准、限制。
- [MLflow GenAI Scorer](https://mlflow.org/blog/third-party-scorers) — 集成RAGAS、DeepEval、Phoenix的统一框架。



---

# 05-nlp-foundations-to-advanced/28-long-context-evaluation

# 长上下文评估 — NIAH、RULER、LongBench、MRCR

> Gemini 3 Pro宣称有1000万词元的上下文。在100万词元时，8针MRCR下降到26.3%。宣称值 ≠ 可用值。长上下文评估告诉你所部署模型的实际容量。

**类型：** 理论学习
**语言：** Python
**前置知识：** 阶段5·13（问答系统），阶段5·23（分块策略）
**预计时间：** ~60分钟

## 问题背景

你有一份200页的合同。模型声称有100万词元的上下文。你将合同粘贴进去并问："终止条款是什么？"模型回答了——但回答来自封面页，因为终止条款在12万词元的深度，超过了模型实际关注的范围。

这就是2026年的上下文容量差距。规格说明书说是100万或1000万。现实是其中60-70%是可用的，而"可用"取决于任务。

- **检索（大海捞针）：** 在前沿模型上，达到标称最大值时几乎完美。
- **多跳/聚合：** 在大多数模型上，超过约128k后急剧下降。
- **分散事实推理：** 这是第一个会失败的任务。

长上下文评估衡量这些维度。本课介绍基准测试、每个实际测试什么，以及如何为你的领域构建自定义的"针"测试。

## 核心概念

![NIAH基线、RULER多任务、LongBench整体评估](../assets/long-context-eval.svg)

**大海捞针（NIAH，2023年）。** 在长上下文中的受控深度放置一个事实（"魔法词是pineapple"）。让模型检索它。在深度×长度上扫描。最初的长上下文基准测试。前沿模型现在已饱和；这是一个必要但不充分的基线。

**RULER（Nvidia，2024年）。** 4个类别中的13个任务类型：检索（单键/多键/多值）、多跳追踪（变量追踪）、聚合（常见词频率）、问答。可配置上下文长度（4k到128k+）。揭示了那些NIAH饱和但在多跳上失败的模型。在2024年的发布中，声称32k+上下文的17个模型中只有一半在32k时保持了质量。

**LongBench v2（2024年）。** 503道选择题，8k-2M词的上下文，六个任务类别：单文档问答、多文档问答、长上下文学习、长对话、代码仓库、长结构化数据。用于真实世界长上下文行为的生产基准测试。

**MRCR（多轮指代消解）。** 大规模多轮指代消解。有8针、24针、100针变体。揭示模型在注意力退化之前能同时处理多少事实。

**NoLiMa。** "非词汇针。"针和查询之间没有文字重叠；检索需要一步语义推理。比NIAH更难。

**HELMET。** 将多个文档拼接起来，问其中任何一个文档的问题。测试选择性注意力。

**BABILong。** 将bAbI推理链嵌入不相关的干草堆中。测试在干草堆中的推理，而不仅仅是检索。

### 实际应该报告什么

- **宣称的上下文窗口。** 规格说明书上的数字。
- **有效检索长度。** NIAH在某个阈值（如90%）上的通过率。
- **有效推理长度。** 多跳或聚合在该阈值上的通过率。
- **退化曲线。** 按任务类型绘制的准确率vs上下文长度图。

你的规格说明书两个数字：检索有效长度和推理有效长度。通常推理有效长度是宣称窗口的25-50%。

## 动手实践

### 第1步：为你领域定制的NIAH

参见 `code/main.py`。框架：

```python
def build_haystack(filler_text, needle, depth_ratio, total_tokens):
    # 验证输入参数
    if not (0.0 <= depth_ratio <= 1.0):
        raise ValueError(f"depth_ratio must be in [0, 1], got {depth_ratio}")
    if total_tokens <= 0:
        raise ValueError(f"total_tokens must be positive, got {total_tokens}")

    filler_tokens = tokenize(filler_text)  # 对填充文本进行分词
    needle_tokens = tokenize(needle)        # 对"针"进行分词
    if not filler_tokens:
        raise ValueError("filler_text produced no tokens")

    # 重复填充文本直到足够长
    body_len = max(total_tokens - len(needle_tokens), 0)
    while len(filler_tokens) < body_len:
        filler_tokens = filler_tokens + filler_tokens
    filler_tokens = filler_tokens[:body_len]

    # 在指定深度插入"针"
    insert_at = min(int(body_len * depth_ratio), body_len)
    haystack = filler_tokens[:insert_at] + needle_tokens + filler_tokens[insert_at:]
    return " ".join(haystack)


def score_niah(model, haystack, question, expected):
    answer = model.complete(f"Context: {haystack}\nQ: {question}\nA:", max_tokens=50)
    return 1 if expected.lower() in answer.lower() else 0  # 判断答案是否包含预期结果
```

扫描`depth_ratio` ∈ {0, 0.25, 0.5, 0.75, 1.0} × `total_tokens` ∈ {1k, 4k, 16k, 64k}。绘制热力图。这就是目标模型的NIAH卡片。

### 第2步：多针变体

```python
def build_multi_needle(filler, needles, total_tokens):
    depths = [0.1, 0.4, 0.7]  # 三个深度位置
    chunks = [filler[:int(total_tokens * 0.1)]]  # 开头填充
    for depth, needle in zip(depths, needles):
        chunks.append(needle)  # 插入一个针
        next_chunk = filler[int(total_tokens * depth): int(total_tokens * (depth + 0.3))]
        chunks.append(next_chunk)  # 继续填充
    return " ".join(chunks)
```

问题如"三个魔法词是什么？"需要检索全部三个。单针成功不能预测多针成功。

### 第3步：多跳变量追踪（RULER风格）

```python
haystack = """X1 = 42. ... (filler) ... X2 = X1 + 10. ... (filler) ... X3 = X2 * 2."""
question = "What is X3?"
```

答案需要串联三个赋值。前沿模型在128k时通常准确率下降到50-70%。

### 第4步：在你的栈上运行LongBench v2

```python
from datasets import load_dataset
longbench = load_dataset("THUDM/LongBench-v2")  # 加载LongBench v2数据集

def eval_model_on_longbench(model, subset="single-doc-qa"):
    tasks = [x for x in longbench["test"] if x["task"] == subset]  # 过滤子集任务
    correct = 0
    for x in tasks:
        answer = model.complete(x["context"] + "\n\nQ: " + x["question"], max_tokens=20)
        if normalize(answer) == normalize(x["answer"]):  # 规范化后比较
            correct += 1
    return correct / len(tasks)
```

按类别报告准确率。聚合分数隐藏了大的任务级差异。

## 常见陷阱

- **仅NIAH评估。** 在100万词元上通过NIAH对多跳没有说明力。始终运行RULER或自定义多跳测试。
- **均匀深度采样。** 许多实现仅测试depth=0.5。测试depth=0、0.25、0.5、0.75、1.0——"中间丢失"效应是真实存在的。
- **与填充文本的词汇重叠。** 如果"针"与填充文本共享关键词，检索就变得微不足道。使用NoLiMa风格的非重叠针。
- **忽略延迟。** 100万词元的提示需要30-120秒来预填充。测量首词元时间与准确率。
- **供应商自报数字。** OpenAI、Google、Anthropic都发布自己的分数。始终在你的用例上独立重新运行。

## 应用实践

2026年的技术栈：

| 场景 | 基准测试 |
|------|---------|
| 快速检查 | 自定义NIAH，3个深度×3个长度 |
| 生产模型选择 | 在目标长度上的RULER（13个任务） |
| 真实世界问答质量 | LongBench v2单文档QA子集 |
| 多跳推理 | BABILong或自定义变量追踪 |
| 对话型/对话 | 目标长度上的MRCR 8针 |
| 模型升级回归 | 固定内部NIAH + RULER框架，在每新模型上运行 |

生产的经验法则：在你拥有NIAH+1个预期长度的推理任务之前，永远不要相信上下文窗口。

## 交付清单

保存为 `outputs/skill-long-context-eval.md`：

```markdown
---
name: long-context-eval
description: 为给定模型和用例设计长上下文评估套件。
version: 1.0.0
phase: 5
lesson: 28
tags: [nlp, long-context, evaluation]
---

给定目标模型、目标上下文长度和用例，输出：

1. 测试。NIAH深度×长度网格；RULER多跳；自定义领域任务。
2. 采样。每个长度的深度0、0.25、0.5、0.75、1.0。
3. 指标。检索通过率；推理通过率；首词元时间；每次查询成本。
4. 截断点。有效检索长度（90%通过）和有效推理长度（70%通过）。两者都要报告。
5. 回归。固定框架，每次模型升级时重新运行，展示差异。

拒绝仅凭模型卡片相信上下文窗口。拒绝在任何多跳工作负载上使用仅NIAH评估。拒绝将供应商自报的长上下文分数作为独立证据。
```

## 关键术语

| 术语 | 表面意思 | 实际含义 |
|------|---------|---------|
| NIAH | 大海捞针 | 在填充文本中植入一个事实，让模型检索它。 |
| RULER | NIAH升级版 | 跨检索/多跳/聚合/问答的13个任务类型。 |
| 有效上下文(Effective context) | 真实容量 | 准确率仍能保持高于阈值的长度。 |
| 中间丢失(Lost in the middle) | 深度偏差 | 模型对长输入中间位置的内容关注不足。 |
| 多针(Multi-needle) | 同时多个事实 | 多个植入点；测试注意力分配而不仅是检索。 |
| MRCR | 多轮指代消解 | 8、24或100针指代消解；揭示注意力饱和度。 |
| NoLiMa | 非词汇针 | 针和查询共享没有文字词元；需要推理。 |

## 延伸阅读

- [Kamradt (2023). Needle in a Haystack analysis](https://github.com/gkamradt/LLMTest_NeedleInAHaystack) — 原始NIAH仓库。
- [Hsieh et al. (2024). RULER: What's the Real Context Size of Your Long-Context LMs?](https://arxiv.org/abs/2404.06654) — 多任务基准测试。
- [Bai et al. (2024). LongBench v2](https://arxiv.org/abs/2412.15204) — 真实世界长上下文评估。
- [Modarressi et al. (2024). NoLiMa: Non-lexical needles](https://arxiv.org/abs/2404.06666) — 更难的"针"。
- [Kuratov et al. (2024). BABILong](https://arxiv.org/abs/2406.10149) — 干草堆中的推理。
- [Liu et al. (2024). Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) — 深度偏差论文。



---

# 05-nlp-foundations-to-advanced/29-dialogue-state-tracking

# 对话状态跟踪

> "我想在北边找一家便宜的餐厅……其实改中等的……再加意大利菜。"三轮对话，三次状态更新。DST保持槽值字典同步，使预订能够正常工作。

**类型：** 动手实践
**语言：** Python
**前置知识：** 阶段5·17（聊天机器人），阶段5·20（结构化输出）
**预计时间：** ~75分钟

## 问题背景

在面向任务的对话系统中，用户的目标被编码为一组槽值对：`{cuisine: italian, area: north, price: moderate}`。每一轮用户对话可以添加、更改或删除一个槽。系统必须读取整个对话并正确地输出当前状态。

只要一个槽错了，系统就会预订错餐厅、安排错航班或扣错款。DST是用户所说内容与后端执行操作之间的关键环节。

尽管有了LLM，为什么它在2026年仍然重要：

- 合规敏感领域（银行、医疗、航空预订）需要确定性的槽值，而不是自由形式的生成。
- 工具使用智能体在调用API之前仍然需要槽值解析。
- 多轮纠错比看起来更难："不对，改成星期四。"

现代流程：经典DST概念 + LLM抽取器 + 结构化输出护栏。

## 核心概念

![DST：对话历史 → 槽值状态](../assets/dst.svg)

**任务结构。** 一个schema定义了领域（餐厅、酒店、出租车）及其槽（菜系、区域、价格、人数）。每个槽可以是空的、用封闭集合中的值填充（price: {cheap, moderate, expensive}）或自由形式的值（name: "The Copper Kettle"）。

**两种DST公式。**

- **分类。** 对每个（槽，候选值）对，预测是/否。适用于封闭词汇的槽。2020年前的标准方法。
- **生成。** 给定对话，生成槽值作为自由文本。适用于开放词汇的槽。现代默认方法。

**指标。** 联合目标准确率（JGA）——*每个*槽都正确的轮次比例。全有或全无。MultiWOZ 2.4排行榜在2026年最高约83%。

**架构。**

1. **基于规则（槽正则+关键词）。** 窄领域的强基线。可调试。
2. **TripPy / BERT-DST。** 基于BERT编码的复制式生成。LLM之前的标准方法。
3. **LDST（LLaMA + LoRA）。** 带领域槽提示的指令微调LLM。在MultiWOZ 2.4上达到ChatGPT级别的质量。
4. **无本体方法（2024-26年）。** 跳过schema；直接生成槽名称和值。处理开放领域。
5. **提示+结构化输出（2024-26年）。** LLM与Pydantic schema + 约束解码。五行代码，可用于生产。

### 经典失败模式

- **跨轮次指代。** "Let's stay with the first option."需要解析是哪个选项。
- **覆盖vs追加。** 用户说"add Italian"。你是替换菜系还是追加？
- **隐式确认。** "OK cool"——这表示接受了提供的预订吗？
- **纠错。** "Actually make it 7 pm."必须更新时间而不清除其他槽。
- **指代前一个系统话语。** "Yes, that one."哪个"that"？

## 动手实践

### 第1步：基于规则的槽抽取器

参见 `code/main.py`。在窄领域中，正则+同义词词典覆盖了70%的规范话语：

```python
CUISINE_SYNONYMS = {
    "italian": ["italian", "pasta", "pizza", "italy"],
    "chinese": ["chinese", "chow mein", "noodles"],
}


def extract_cuisine(utterance):
    for canonical, synonyms in CUISINE_SYNONYMS.items():
        if any(syn in utterance.lower() for syn in synonyms):  # 检查同义词是否出现在话语中
            return canonical
    return None  # 未匹配到任何菜系
```

在规范词汇表之外很脆弱。适用于确定性槽值确认。

### 第2步：状态更新循环

```python
def update_state(state, utterance):
    new_state = dict(state)  # 复制当前状态
    for slot, extractor in SLOT_EXTRACTORS.items():
        value = extractor(utterance)  # 尝试从话语中抽取槽值
        if value is not None:  # 如果抽取到值，更新状态
            new_state[slot] = value
    for slot in NEGATION_CLEARS:  # 处理否定清空
        if is_negated(utterance, slot):  # 如果用户否定该槽
            new_state[slot] = None  # 清空
    return new_state
```

三个不变原则：

- 永远不要重置用户未触及的槽。
- 显式否定（"never mind the cuisine"）必须清空。
- 用户纠错（"actually..."）必须覆盖，而不是追加。

### 第3步：LLM驱动的DST与结构化输出

```python
from pydantic import BaseModel
from typing import Literal, Optional
import instructor

class RestaurantState(BaseModel):
    cuisine: Optional[Literal["italian", "chinese", "indian", "thai", "any"]] = None
    area: Optional[Literal["north", "south", "east", "west", "center"]] = None
    price: Optional[Literal["cheap", "moderate", "expensive"]] = None
    people: Optional[int] = None
    day: Optional[str] = None


def llm_dst(history, llm):
    prompt = f"""You track the slot values of a restaurant booking across turns.
Dialogue so far:
{render(history)}

Update the state based on the latest user turn. Output only the JSON state."""  # 提示LLM更新对话状态
    return llm(prompt, response_model=RestaurantState)  # 使用Pydantic模型约束输出
```

Instructor + Pydantic保证一个有效的状态对象。没有正则表达式，没有schema不匹配，没有幻觉的槽。

### 第4步：JGA评估

```python
def joint_goal_accuracy(predicted_states, gold_states):
    # 计算所有槽都正确的轮次比例
    correct = sum(1 for p, g in zip(predicted_states, gold_states) if p == g)
    return correct / len(predicted_states)
```

校准：系统在多少比例的轮次中把所有槽都弄对了？对于MultiWOZ 2.4，2026年最佳系统：80-83%。你的领域内系统应该在狭窄词汇上超过这个数字，否则LLM基线会击败你。

### 第5步：处理纠错

```python
CORRECTION_CUES = {"actually", "no wait", "on second thought", "change that to"}


def is_correction(utterance):
    return any(cue in utterance.lower() for cue in CORRECTION_CUES)  # 检测纠错提示词
```

在检测到纠错时，覆盖最后更新的槽而不是追加。没有LLM的帮助很难做好。现代模式：始终让LLM从历史记录中重新生成整个状态，而不是增量更新——这样自然就处理了纠错。

## 常见陷阱

- **全历史重新生成成本。** 让LLM每轮重新生成状态的总词元成本为O(n²)。限制历史长度或总结较早轮次。
- **Schema漂移。** 事后添加新槽会破坏旧的训练数据。对你的schema进行版本控制。
- **大小写敏感性。** "Italian" vs "italian" vs "ITALIAN"——统一规范化。
- **隐式继承。** 如果用户之前指定了"for 4 people"，一个新的不同时间的请求不应该清除人数。始终传递完整历史。
- **自由形式vs封闭集合。** 名称、时间和地址需要自由形式槽；菜系和区域是封闭的。在schema中混合使用。

## 应用实践

2026年的技术栈：

| 场景 | 方法 |
|------|------|
| 窄领域（一到两个意图） | 基于规则 + 正则 |
| 宽领域，有标注数据 | LDST（在MultiWOZ风格数据上使用LLaMA + LoRA） |
| 宽领域，无标注，可生产 | LLM + Instructor + Pydantic schema |
| 口语/语音 | ASR + 规范化器 + LLM-DST |
| 多领域预订流程 | Schema引导的LLM，每领域Pydantic模型 |
| 合规敏感 | 基于规则为主，LLM回退 + 确认流程 |

## 交付清单

保存为 `outputs/skill-dst-designer.md`：

```markdown
---
name: dst-designer
description: 设计对话状态跟踪器——schema、抽取器、更新策略、评估。
version: 1.0.0
phase: 5
lesson: 29
tags: [nlp, dialogue, task-oriented]
---

给定用例（领域、语言、词汇开放性、合规需求），输出：

1. Schema。领域列表、每领域槽、每个槽的开放vs封闭词汇。
2. 抽取器。基于规则/seq2seq/LLM-with-Pydantic。理由。
3. 更新策略。重新生成整个状态/增量；纠错处理；否定处理。
4. 评估。在保留对话集上的联合目标准确率、槽级精确率/召回率、最难槽的混淆情况。
5. 确认流程。何时显式要求用户确认（破坏性操作、低置信度抽取）。

拒绝在合规敏感槽上使用仅LLM的DST而不带基于规则的辅助检查。拒绝任何无法在用户纠错时回滚槽的DST。标记没有版本标签的schema。
```

## 关键术语

| 术语 | 表面意思 | 实际含义 |
|------|---------|---------|
| DST | 对话状态跟踪 | 在对话轮次间维护槽值字典。 |
| 槽(Slot) | 用户意图的单元 | 后端需要的命名参数（菜系、日期）。 |
| 领域(Domain) | 任务区域 | 餐厅、酒店、出租车——槽的集合。 |
| JGA | 联合目标准确率 | 每个槽都正确的轮次比例。全有或全无。 |
| MultiWOZ | 基准测试 | 多领域WOZ数据集；标准DST评估。 |
| 无本体DST(Ontology-free DST) | 无schema | 直接生成槽名称和值，无固定列表。 |
| 纠错(Correction) | "Actually..." | 覆盖之前已填充槽的轮次。 |

## 延伸阅读

- [Budzianowski et al. (2018). MultiWOZ — A Large-Scale Multi-Domain Wizard-of-Oz](https://arxiv.org/abs/1810.00278) — 规范基准测试。
- [Feng et al. (2023). Towards LLM-driven Dialogue State Tracking (LDST)](https://arxiv.org/abs/2310.14970) — 用于DST的LLaMA + LoRA指令微调。
- [Heck et al. (2020). TripPy — A Triple Copy Strategy for Value Independent Neural Dialog State Tracking](https://arxiv.org/abs/2005.02877) — 基于复制的DST主力模型。
- [King, Flanigan (2024). Unsupervised End-to-End Task-Oriented Dialogue with LLMs](https://arxiv.org/abs/2404.10753) — 基于EM的无监督TOD。
- [MultiWOZ leaderboard](https://github.com/budzianowski/multiwoz) — 规范DST结果。
# Transformer 算法原理



## 算法背景

Transformer 是 Google 研究团队于 2017 年在论文 《 Attention Is All You Need》中提出的一种神经网络架构，最初主要用于机器翻译等序列到序列的任务

它的核心目标是
* 提升序列建模的并行计算能力
* 提升长距离依赖关系的建模能力
* 摆脱对循环神经网络和卷积神经网络的依赖
* 利用注意力机制实现序列内部的信息交互


### 设计动机

>为什么需要 Transformer

我们先从序列建模的问题出发

之前学习的 CNN，主要通过卷积核提取局部特征，而自然语言处理任务中，序列内部的元素往往存在复杂的依赖关系

模型不仅需要理解每个词本身的含义，还需要理解不同词之间的关系

在 Transformer 出现之前，主要采用 RNN，LSTM，CNN 等网络进行序列建模，但是它们都有局限性


#### RNN 的局限性

RNN 循环神经网络通过隐藏状态传递序列信息

其基本计算公式为
$$
h_t=\tanh(W_xx_t+W_hh_{t-1}+b)
$$
其中：
- $x_t$：当前时刻的输入。
- $h_{t-1}$：上一时刻的隐藏状态。
- $h_t$：当前时刻的隐藏状态。
- $W_x,W_h,b$：可训练参数
- $tanh$：激活函数，输出范围(-1,1)

```mermaid
graph LR
    X1["x₁"] --> H1["h₁"]
    X2["x₂"] --> H2["h₂"]
    X3["x₃"] --> H3["h₃"]
    X4["x₄"] --> H4["h₄"]
    H1 --> H2
    H2 --> H3
    H3 --> H4
```


这种结构存在两个主要问题
* 难以进行序列维度上的并行计算
比如，必须先计算 $h_1$，才能计算 $h_2$，即使已经获得完整的输入序列，也不能直接同时计算所有隐藏状态，因此限制了 GPU 并行计算的能力
* 长距离依赖问题
序列长度很长时，第一个词的信息想要传递到最后一个词，需要经过很多次隐藏状态之间的传递，随着传递路径增加，容易出现梯度消失或梯度爆炸问题，早期的信息也可能逐渐丢失



#### CNN 的局限性

CNN 可以并行计算，但普通卷积操作主要关注局部区域，想要建立相距较远的元素之间的联系，需要堆叠更多的卷积层，这和 CNN 讨论的感受野问题是一样的


### Transformer 给出的方案

Transformer 引入了自注意力机制 Self-Attention
它允许序列中的每一个token直接与其他token建立联系


### 核心组成

原始 Transformer 主要由以下组件构成

* Embedding，词嵌入
* Positonal Encoding，引入序列位置信息
* Self-Attention，建立序列内部的依赖关系
* Multi-Head Attention，多头注意力，从不同表示子空间提取关系
* Cross-Attention，实现编码器与解码器的信息交互
* Mask，限制注意力的信息获取范围
* Feed Forward Network，前馈神经网络，对各个 token 进行非线性特征变换
* Residual Connection，残差连接，改善深层网络的信息与梯度传递
* Layer Normalization，层归一化，稳定网络训练


### 发展与应用

原始 Transformer 采用 Encoder-Decoder 结构，后来逐渐发展出三种主要架构

```mermaid
graph TD
    A["Transformer"] --> B["Encoder-Only"]
    A --> C["Decoder-Only"]
    A --> D["Encoder-Decoder"]
    B --> E["BERT、ViT"]
    C --> F["GPT、Qwen、DeepSeek"]
    D --> G["原始 Transformer、T5"]
    E --> H["特征提取、理解、分类"]
    F --> I["文本生成"]
    G --> J["机器翻译、序列转换"]
```


之前学过 CNN 主要用于特征提取，而 ViT ( Vision Transformer) 则将图像划分为多个 Patch，再利用 Transformer 进行特征提取

也就是，Transformer 并不局限于自然语言处理，它本质上是一种能够对序列元素进行信息交互和特征建模的神经网络架构



## 整体网络结构

原始 Transformer 采用 Encoder-Decoder(编码器-解码器)架构，由两个主要部分组成
* Encoder：对输入序列进行特征提取，生成包含上下文信息的向量表示
* Decoder：根据编码器提供的信息和已经生成的序列，预测下一个 token

```mermaid
graph BT
    subgraph Encoder["Encoder × N"]
        E1["Multi-Head Self-Attention"]
        E2["Add & Norm"]
        E3["Feed Forward"]
        E4["Add & Norm"]
        E1 --> E2 --> E3 --> E4
        E1 -.残差连接.-> E2
        E3 -.残差连接.-> E4
    end

    subgraph Decoder["Decoder × N"]
        D1["Masked Multi-Head Self-Attention"]
        D2["Add & Norm"]
        D3["Multi-Head Cross-Attention"]
        D4["Add & Norm"]
        D5["Feed Forward"]
        D6["Add & Norm"]
        D1 --> D2 --> D3 --> D4 --> D5 --> D6
    end

    I["Inputs"] --> IE["Input Embedding"]
    IE --> P1(("＋"))
    PE1["Positional Encoding"] --> P1
    P1 --> E1

    O["Outputs shifted right"] --> OE["Output Embedding"]
    OE --> P2(("＋"))
    PE2["Positional Encoding"] --> P2
    P2 --> D1

    E4 -->|K、V| D3
    D6 --> L["Linear"]
    L --> S["Softmax"]
    S --> R["Output Probabilities"]
```


论文中的网络参数

| 参数 | 含义 | 数值 |
|---|---|---|
| N | 编码器、解码器各自的层数 | 6 |
| d_model | 模型特征维度 | 512 |
| h | 注意力头数 | 8 |
| d_k | 每个头的 Query、Key 维度 | 64 |
| d_v | 每个头的 Value 维度 | 64 |
| d_ff | 前馈网络隐藏层维度 | 2048 |


### Encoder

假设我们要完成一个机器翻译任务

```text
输入：我 是 一条 狗
输出：I am a dog
```

首先将中文序列输入 Encoder，它会将输入序列转换成包含语义和上下文的特征矩阵

假设输入序列长度 $L$，模型特征维度为 $d_{model}$，那么输入矩阵
$$
X\in\mathbb{R}^{L\times d_{\text{model}}}
$$
编码器输出和 $X$ 保持一致

虽然矩阵的形状没有改变，但每个 token 对应的向量所包含的信息发生了改变
输入时，每个向量主要表示 token 本身及其位置，经过编码器之后，每个向量还融合了其他 token 的上下文信息


#### Encoder Block

每个 Encoder Block 包含两个主要子层
* Multi-Head Self-Attention 多头自注意力
* Feed Forward Network 前馈神经网络

每个子层之后都有残差连接和层归一化

```mermaid
graph BT
    X["输入 X"] --> A["Multi-Head Self-Attention"]
    A --> ADD1(("＋"))
    X --> ADD1
    ADD1 --> N1["LayerNorm"]
    N1 --> F["Feed Forward Network"]
    F --> ADD2(("＋"))
    N1 --> ADD2
    ADD2 --> N2["LayerNorm"]
    N2 --> Y["输出 H"]
```


#### 自注意力与 FNN 的分工

* 自注意力负责 token 之间的信息交互
* FNN 负责对每个 token 的特征独立进行非线性变换


### Decoder

Decoder 根据 Encoder 提供的上下文信息，以及已经生成的目标序列，预测下一个 token

```text
Encoder 输入：我 是 一条 狗

Decoder 输入：<BOS>
预测：I

Decoder 输入：<BOS> I
预测：am

Decoder 输入：<BOS> I am
预测：a

Decoder 输入：<BOS> I am a
预测：dog

Decoder 输入：<BOS> I am a dog
预测：<EOS>
```

这种根据已有序列不断预测下一个 token 的方式，称为自回归生成

其概率模型可以表示为
$$
P(Y\mid X)=\prod_{t=1}^{T}P(y_t\mid y_1,\ldots,y_{t-1},X)
$$

#### Decoder Block

Decoder Block 包含三个主要子层

```mermaid
graph BT
    X["目标序列特征"] --> A["Masked Multi-Head Self-Attention"]
    A --> N1["Add & Norm"]
    N1 --> C["Multi-Head Cross-Attention"]
    E["Encoder 输出"] -->|K、V| C
    C --> N2["Add & Norm"]
    N2 --> F["Feed Forward Network"]
    F --> N3["Add & Norm"]
    N3 --> Y["Decoder 输出"]
```

相比 Encoder，Decoder 主要有两个变化
* 自注意力机制增强了因果掩码
* 增加了交叉注意力机制


### 三种注意力机制


#### Encoder Self-Attention

编码器中的自注意力机制，作用是让输入序列内部的 token 进行信息交互

每个 token 都可以关注整个输入序列


#### Masked Self-Attention

解码器中的带因果掩码的自注意力机制

由于 Decoder 需要预测下一个 token，因此不能提前获取来自未来 token 的信息

假如目标序列为

```text
I am a dog
```

当模型根据`I am`预测`a`时，不能提前看到`a`和`dog`


Transformer 为了提高训练效率，会将整个 Decoder 输入一次性送入网络，而不是像 RNN 一样逐个处理。也就是，训练过程是已知完整答案的，这是如果使用普通的自注意力机制，就会出现标签泄露，模型可以通过自注意力机制直接看到正确答案，所以需要遮住

因果掩码的本质是保证任意位置的隐藏状态只能依赖当前位置及之前的信息

训练时通过掩码实现这一约束，使用 KV Cache 逐 token 推理时，则可以通过计算结构本身自然满足这一约束



#### Cross-Attention

交叉注意力机制负责 Encoder 和 Decoder 之间的信息交互

比如 Decoder 已经生成了 `I am a`，接下来需要预测`dog`，Decoder 可以通过交叉注意力获取 Encoder 中与当前翻译任务相关的源序列信息

```mermaid
graph LR
    E["Encoder 输出"] --> K["Key"]
    E --> V["Value"]
    D["Decoder 中间特征"] --> Q["Query"]
    Q --> A["Cross-Attention"]
    K --> A
    V --> A
    A --> O["融合源序列信息的特征"]
```



### Linear 和 Softmax 输出层

Decoder 最终输出的仍然是特征矩阵，而不是自然语言

假设词表大小为
$$
V = 50000
$$
Decoder 输出的某个位置的特征向量为
$$
h_t\in\mathbb{R}^{1\times512}
$$
通过全连接层，将其映射到词表维度
$$
z_t = h_tW_o + b_o
$$
其中
$$
W_o\in\mathbb{R}^{512\times50000}
$$
因此
$$
z_t\in\mathbb{R}^{50000}
$$
再通过 Softmax 转换为概率分布


### 整体数据流

```mermaid
graph TD
    A["源文本：我 是 一条 狗"]
    A --> B["Tokenizer"]
    B --> C["Token IDs"]
    C --> D["Embedding"]
    D --> E["加入位置编码"]
    E --> F["Encoder × 6"]

    G["已经生成的目标序列"]
    G --> H["Embedding + 位置编码"]
    H --> I["Decoder × 6"]
    F -->|上下文特征| I
    I --> J["Linear"]
    J --> K["Softmax"]
    K --> L["选择下一个 Token"]
    L --> M{"是否为 EOS"}
    M -->|否| N["追加到目标序列"]
    N --> G
    M -->|是| O["结束生成"]
```




## 输入处理

神经网络内部进行的都是数值运算，自然语言本身是字符串，因此，在将文本输入 Transformer 之前，需要先完成文本的数值化处理


### 文本输入的整体处理流程

```mermaid
graph TD
    A["原始文本"] --> B["Tokenizer"]
    B --> C["Token IDs"]
    C --> D["Embedding Lookup"]
    W["可训练词嵌入矩阵"] --> D
    D --> E["词嵌入 E"]
    P["位置索引"] --> PE["正弦余弦位置编码 PE"]
    E --> ADD(("＋"))
    PE --> ADD
    ADD --> X["输入矩阵 X"]
    X --> ATT["Multi-Head Self-Attention"]
```


可以分成三个阶段
* Tokenization：将文本切分成 token
* Token ID：将 token 映射成整数编号
* Embedding：将整数编号映射为具有可学习特征的向量


### Tokenization 分词

Token 是模型处理文本时的基本单位

有几种切分方式
* 单词级切分 Word-level
* 字符级切分 Character-level
* 子词级切分 Subword-level


现代 Transformer 模型常用子词级划分

如果使用单词级，那么
```text
play
playing
played
player
```
需要作为四个不同的 token 存储

但如果是子词级
```text
play    → play
playing → play + ing
played  → play + ed
player  → play + er
```
这样可以
* 减少词表大小
* 复用不同单词中的共同组成部分
* 更好地处理低频词和未见过的单词

现代大语言模型常用的分词算法包括 BPE，WordPiece 和 Unigram


### Vocabulary 词表

词表是 Tokenizer 使用的 token 集合，每个 token 对应一个唯一的整数编号

```python
vocab = {
    "我": 0,
    "是": 1,
    "一条": 2,
    "狗": 3,
    "篮球": 4,
    "鸡": 5,
    "跳舞": 6
}
```

根据词表，经过切分和映射之后，可以得到 Token ID

```python
tokens = ["我", "是", "一条", "狗"]

token_ids = [0, 1, 2, 3]
```


#### 特殊 token

| 特殊 Token | 含义 |
|---|---|
| `<BOS>` | 序列开始 |
| `<EOS>` | 序列结束 |
| `<PAD>` | 序列填充 |
| `<UNK>` | 未知 Token |
| `<MASK>` | 被遮盖的 Token |


### One-Hot Encoding 独热编码

假设词表大小为 $V$，那么每个 token 可以表示为一个 $V$ 维向量，其中只有对应 Token ID 的位置为 1，其余均为 0

一般来说，对于 Token ID 为 \(k\) 的 token，其独热向量为：
$$
x_j=\begin{cases}1,&j=k\\0,&j\ne k\end{cases}
$$
前面的文本就可以表示为矩阵
$$
X_{\text{one-hot}}=
\begin{bmatrix}
1&0&0&0&0&0&0\\
0&1&0&0&0&0&0\\
0&0&1&0&0&0&0\\
0&0&0&1&0&0&0
\end{bmatrix}
$$
这里采用每一行表示一个 token 的矩阵约定


>独热编码存在什么问题？

* 向量维度过高，数据稀疏
* 无法表达语义相似性，任意两个不同的独热向量都是正交的


所以，我们希望找到一种新的向量表达方式，使其满足：
* 向量维度远小于词表大小
* 向量是稠密的，而不是大量的 0
* 向量能够通过训练学习语义特征
* 此意相关的 token 在向量空间中可以表现出一定的相关性


这种向量表示方式就是 Embedding(嵌入)


#### 使用 NumPy 实现文本数值化

```python
import numpy as np

# 构造词表
vocab = {
    "我": 0,
    "是": 1,
    "一条": 2,
    "狗": 3,
    "篮球": 4,
    "鸡": 5,
    "跳舞": 6
}

# 已经切分好的文本
tokens = ["我", "是", "一条", "狗"]

# 转换为 Token IDs
token_ids = np.array([vocab[token] for token in tokens])

# 词表大小
V = len(vocab)

# 构造独热编码
X = np.eye(V)[token_ids]

print("Token IDs:", token_ids)
print("One-Hot:")
print(X)
print("Shape:", X.shape)
```


### Word Embedding 词嵌入

词嵌入就是将离散的 token 映射到连续相邻空间中的过程

例如，假设嵌入维度为 4，经过词嵌入后可能得到以下向量

```text
狗   → [0.82, 0.65, -0.21, 0.34]
猫   → [0.79, 0.61, -0.18, 0.38]
篮球 → [0.12, -0.45, 0.91, 0.23]
足球 → [0.15, -0.42, 0.87, 0.26]
```


#### 词嵌入矩阵

词嵌入的核心是一个可训练的权重矩阵
$$
W_E\in\mathbb{R}^{V\times d_{\text{model}}}
$$
其中：
* $V$：词表大小
* $d_{model}$：嵌入向量维度
* $W_{E}$：词嵌入矩阵

矩阵中的每一行对应一个 token 的嵌入向量，Token ID 作为矩阵索引，找到 token 对应的嵌入向量
$$
e_{word} = W_E[id]
$$


#### 独热编码与词嵌入的数学关系

比如，狗的独热向量为
$$
x_狗 = \begin{bmatrix}0&0&0&1&0&0&0\end{bmatrix}
$$
将独热向量与词嵌入矩阵相称：
$$
e_狗 = x_狗W_E
$$
矩阵维度变化
$$
(4\times1)\rightarrow(1\times4)
$$
可以发现，独热向量与词嵌入矩阵相乘，本质上就是选择矩阵中的某一行



#### 整个序列的词嵌入

$$
X_E=X_{\text{one-hot}}W_E
$$

#### 词嵌入矩阵的学习

首先是参数初始化，从头训练 Transformer 时，词嵌入矩阵通常采用随机初始化

然后是前向传播与反向传播，以机器翻译为例

```mermaid
graph TD
    A["Token IDs"] --> B["Embedding"]
    B --> C["位置编码"]
    C --> D["Transformer"]
    D --> E["Linear + Softmax"]
    E --> F["预测结果"]
    G["真实标签"] --> H["Cross Entropy Loss"]
    F --> H
    H -.反向传播.-> D
    D -.梯度传递.-> C
    C -.梯度传递.-> B
    B -.更新参数.-> W["Embedding Matrix"]
```


词嵌入矩阵根据最终任务的损失函数进行更新

梯度下降：
$$
W_E\leftarrow W_E-\eta
\frac{\partial\mathcal{L}}{\partial W_E}
$$
不需要单独为 Embedding 层设计一个语义相似度损失函数



#### 词向量与语义

假设训练语料中存在以下句子

```text
我养了一只猫。
我养了一只狗。

猫正在吃东西。
狗正在吃东西。

我喜欢打篮球。
我喜欢踢足球。
```

猫和狗经常出现在相似的上下文中

模型为了完成预测任务，需要学习这些 token 在上下文的使用规律，经过大量训练之后，它们的嵌入向量可能具有相同的特征，比如在向量空间中更接近，夹角小之类的

通常使用余弦相似度衡量两个向量方向上的相似程度


#### 静态词嵌入

Embedding 层本质上是查表操作

例如

```text
苹果是一种水果。
苹果发布了新手机。
```

这两句话的 苹果 经过词嵌入之后得到的初始词向量是相同的，在这里不能区分 苹果 是水果还是公司


#### 上下文表示

经过 Transformer 的自注意力机制之后，苹果会融合不同的上下文信息，最终得到不同的隐藏状态



#### Embedding 实现

```python
import torch
import torch.nn as nn

V = 50000
d_model = 512

embedding = nn.Embedding(
    num_embeddings=V,
    embedding_dim=d_model
)

token_ids = torch.tensor([
    [0, 1, 2, 3],
    [2, 4, 5, 6]
])

X = embedding(token_ids)

print(embedding.weight.shape)
print(X.shape)
```



### Positional Encoding 位置编码

词嵌入只负责 token 本身，并没有提供 token 在序列中的位置信息，因此 Transformer 引入位置编码

基本思想就是：为序列中的每一个位置构造一个向量，并将该向量与对应的词嵌入向量相加

假设词嵌入矩阵为 $E$，位置编码矩阵为 $PE$
那么 Transformer 的初始输入
$$
X = E + PE  
$$

原始 Transformer 会在相加之前对词嵌入进行缩放


>相加之后，语义信息不会被破坏吗？

词嵌入矩阵是可训练的，模型可以在训练过程中学习如何适应固定的位置编码
不过，相加并不保证两种信息能够被完整无损地分离，拼接也是一种可行的技术方案



#### 正弦余弦位置编码

原始 Transformer 使用三角函数构造位置编码，也就是 Sinusidal Positional Encoding

$$
PE(pos,2i)=\sin\left(
\frac{pos}{10000^{\frac{2i}{d_{\text{model}}}}}
\right)
\\
PE(pos,2i+1)=\cos\left(
\frac{pos}{10000^{\frac{2i}{d_{\text{model}}}}}
\right)
$$

| 参数 | 含义 |
|---|---|
| pos | Token 在序列中的位置索引，从 0 开始 |
| d_model | 模型特征维度 |
| i | 正弦余弦函数对的索引 |
| 2i | 偶数特征维度，使用 sin |
| 2i+1 | 奇数特征维度，使用 cos |
| 10000 | 控制不同维度频率范围的常数 |

* 低索引维度，三角函数频率高，位置变化时编码变化较快
* 高索引维度，频率低，位置变化时编码变化较慢

利用不同频率的函数组合，可以在多个尺度上表达序列位置



## 自注意力机制

自注意力机制让每个 token 根据自身的需求，从序列中的其他 token 获取信息，并更新自身的特征表示

它主要解决两个问题
* 应该从哪些 token 获取信息
* 应该从每个 token 获取多少信息


### 注意力机制的基本思想：加权求和

假设输入序列包含四个 token
$$
X=\begin{bmatrix}
x_1\\
x_2\\
x_3\\
x_4
\end{bmatrix}
$$
现在希望第一个 token 融合上下文信息之后的表示 $z_1$

最简单的思路就是对所有 token 的向量进行加权求和
$$
z_1=
\alpha_{11}x_1+
\alpha_{12}x_2+
\alpha_{13}x_3+
\alpha_{14}x_4
$$
其中，$\alpha_{ij}$ 表示第 $i$ 个 token 对第 $j$ 个 token 分配的注意力权重
这些权重满足
$$
\sum_{j=1}^{L}\alpha_{ij}=1
$$


那么，现在有两个问题
* 如何计算这些注意力权重？
* 为什么要直接对这些原始输入向量进行加权，而不是先提取其中有用的特征？

为了解决这两个问题，Transformer 引入了 Query、Key、Value


### QKV 矩阵

对于每一个输入向量 $x_i$，自注意力机制都会通过三个不同的线性变换，生成三个新的向量
$$
\begin{aligned}
q_i&=x_iW_Q\\
k_i&=x_iW_K\\
v_i&=x_iW_V
\end{aligned}
$$
其中：
- $q_i$：Query，查询向量。
- $k_i$：Key，键向量。
- $v_i$：Value，值向量。
- $W_Q,W_K,W_V$：三个独立的可训练权重矩阵


#### Query

Query 表示当前 token 用于寻找相关信息的特征，可以理解成 

>当前 token 想要从其他 token 获取什么信息？

比如，处理下面句子中的它

```text
这只猫太累了，因为它一整天都在玩耍。
```

“它”的 Query 可能学习到寻找指代对象相关的特征


#### Key

Key 表示一个 token 用于与其他 token 的 Query 进行匹配的特征

例如，“猫“的 Key 可能包含动物，实体，指代对象等相关特征，当“它”的 Query 与”猫“的 Key 具有较高的匹配程度时，模型就可能给予”猫“较大的注意力权重

也就是，可以把 Key 理解为

>当前 token 具有什么样的特征，可以被其他 token 查询？


#### Value

Value 表示当前 token 在被关注时，实际传递给其他 token 的特征信息

Query 和 Key 负责计算相关程度，而 Value 负责提供实际参与加权求和的信息


QKV 分离，使模型能够分别学习如何查询信息，如何匹配信息，以及如何传递信息


三个矩阵形状

| 矩阵 | 维度 | 含义 |
|---|---|---|
| X | (L, d_model) | 输入特征矩阵 |
| W_Q | (d_model, d_k) | Query 投影矩阵 |
| W_K | (d_model, d_k) | Key 投影矩阵 |
| W_V | (d_model, d_v) | Value 投影矩阵 |
| Q | (L, d_k) | 所有 Token 的 Query |
| K | (L, d_k) | 所有 Token 的 Key |
| V | (L, d_v) | 所有 Token 的 Value |


### 自注意力的具体计算

第一步，生成 Q,K,V，还是以前面四个输入 token 为例，得到
$$
q_1,q_2,q_3,q_4\\k_1,k_2,k_3,k_4\\v_1,v_2,v_3,v_4
$$
第二步，计算注意力分数
为了计算第一个 token 的输出，使用它的 Query 与所有 token 的 Key 进行点积
$$
\begin{aligned}
s_{11}&=q_1k_1^\top\\
s_{12}&=q_1k_2^\top\\
s_{13}&=q_1k_3^\top\\
s_{14}&=q_1k_4^\top
\end{aligned}
$$
每一次点积都会得到一个标量，用于衡量 Query 与 Key 的匹配程度
假设得到
$$
s_1=[1,3,2,0]
$$
这说明，第一个 token 的 Query 与第二个 token 的 Key 匹配程度最高

第三步，使用 Softmax 计算注意力权重
原始注意力分数可能为任意实数，并不满足归一化条件，因此使用 Softmax，得到注意力权重

第四步，对 Value 进行加权求和
$$
z_1=
\alpha_{11}v_1+
\alpha_{12}v_2+
\alpha_{13}v_3+
\alpha_{14}v_4
$$
最终这个向量就是第一个 token 经过当前注意力头计算之后的输出表示，它已经融合了整个序列中不同 token 的特征信息


整个过程

```mermaid
graph TD
    X["输入序列 X"]

    X --> Q["Query 投影"]
    X --> K["Key 投影"]
    X --> V["Value 投影"]

    Q --> Q1["取第一个 Query：q1"]
    K --> KS["所有 Key：k1 到 k4"]
    V --> VS["所有 Value：v1 到 v4"]

    Q1 --> S["点积计算注意力分数"]
    KS --> S

    S --> A["Softmax 归一化"]
    A --> SUM["加权求和"]
    VS --> SUM

    SUM --> Z["第一个 Token 的输出 z1"]
```



### 缩放点积注意力

现在给出 Transformer 的核心公式

$$
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}
\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$
为什么要除以 $\sqrt d_k$？
* 防止 Softmax 饱和，缓解梯度过小的问题
* 提升训练稳定形与收敛速度


首先就是，点积的大小与向量维度有关，向量维度越大，点积的数值相对越大
$$
\operatorname{Var}(qk^\top)=d_k
$$
点积过大，注意力分数接下来经过 Softmax
$$
\operatorname{softmax}(s_i)
=\frac{e^{s_i}}{\sum_j e^{s_j}}
$$
存在指数函数时，分数比例不变时，数值大的与数值小的分数输出非常不一样，稍微想想
这种输出极度集中于某一个位置的现象，就是 Softmax 饱和

Softmax 饱和会影响训练

除以$\sqrt d_k$ 刚刚好，缩放后的注意力方差不再随着向量维度增加而增加



## 多头注意力机制 MHA

在 Transformer 中，通常不会只使用一组 QKV，而是使用多组独立的 QKV 进行注意力计算，这就是多头注意力机制 Multi-Head Attention

>为什么需要多头注意力机制？

一个注意力头，只能产生一组注意力权重，虽然也能学习多种语义关系
但是，在同一个头内，不同特征维度共享同一个注意力权重，在一定程度上限制了模型的信息聚合能力

于是我们可以同时使用多个注意力头，让它们分别学习不同的信息交互方式
比如，Head1 负责主题关系，Head2 负责时间关系，Head3 负责地点关系等等

当然，这些功能不是人为分配给各个注意力头的，而是在训练过程中自动学习，实际模型中的注意力头也不一定具有如此明确的语义分工


### 多头注意力的整体结构

原始 Transformer 使用
$$
d_{model} = 512, h = 8
$$
$h$表示注意力头的数量
每个注意力头的 Query, Key, Value 维度为
$$
d_k = d_v = \frac{d_{model}}{h} = 64
$$
```mermaid
graph TD
    X["输入 X：L × 512"]

    X --> P1["第 1 组 QKV 投影"]
    X --> P2["第 2 组 QKV 投影"]
    X --> PN["第 8 组 QKV 投影"]

    P1 --> A1["Scaled Dot-Product Attention"]
    P2 --> A2["Scaled Dot-Product Attention"]
    PN --> AN["Scaled Dot-Product Attention"]

    A1 --> H1["Head 1：L × 64"]
    A2 --> H2["Head 2：L × 64"]
    AN --> HN["Head 8：L × 64"]

    H1 --> C["Concat：L × 512"]
    H2 --> C
    HN --> C

    C --> O["输出线性投影 W_O"]
    O --> Y["输出：L × 512"]
```


不是直接将原始输入向量切分成8个64维向量，而是让每个注意力头分别对完整的512维输入进行线性投影，然后每个注意力头独立计算，拼接所有注意力头

最后再经过一个变换输出线性投影

定义输出投影矩阵
$$
\[
\]
$$

>为什么还来一次线性变换？

* 融合不同注意力头的特征，Concat 只是将不同注意力头的输出排列在一起，并没有让不同头的特征进行线性组合，通过 $W_O$，最终输出的每一个特征维度都可以综合来自多个注意力头的信息
* 保证输出与模型特征一致


### 数学表达

$$
\operatorname{MHA}(X)
=
\operatorname{Concat}
(\operatorname{head}_1,\ldots,\operatorname{head}_h)
W_O
$$
其中
$$
\operatorname{head}_i=
\operatorname{softmax}
\left(
\frac{
(XW_i^Q)(XW_i^K)^\top
}{\sqrt{d_k}}
\right)
XW_i^V
$$


### 多头注意力实现

`PyTorch`提供了多头注意力模块

```python
import torch
import torch.nn as nn

mha = nn.MultiheadAttention(
    embed_dim=512,
    num_heads=8,
    batch_first=True
)

X = torch.randn(2, 4, 512)

Y, A = mha(
    query=X,
    key=X,
    value=X,
    need_weights=True,
    average_attn_weights=False
)

print(Y.shape)
print(A.shape)
```


## 填充掩码 Padding Mask

实际训练时，一个 Batch 中往往包含多个长度不同的序列，因此需要引入 Padding 和 Padding Mask

因为长度不同的序列不能直接将它们堆叠成一个普通的稠密 Batch 张量，所以需要特殊的填充 token`[PAD]`，将较短的序列补齐

而这个特殊 token 是不应该参与正常 token 的信息聚合的，我们需要进行使用 Padding Mask 进行屏蔽


### 实现原理

使用加法掩码 Addtive Mask，即在计算注意力分数之后，执行 Softmax 之前，加上一个掩码矩阵 $M$
$$
M_{ij}=
\begin{cases}
0,&\text{第 }j\text{ 个 Token 有效}\\
-\infty,&\text{第 }j\text{ 个 Token 为 PAD}
\end{cases}
$$
* 正常 token 对应的注意力分数保持不变
* PAD token 对应的注意力分数变为负无穷 -> 注意力权重直接变为 0 


于是，完整的注意力公式变为
$$
\operatorname{Attention}(Q,K,V,M)
=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}+M
\right)V
$$



### PyTorch 实现

```python
import torch
import torch.nn as nn

token_ids = torch.tensor([
    [1, 2, 3, 4],
    [1, 2, 5, 0],
    [6, 0, 0, 0]
])

X = torch.randn(3, 4, 512)

mha = nn.MultiheadAttention(
    embed_dim=512,
    num_heads=8,
    batch_first=True
)

# 构造 Padding Mask
padding_mask = token_ids == 0

Y, A = mha(
    query=X,
    key=X,
    value=X,
    key_padding_mask=padding_mask,
    need_weights=True,
    average_attn_weights=False
)

print(Y.shape)
print(A.shape)
```


## 残差连接与层归一化 Add & Norm

Add & Norm 在 Transformer 中的位置

```mermaid
graph TD
    X["输入 X"]
    X --> MHA["Multi-Head Attention"]
    X --> A1["Add"]
    MHA --> A1
    A1 --> N1["LayerNorm"]
    N1 --> FFN["Feed Forward Network"]
    N1 --> A2["Add"]
    FFN --> A2
    A2 --> N2["LayerNorm"]
    N2 --> Y["输出 Y"]
```

可以看到，每一个子层之后都存在一个 Add & Norm 模块
* Add 残差连接
* Norm 层归一化


### 残差连接

与 ResNet 中的残差连接类似，它主要有三个作用
* 保留输入 token 原有的特征信息
* 为梯度传输提供更直接的路径
* 降低深层网络的优化难度


### 层归一化 Layer Normalization

意思是对每个 token 的特征向量独立进行归一化，假设输入张量为
$$
X\in\mathbb{R}^{B\times L\times d_{\text{model}}}
$$
LayerNorm 沿着最后一个维度 $d_{model}$ 进行归一化，不涉及其他 token，也不涉及其他样本

例如
$$
X\in\mathbb{R}^{2\times 4\times 512}
$$
表示两个样本，每个样本有四个 token，每个 token 有 512 个特征

因此，这个 Batch 总共会计算 $ B \times L = 2 \times 4 = 8$ 组均值和方差
每组均值和方差都由对应 token 的 512 个特征计算得到


#### 数学公式

$$
\operatorname{LayerNorm}(x)
=
\gamma\odot
\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}
+\beta
$$
和 BatchNorm 类似，LayerNorm 包含两个可训练参数


BatchNorm 对同一个特征在不同样本中的数值进行归一化，而 LayerNorm 则是对同一个样本内部的不同特征进行归一化


>为什么 Transformer 使用 LayerNorm？

* 更适合变长序列

无论序列包含多少个 token，每个 token 的特征维度始终是 $d_{model}$

* 不依赖 Batch Size

在训练大型 Transformer 时，由于显存限制，Batch Size 可能很小，BatchNorm 在训练过程中依赖 Batch 的统计量，而 LayerNorm 只依赖当前 token 的特征

* 训练和推理的方式一致

BatchNorm 通常在训练使用当前 Batch 的均值和方差，在推理时使用训练期间积累的运行统计量
而 LayerNorm 无论训练还是推理，都是直接计算当前当前输入特征的均值和方差，这对于自回归生成非常方便

* 不会破坏因果关系

LayerNorm 对每个 token 独立计算，不会产生跨位置的信息泄露


### Post-Norm 和 Pre-Norm

根据 LayerNorm 与残差连接的相对位置，可以将 Transformer 的子层结构分为两种


#### Post-Norm 

原始 Transformer 使用 Post-Norm，先进行子层计算，再进行残差连接，最终进行 LayerNorm


#### Pre-Norm

许多现代 Transformer 和大语言模型采用 Pre-Norm 结构，先进行 LayerNorm，再进行子层计算，最后残差连接

反正就是根据数学推导，Pre-Norm 通常更容易训练较深的 Transformer


### PyTorch 实现


#### Post-Norm

```python
class AttentionBlock(nn.Module):

    def __init__(self, d_model, num_heads):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            batch_first=True
        )

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, X, padding_mask=None):
        Z, _ = self.attention(
            query=X,
            key=X,
            value=X,
            key_padding_mask=padding_mask,
            need_weights=False
        )

        return self.norm(X + self.dropout(Z))
```


#### Pre-Norm

只需要修改`forward`即可

```python
def forward(self, X, padding_mask=None):
    X_norm = self.norm(X)

    Z, _ = self.attention(
        query=X_norm,
        key=X_norm,
        value=X_norm,
        key_padding_mask=padding_mask,
        need_weights=False
    )

    return X + self.dropout(Z)
```


## 前馈神经网络 FFN

经过多头注意力和 Add&Norm 之后，就是经过 FFN，然后再进行一个 Add&Norm，就完成了一个完整的 Encoder Layer 的前向传播

>那么，FFN 的作用是什么？

Attention 负责 token 之间的信息交互，FFN 负责 token 内部的特征变换
FFN 可以对特征向量中的特征进行组合，筛选和非线性变换，形成更加复杂的语义表示


### FFN 网络结构

FNN：信息从输入到输出单向流动，网络内部不存在循环连接
在 Transformer 中，FFN 具体采用的是一个包含两个线性层和一个非线性激活函数的网络

原始 Transformer 中的结构为 512->2048->512

```mermaid
graph LR
    X["输入：512 维"]
    X --> L1["Linear：512 → 2048"]
    L1 --> R["ReLU"]
    R --> L2["Linear：2048 → 512"]
    L2 --> Y["输出：512 维"]
```

$$
\operatorname{FFN}(x)
=
\operatorname{ReLU}(xW_1+b_1)W_2+b_2
$$
升维可以扩大非线性特征空间，2048 个隐藏神经元可以学习 2048 种不同的特征响应
然后再降维，融合隐藏特征


### PyTorch 实现

```python
import torch
import torch.nn as nn


class FeedForward(nn.Module):

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, X):
        return self.net(X)
```


## Transformer 的推理过程

现在我们把前面的核心组件串起来，理解一个完整的 Transformer 模型是如何根据输入生成输出的

以机器翻译示例

```text
输入：我 是 一条 狗
输出：I am a dog
```


```mermaid
graph TD
    I["输入：我 是 一条 狗"]
    I --> T["Tokenization"]
    T --> E["Input Embedding"]
    E --> P["Positional Encoding"]
    P --> EN["Encoder × 6"]
    EN --> M["Encoder Output"]

    B["初始输入：BOS"]
    B --> DE["Output Embedding"]
    DE --> DP["Positional Encoding"]
    DP --> D["Decoder × 6"]
    M --> D

    D --> L["Linear"]
    L --> S["Softmax"]
    S --> N["选择下一个 Token"]
    N --> J{"是否为 EOS？"}
    J -->|否| C["追加到已生成序列"]
    C --> DE
    J -->|是| O["输出完整翻译结果"]
```


Encoder 通常只需要执行一次，而 Decoder 需要随着输出序列的生成反复执行


### Dncoder

与 Encoder 不同，原始 Transformer 的 Decoder Layer 包含三个子层

```mermaid
graph TD
    X["Decoder 输入 X"]

    X --> A["Masked Multi-Head Self-Attention"]
    X --> R1["Add & Norm"]
    A --> R1

    R1 --> C["Multi-Head Cross-Attention"]
    E["Encoder Output"] -->|Key、Value| C
    R1 --> R2["Add & Norm"]
    C --> R2

    R2 --> F["Feed-Forward Network"]
    R2 --> R3["Add & Norm"]
    F --> R3

    R3 --> Y["Decoder Layer 输出"]
```


#### Masked Self-Attention

负责处理 Decoder 已经生成的序列，通过因果掩码保证每个位置只能关注自身以及之前的位置


#### Cross-Attention

负责让 Decoder 获取 Encoder 中的源语言信息，它的 QKV 直接来源于 Decoder



### 自回归生成

Transformer 中的 Decoder 不是一次性生成整个英文句子，而是根据已经生成的 token，不断预测下一个 token

$$
\begin{aligned}
P(Y\mid X)
={}&P(I\mid X)\\
&\cdot P(am\mid I,X)\\
&\cdot P(a\mid I,am,X)\\
&\cdot P(dog\mid I,am,a,X)\\
&\cdot P(EOS\mid I,am,a,dog,X)
\end{aligned}
$$

### 如何选择下一个 token

* Greedy Decoding 贪心解码，每一步选择概率最大的 token
* Beam Search 束搜索，每一步保留多个候选序列
* Sampling 采样，根据概率分布采样


## Transformer 的训练过程

训练和推理的根据区别在于，训练，我们知道正确答案，于是我们可以不用再受限于自回归的逐步生成，我们可以直接进行并行预测

这正是 Transformer 的一大优势


### Teacher Forcing 教师强制

Teacher Forcing 是一种训练自回归序列模型的方法

其核心思想是：在训练过程中，使用真实的历史 token 作为模型输入，而不是使用模型自己预测出来的 token


### 目标序列右移 Shifted Right


#### 构造 Decoder 输入和训练标签

假设完整的目标序列为

```text
<BOS> I am a dog <EOS>
```

我们需要从中构造两个序列

* Decoder 输入

```text
<BOS> I am a dog
```

* 训练标签

```text
I am a dog <EOS>
```

输入与标签一一对应


>为什么右移？

Transformer 学习的是下一个 token 的条件概率，而不是当前 token 本身


### Causal Mask

仅仅右移不够，还需要因果掩码遮住候选的正确答案

| 当前位置 | 可以访问的目标序列信息 | 预测目标 |
|---|---|---|
| BOS | BOS | I |
| I | BOS I | am |
| am | BOS I am | a |
| a | BOS I am a | dog |
| dog | BOS I am a dog | EOS |


### Transformer 的损失函数

Transformer 的文本生成任务，本质上可以看作多个位置上的多分类任务，每个位置都需要从整个词表预测一个正确的 token，因此，通常使用交叉熵损失 Cross-Entropy Loss


#### 单个位置的损失

假设第 $t$ 个位置的预测概率分布为
$$  
p_t = softmax(z_t)
$$
真实标签的 One-hot 向量为
$$
q_t=[q_{t,1},q_{t,2},\ldots,q_{t,V}]
$$
那么交叉熵损失为
$$
\mathcal{L}_t = \sum_{j=1}^{V}q_{t,j}\log p_{t,j}
$$
化简一下就是
$$
\mathcal{L}_t=-\log p_{t,y_t}
$$
也就是，正确 token 的预测概率越高，损失越小


#### 整个序列的损失

加起来，取平均
$$\[
\mathcal{L}
=
-\frac{1}{T}
\sum_{t=1}^{T}
\log P_\theta(y_t\mid y_{<t},X)
$$
其中 $\theta$ 表示 Transformer 中所有需要训练的模型参数


## Causal Mask 因果掩码

核心作用就是限制自注意力机制的信息访问范围，使当前位置只能关注自身及之前的位置，不能关注未来位置
$$
M_{ij}=
\begin{cases}
0,&j\leq i\\
-\infty,&j>i
\end{cases}
$$


## Cross-Attention 交叉注意力机制

它主要解决一个问题，Decoder 如何根据当前的生成状态，从 Encoder 的输出中获取所需要的信息

原始 Transformer 的 Decoder 包含三个子层

```mermaid
graph TD
    X["Decoder 输入"]
    X --> A["Masked Multi-Head Self-Attention"]
    X --> R1["Add & Norm"]
    A --> R1

    R1 -->|Query| C["Multi-Head Cross-Attention"]
    E["Encoder 最终输出"] -->|Key、Value| C

    C --> R2["Add & Norm"]
    R1 --> R2

    R2 --> F["Feed-Forward Network"]
    F --> R3["Add & Norm"]
    R2 --> R3

    R3 --> Y["Decoder Layer 输出"]
```

其中，Masked Self-Attention 负责获取目标序列的历史信息，Cross-Attention 负责获取源序列的信息，FFN 负责进一步非线性特征变换

如果没用 Cross-Attention，也没有其他连接 Encoder 和 Decoder 的机制，那么 Decoder 就无法利用 Encoder 的编码结果进行翻译


Cross-Attention 的 Q 矩阵来自 Decoder，K,V 来自 Encoder

Encoder 需要预测下一个 token，需要根据已经生成的内容，判断应该从中文句子中获取哪些信息，那么很自然的 Q 矩阵就应该来自 Decoder，而中文句子中的信息就应该来自 Encoder，也就是从 K,V 矩阵中获取信息




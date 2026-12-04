# 现代 Transformer 与 LLM 架构

大纲
* 现代 Transformer 网络架构
* 现代位置编码机制
* 现代 Attention 机制
* LLM 输出层与参数设计
* LLM 推理机制与性能优化
* MoE 混合专家架构
* 主流大语言模型架构分析


## 现代 Transformer 网络架构


### 三种架构

* Encoder-only
* Encoder-Decoder
* Decoder-only


#### Encoder-only

Encoder-only 只保留原始 Transformer 的 Encoder 部分，将多个 Encoder Block 堆叠起来

代表模型
* BERT
* RoBERTa
* DeBERTa

比如经典 BERT 风格的结构

```mermaid
flowchart TD
    A[Input Tokens] --> B[Token Embedding]
    B --> C[加入位置信息]
    C --> D[Encoder Block 1]
    D --> E[Encoder Block 2]
    E --> F[...]
    F --> G[Encoder Block N]
    G --> H[Contextual Representations]
    H --> I[Task Head]
```

最终输出
$$
H^{(N)}\in\mathbb{R}^{B\times T\times d_{\text{model}}}
$$
每一个 token 都对应一个融合了上下文信息的向量


**双向 Self-Attention**

Encoder-only 最重要的特点是采用 Bidirectional Self-Attention 双向自注意力，每个 token 都可以关注整个输入序列的有效 token


**训练目标**：Masked Language Modeling

由于 Encoder 可以看到整个输入序列，如果直接让它预测当前位置的 token，模型可以直接看到答案，因此，BERT 使用 MLM(Masked Language Modeling 掩码语言建模)作为主要预训练目标之一

例如

```text
原始输入：I love machine learning

训练输入：I love [MASK] learning

预测目标：machine
```

模型利用左右两侧的上下文预测被遮盖的 token，假设被遮盖的位置结合为 $\mathcal M$，训练目标为
$$
\mathcal L_{\text{MLM}}
=
-\sum_{i\in\mathcal M}
\log P_\theta(x_i\mid\tilde X)
$$

**适用场景**，Encoder-only 擅长提取输入文本的上下文语义表示
* 文本分类
* 情感分析
* 命名实体识别
* 文本向量化
* 语义相似度计算
* 搜索与检索排序

>BGE-M3 的基础架构就是 Encoder-Only，基础模型是 XLM-RoBERTa-large，用于 RAG 系统中的文本向量化


#### Encoder-Decoder 架构

这就是原始 Transformer 架构

```mermaid
flowchart TD
    A[Source Tokens] --> B[Source Embedding]
    B --> C[Encoder Blocks]
    C --> D[Encoder Hidden States]

    E[Target Tokens] --> F[Target Embedding]
    F --> G[Causal Self-Attention]
    G --> H[Cross-Attention]
    D -->|提供 K 和 V| H
    H --> I[FFN]
    I --> J[LM Head]
    J --> K[Next Token]
```

这个架构包含三种 Attention
* Encoder Self-Attention
* Decoder Self-Attention
* Cross-Attention


**适用场景**：适合输入序列到输出序列的转换任务，例如
* 机器翻译
* 文本摘要
* 文本改写
* 生成式问答


#### Decoder-only 架构

这是许多现代 LLM 采用的架构
代表模型，GPT 系列，LLaMA 系列，Qwen 系列等等


**网络结构**

Decoder-only 不再设置独立的 Encoder，因此也不需要连接 Encoder 的 Cross-Attention

其核心结构只需要
* Casual Self-Attention 因果自注意力机制
* Feed-Forward Network
* Normalization
* Residual Connection


现代 Decoder-only 并不只是将原始 Transformer 的 Encoder 删除，它还有很多改进，例如 RMSNorm，RoPE，SwiGLU，GQA 等


**训练目标**：Next Token Prediction

Decoder 使用自回归语言建模，也就是我们常说的 Next Token Predection，比如一条训练数据

```text
I love machine learning <EOS>
```

构造输入与训练标签

```python
inputs = ["I", "love", "machine", "learning"]
labels = ["love", "machine", "learning", "<EOS>"]
```

建模的还是条件概率
$$
P_\theta(x_1,x_2,\ldots,x_T)
=\prod_{t=1}^{T}P_\theta(x_t\mid x_{<t})
$$
取负对数，得到损失函数
$$
\mathcal L_{\text{CLM}}
=
-\sum_{t=1}^{T}
\log P_\theta(x_t\mid x_{<t})
$$


>Decoder-only 如何完成 Encoder-Decoder 的任务？没有 Encoder，它如何理解输入文本？

答案是，将输入和输出统一组织成同一个 token 序列，从而，模型不需要将输入文本单独交给 Encoder，而是直接将其作为生成答案的前缀

于是，现代 LLM 能够通过统一的文本生成接口完成多种任务，这些任务最终都可以转化为预测下一个 token


为什么现代 LLM 普遍采用 Decoder-only？
* 统一任务形式：不需要针对每一种任务单独设计网络结构，只需要通过 Prompt 将任务转换为文本生成问题，就可以使用同一个模型处理不同任务
* 适合大规模自监督预训练：互联网上的大量文本本身就可以作为训练数据，不需要人工构造大量输入和输出的配对数据，因为文本中的下一个 token 就是天然的训练标签
* 网络结构更加统一，有利于模型规模扩展和工程优化
* 适合开放式文本生成
* 适合上下文学习：允许模型通过输入序列中的示例理解任务


**总结**

现代 Decoder-only LLM 的核心思想是：将任务指令，输入数据，历史对话以及生成结果统一标识为一个 token 序列，通过因果自注意力提取上下文信息，并通过自回归语言建模预测下一个 token


### Decoder-only 架构的整体工作流程

这一节，我们以 LLaMA 风格的现代 Dense Decoder-only LLM 为例，分析模型的网络结构，数据流动，张量维度变化，以及训练和推理过程


#### 整体网络结构

现代 Decoder-only LLM 主要由四个部分组成
* Token Embedding：将 Token ID 转换为向量
* Transformer Blocks：提取上下文信息，进行特征变换
* Final Normalization：对最终隐藏状态进行归一化
* LM Head：将隐藏状态映射到词表空间，得到预测分数

```mermaid
flowchart TD
    A[Input Token IDs] --> B[Token Embedding]
    B --> C[Transformer Block 1]
    C --> D[Transformer Block 2]
    D --> E[...]
    E --> F[Transformer Block N]
    F --> G[Final RMSNorm]
    G --> H[LM Head]
    H --> I[Logits]
    I --> J[Softmax]
    J --> K[Token Probability Distribution]
```

比较一下

| 组件 | 原始 Transformer | 现代 LLaMA 风格 |
|---|---|---|
| 整体架构 | Encoder-Decoder | Decoder-only |
| 位置编码 | 正弦余弦位置编码 | RoPE |
| 归一化位置 | Post-Norm | Pre-Norm |
| 归一化方式 | LayerNorm | RMSNorm |
| 注意力机制 | MHA | MHA 或 GQA |
| 前馈网络 | ReLU FFN | SwiGLU FFN |
| Cross-Attention | 有 | 无 |
| 最终归一化 | 无独立 Final Norm | RMSNorm |


#### Transformer Block

这是整个 LLM 最核心的计算单元，一个典型的 LLaMA 风格的 Transformer Block 如下

```mermaid
flowchart TD
    X[Input Hidden States] --> N1[RMSNorm]
    N1 --> A[Causal Self-Attention]
    A --> ADD1((Add))
    X --> ADD1

    ADD1 --> N2[RMSNorm]
    N2 --> F[SwiGLU FFN]
    F --> ADD2((Add))
    ADD1 --> ADD2

    ADD2 --> Y[Output Hidden States]
```

每个 Transformer 包含两个子层
* Attention 子层，负责不同 token 之间的信息交互
* FFN 子层：负责对每个 token 的特征进行非线性变换

每个子层前都有 RMSNorm，子层外部都有残差连接，这就是 Pre-Norm 结构


### Post-Norm 与 Pre-Norm

原始 Transformer 采用 Post-Norm，而现代大语言模型很多采用 Pre-Norm

前者是先进行子层计算，然后残差连接，最后归一化，后者是先归一化，再子层计算，最后残差相加

也就是归一化的位置不同，这带来了什么？容易训练深层神经网络，为什么

先进行归一化，这样梯度反向传播的时候，残差连接的那个梯度可以完好的传递下来，而不会经过归一化的衰减


所以，最后一个 Transformer Block 和 LM Head 之间要增加一个 Final Norm，有助于控制 LM Head 输入的数值尺度，虽然 Final Norm 本身仍然会影响反向传播，但它不会破坏 Transformer Blocks 之间已经建立的恒等残差路径


### RMSNorm

前面我们知道了归一化层放在哪里，现在我们解决归一化层如何计算的问题

原始 Transformer 使用 LayerNorm 作为归一化层的计算，对每个 token 的隐藏向量独立进行归一化，而不是对整个 Batch 进行归一化

而现代 Transformer 使用 RNSNorm

它的核心思想是：归一化不一定需要将数据的均值调整为0，只控制数据的整体尺度，也可以实现有效的归一化，因此，RMSNorm 不再计算均值和中心化方差，而是直接计算均方根


#### 均方根

对于向量
$$
x
 = (x_1, x_2, ..., x_d)
$$
均方根定义为
$$
\operatorname{RMS}(x)
=
\sqrt{\frac{1}{d}\sum_{i=1}^{d}x_i^2}
$$
平方 → 求平均 → 开平方


#### **RMSNorm** 的计算公式

首先计算归一化结果
$$
\hat x_i=
\frac{x_i}{\sqrt{\frac{1}{d}\sum_{j=1}^{d}x_j^2+\epsilon}}
$$
然后进行可学习的缩放
$$
y_i = \gamma_i \hat x_i
$$
写成向量形式
$$
\operatorname{RMSNorm}(x)
=
\gamma\odot
\frac{x}{
\sqrt{\frac{1}{d}\sum_{i=1}^{d}x_i^2+\epsilon}
}
$$
典型的 LLaMA 风格 RMSNorm 只包含可学习的缩放参数 $\gamma$，不包含偏移参数 $\beta$


#### 均方根与方差的关系

经过推导可以得到
$$
\operatorname{RMS}(x)=\sqrt{\sigma^2+\mu^2}  
$$
也就是
* 标准差衡量数据相对于均值的波动程度
* 均方根同时考虑数据的波动程度和均值的大小


### 现代 FFN

现代 LLM 对 FFN 的改进主要体现在两个方面：激活函数的改进，以及门控机制的引入

我们按照一下知识依赖关系展开

```mermaid
flowchart LR
    A[ReLU FFN] --> B[GELU FFN]
    A --> C[SiLU]
    A --> D[GLU 门控机制]
    C --> E[SwiGLU]
    D --> E
    E --> F[现代 LLM FFN]
```


原始 Transformer 中的 FFN 是一个包含两层线性变换的全连接神经网络，其中用的激活函数是 ReLU
它存在一些局限性
* 所有负数输入直接置零
* 负数区域的梯度为0
* 零点处不光滑
* 某些神经元可能长期处于负数区域，出现 Dying ReLU 问题


#### GELU激活函数

全称 Gaussian Error Linear Unit，即高斯误差线性单元

数学定义
$$
GELU(x) = x \Phi(x)
$$
其中，$\Phi(x)$ 是标准正太分布的累计分布函数
$$
\Phi(x)=
\frac{1}{\sqrt{2\pi}}
\int_{-\infty}^{x}e^{-t^2/2}\,dt
$$
因为
$$
0 < \Phi(x) < 1
$$
所以 GELU 可以理解为根据输入的大小，动态决定保留多少原始特征，相比 ReLU，GELU 不会直接将所有负数截断为0，而是进行平滑抑制


在计算机中，为了避免直接计算积分，通过使用近似公式
$$
\operatorname{GELU}(x)\approx\frac{x}{2}\left[1+\tanh\left(\sqrt{\frac{2}{\pi}}(x+0.044715x^3)\right)\right]
$$
Pytorch已经提供了相关实现
```python
nn.GELU(approximate="tanh")
```



#### SiLU 激活函数

全称，Sigmoid Lineaer Unit

数学定义
$$
\operatorname{SiLU}(x)
=x\sigma(x)
=\frac{x}{1+e^{-x}}
$$
计算思想和 GELU 类似，原始特征乘以一个由自身决定的保留系数


#### 门控机制

普通 FFN 只有一条特征变换路径，假设我们能够额外学习一个变量，用于控制每个中间特征应该被保留，抑制还是增强

```mermaid
flowchart TD
    X[Input] --> U[特征投影]
    X --> G[门控投影]
    G --> S[Sigmoid]
    U --> M((逐元素相乘))
    S --> M
    M --> Y[门控后的特征]
```

也就是，一条分支负责生成特征，另一条分支负责控制这些特征如何通过


门控机制与激活函数挺像的，SiLU 本身也有类似的思想，但是双分支门控机制可以使用两套独立的参数，更灵活

$$
h=\sigma(xW_g)\odot(xW_u)
$$
$W_g$ 就是门控的参数矩阵


#### GLU 

全称，Gated Linear Unit，即门控线性单元

数学定义
$$
\operatorname{GLU}(x)
=
(xW_u+b_u)
\odot
\sigma(xW_g+b_g)
$$
两个分支分别称为
* Up Projection 特征投影分支
* Gate Projection 门控投影分支


GLU 本身只负责生成门控后的中间特征，为了构成 Transformer 中的 FFN，还需要一个 Down Projection，将中间维度映射回隐藏维度

```mermaid
flowchart TD
    X["Input (B, T, d_model)"]

    X --> U["Up Projection"]
    X --> G["Gate Projection"]

    G --> S[Sigmoid]

    U --> M((Multiply))
    S --> M

    M --> D[Down Projection]
    D --> Y["Output (B, T, d_model)"]
```


#### SwiGLU 现代 LLM 的 FFN

SwiGLU 是现代许多 LLM 采用的前馈网络结构

数学公式
$$
\operatorname{FFN}_{\text{SwiGLU}}(x)
=\left[\operatorname{SiLU}(xW_g)\odot(xW_u)\right]W_d
$$
SiLU 激活函数可以让门控分支对特征执行
* 抑制
* 增强
* 符号翻转
* 接近 0 的关闭操作


### 现代 Transformer Block 的完整结构

```mermaid
flowchart TD
    X["Input Hidden States"] --> N1[RMSNorm]
    N1 --> A["Causal Self-Attention"]
    A --> R1((Add))
    X --> R1

    R1 --> N2[RMSNorm]
    N2 --> F["SwiGLU FFN"]
    F --> R2((Add))
    R1 --> R2

    R2 --> Y["Output Hidden States"]

    style N1 fill:#fef3c7,color:#92400e
    style N2 fill:#fef3c7,color:#92400e
    style A fill:#dbeafe,color:#1e40af
    style F fill:#dcfce7,color:#166534
```




## 现代位置编码 RoPE

原始 Transformer 中，我们通过将正弦位置编码与 Token Embedding 相加，为模型引入位置信息，但在现代 LLM 中，通常再采用这种方式，而是通过 RoPE 在 Attention 内部引入位置信息

要理解这种改变，我们首先要弄清楚两个问题
* 绝对位置与相对位置有什么区别
* 为什么可以直接在 Attention 内部引入位置信息


### 相对位置编码

原始 Transformer 使用的正弦位置编码就是一种绝对位置编码，其核心思想是为每个位置生成一个位置向量，然后让它与 Token Embedding 相加

绝对位置编码主要有两种实现方式
* 可学习的绝对位置编码
* 固定的正弦位置编码


相对位置对于语言建模是很重要的，语言种大量的语法关系，修饰关系和局部依赖关系，不会因为句子整体向后移动几个位置而发生根本改变


而Attention 本身就是在计算两个 Token 之间的关系，那么我们可以考虑直接在 Attention 中引入相对位置信息

原始注意力分数
$$
s_{ij}=\frac{q_ik_j^T}{\sqrt{d_k}}
$$
它主要表示内容相关性

一种最直接的改进方法是增加相对位置偏置
$$
s_{ij}=\frac{q_ik_j^T}{\sqrt{d_k}} + b_{j-i}
$$
最终 Attention 计算为
$$
a_{ij}
=
\operatorname{Softmax}_j
\left(
\frac{q_ik_j^T}{\sqrt{d_k}}
+b_{j-i}+M_{ij}
\right)
$$
```mermaid
flowchart TD
    Q[Query] --> S[Content Attention Score]
    K[Key] --> S

    I[Query Position i] --> R["Relative Position: j - i"]
    J[Key Position j] --> R

    R --> B[Relative Position Bias]

    S --> A((Add))
    B --> A
    M[Causal Mask] --> A

    A --> SM[Softmax]
    SM --> W[Attention Weights]

    V[Value] --> O[Weighted Sum]
    W --> O
```


### RoPE 旋转位置编码

关于位置编码，有几种思路
* 在输入层引入位置，然后正常计算 QKV
* 在注意力分数中引入位置

还有第三种，直接根据位置变换 Query 和 Key，使它们的内积天然具有相对位置性质

这就是 RoPE 的核心思想：根据 Token 所处的位置，对 Query 和 Key 向量进行不同角度的旋转，使注意力计算能够感知 Token 之间的相对位置

原始 Transformer 将位置编码直接加到 Token Embedding 上，而 RoPE 则作用于每一层 Attention 内部

```mermaid
flowchart TD
    X[Input Hidden States] --> Q[Query Projection]
    X --> K[Key Projection]
    X --> V[Value Projection]

    Q --> RQ[RoPE]
    K --> RK[RoPE]

    P[Position IDs] --> RQ
    P --> RK

    RQ --> A[Scaled Dot-Product Attention]
    RK --> A
    V --> A

    A --> O[Output Projection]
```

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
\\
\widetilde Q=\operatorname{RoPE}(Q)
\\
\widetilde K=\operatorname{RoPE}(K)
\\
O=\operatorname{Attention}(\widetilde Q,\widetilde K,V)
$$

#### 二维向量旋转

我们先假设一个 Query 向量只有两个维度，如果希望将这个向量逆时针旋转 $\theta$ 角度，只需要乘以一个旋转矩阵
$$
\begin{bmatrix}
\cos\theta&-\sin\theta\\
\sin\theta&\cos\theta
\end{bmatrix}
$$

旋转后的向量为
$$
\begin{cases}
x_1'=x_1\cos\theta-x_2\sin\theta\\
x_2'=x_1\sin\theta+x_2\cos\theta
\end{cases}
$$
旋转具有两个重要性质
* 向量的长度不变
* 两个向量同时旋转相同角度，它们之间的夹角和内积保持不变


#### 旋转如何表示位置？

对于位置 m 的 Token
$$
\theta_m = mw
$$
其中 $w$ 是每移动一个位置所增加的旋转角度，也称为旋转频率

于是，假设 Query 位于位置 m，Key 位于 n
分别进行旋转
$$
\widetilde q_m=R(m\omega)q_m
\\ \widetilde k_n=R(n\omega)k_n
$$
计算旋转轴的内积
$$
\widetilde q_m^T\widetilde k_n
=
q_m^TR((n-m)\omega)k_n
$$
也就是，虽然 Q 和 K 分别按照绝对位置进行旋转，但计算内积时，位置相关的旋转角度只取决于两者的相对位置 $n-m$


#### 高维向量的旋转

每个 Attention Head 的 Query 和 Key 都是 64 维向量，RoPE 的解决方法是，将高维向量划分成多个二维子空间，每个子空间独立进行旋转

每个二维子空间设置不同的旋转频率，从而进行有效区分
$$
\omega_k=\frac{1}{10000^{2k/d_h}}
$$

至此，RoPE 的整个工作过程可以归纳为

```mermaid
flowchart TD
    P[Token Position] --> F[计算不同旋转频率]
    F --> C[计算 Sin 和 Cos]

    Q[Query] --> G1[划分二维子空间]
    K[Key] --> G2[划分二维子空间]

    C --> R1[旋转 Query]
    C --> R2[旋转 Key]

    G1 --> R1
    G2 --> R2

    R1 --> A[计算 Attention Score]
    R2 --> A

    A --> S[Softmax]
    S --> O[加权聚合 Value]
```



### ALiBi

这是另一种相对位置机制，不过用的不如 RoPE 广泛

它和 RoPE 思路不同，它直接在 Attention Score 中加入与位置相关的线性惩罚项
$$
s_{ij}
=
\frac{q_i^Tk_j}{\sqrt{d_h}}
-
m_h(i-j)
$$
### RoPE 的长上下文扩展机制

现代大语言模型的上下文窗口已经从几千 Token 扩展到了几十万甚至上百万的 Token，这是怎么做到的？

直接修改配置`max_seq_len`吗？

从数学角度上讲，RoPE 完全可以计算这些位置的旋转角度，但是能够计算位置编码，不代表模型能够有效理解这个位置


对于 RoPE，模型在训练时只接触过有限范围的相对位置及其旋转组合，当相对距离远远超出训练范围时，Attention 就可以遇到不熟悉的位置关系，导致模型性能下降

这属于 分布外泛化 问题


#### 长上下文扩展的基本思路

既然模型不熟悉超过训练范围的旋转角度，那么我们能够对位置或旋转角度进行调整，使扩展你后的位置编码更加接近训练时的分布？

这就是大多数 RoPE 扩展技术的基本思路

基于两个核心公式
$$
\omega_k=\theta^{-2k/d_h}
\\ \phi_{p,k}=p\omega_k
$$
可以发现，主要有两个主要的调整方向
* 调整旋转频率 $w_k$
* 调整位置索引 $p$


#### Position Interpolation 位置插值

假设原始上下文长度为 4096，希望扩展到 32768，扩展倍数为 8

Position Interpolation 的做法是将位置索引除以扩展倍数，这样就可以将原本 32768 个位置压缩到 4096 的位置尺度内


它的缺点也很明显，相邻 token 的位置差缩小了，可能损害模型对局部位置关系的分辨能力

这就引出了 NTK-aware Scaling


#### NTK-aware Scaling

核心思想：不对所有旋转频率进行相同程度的压缩，而是尽可能地保留高频信息，更多地调整低频信息

高频分量旋转得快，对较短的位置变化更加敏感；低频分量旋转得慢，能够在更大的位置范围内表达变化

Position Interpolation 会同时压缩高频和低频，而 NTK-aware Scaling 采用非均匀的频率调整

一种常见的 NTK-Scaling 形式是调整 RoPE 的基础频率参数 `rope_theta`




#### YaRN

根据不同频率分量的特点，采用不同的扩展策略，而不是简单地统一调整

```mermaid
flowchart TD
    A[YaRN] --> B[频率分段调整]
    A --> C[Attention Scaling]

    B --> D[保留高频]
    B --> E[平滑过渡中频]
    B --> F[压缩低频]

    D --> G[兼顾局部与长距离位置关系]
    E --> G
    F --> G

    C --> H[调整注意力分布]
```



>长上下文也不止是位置编码问题，计算复杂度也是疯狂增加，还需要各方面共同支持


## 现代 Attention 机制


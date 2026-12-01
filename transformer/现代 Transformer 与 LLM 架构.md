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

**适用场景**，Decoder-only 擅长提取输入文本的上下文语义表示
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















# Transformer 实验：英译中

本实验用 PyTorch 的 `torch.nn.Transformer` 从零训练英译中模型。PyTorch 提供编码器和解码器，本项目负责分词、词嵌入、可学习位置编码、中文词表输出和训练。

## 目录结构

```text
translation/
├── config.py                     # 模型参数、训练参数、路径和设备
├── data/
│   ├── corpus.en                 # 保留的英文原始语料，本流程不读取
│   ├── corpus.ch                 # 保留的中文原始语料，本流程不读取
│   └── json/
│       ├── train.json            # 训练集
│       ├── dev.json              # 验证集：比较 BLEU、选择最佳权重
│       └── test.json             # 测试集：最后单独评估
├── model/
│   └── tf_model.py               # 词嵌入、位置编码、nn.Transformer、输出层
├── tokenizer/
│   ├── eng.model                 # 英文 SentencePiece 模型
│   └── chn.model                 # 中文 SentencePiece 模型
├── tools/
│   └── data_loader.py            # 读取 JSON、分词、截断、组批及填充
├── weights/
│   ├── torch_transformer.pth     # 按验证集 BLEU 选出的最佳权重
│   └── torch_transformer.last.pth # 最近一次训练的续训检查点
├── main.py                       # 训练、验证、测试
└── translate.py                  # 贪心解码与交互式翻译
```


## 数据

JSON 中每条记录是 `[英文句子, 中文句子]`

* `train.json` 一共 176943 对
* `dev.json`，一共 25278 对
* `test.json`，一共 50556 对


## SentencePiece

负责将 Token 转换为 Token ID
Transformer 接收数字 ID，也逐个预测数字 ID，所以读入英文和输出中文时都需要它。

`eng.model`，SentencePiece 分词模型，将英文句子切成子词，并转换成英文 Token ID，送给编码器
`chn.model`训练时把中文译文转成 Token ID，翻译时把模型生成的 ID 还原成中文


运行这个命名可以进行分词器训练，默认只使用 `train.py`训练中英文分词器

```bash
uv run python transformer/translation/tokenizer/train_tokenizer.py
```



## BLEU

BLEU 是衡量机器翻译结果和人工参考译文有多接近的指标，通常用 0～100 分表示。在同一测试集、同一评分设置下，分数越高，说明模型译文与参考译文的用词和局部语序越接近。

它主要看两件事：

* 片段重合：比较单个词和连续的词组，通常比较 1 到 4 个词长的片段。比如参考译文是“我喜欢吃苹果”，模型输出“我喜欢苹果”，有不少字重合，但“喜欢吃”“吃苹果”等片段就对不上。
* 长度惩罚：如果模型整体翻得过短，比如很多句子只翻出前半句，分数会被压低


## Adam 和 Noam 调度

 - 前 10,000 次参数更新：学习率从接近 0 线性升高。按每轮 5,530 批算，到第 2 轮后段达到峰值。
 - 10,000 步之后：按 1/√(步数) 衰减

优化器根据损失函数去修改模型权重。Adam，目前最流行、最万能的优化器。它不仅记录了坡度，还记录了历史坡度的大小，给每个参数自适应地调整不同的学习率。在 Transformer 等 NLP 模型中非常常用。

Noam 调度：先线性预热（Warmup），再按步数的平方根倒数进行衰减


## 运行

在仓库根目录执行。依赖由根目录的 `pyproject.toml` 管理；尚未安装时先执行 `uv sync`。

```powershell
# 训练
uv run python transformer/translation/main.py

# 用保存的最佳权重评估测试集
uv run python transformer/translation/main.py --evaluate

# 翻译指定文本；不传文本则进入交互模式，留空退出
uv run python transformer/translation/translate.py "How are you today?"
```


## 翻译逻辑

英文文本 -> Token ID -> 逐步生成中文 Token ID -> 中文文本

 1. 加载模型：读取中英文 SentencePiece 分词器和验证 BLEU 最佳的权重，调用 model.eval() 关闭 Dropout。
 2. 处理英文：`encode_sentence()` 把英文转成 token ID，加上 BOS（句首）和 EOS（句尾），再交给 `_encode()`。英文只编码一次。
 3. 逐步生成中文：`model.greedy()` 从 [BOS] 开始，每次把已经生成的中文前缀和英文编码结果交给 `_decode()`，取最后一个位置分数最高的 token，接到前缀后面。遇到 EOS 或达到长度上限就停止。
 4. 还原文本：`greedy_translate()` 去掉 EOS 及其后的内容，用 chn.model 把中文 ID 转回文字。



## 全量测试结果

使用按验证集 BLEU 选出的 `torch_transformer.pth`，在 `test.json` 的全部 50,556 个句对上评估。译文使用贪心解码生成，最多生成 60 个 token；BLEU 使用 SacreBLEU 2.5.1 的 `zh` 分词配置。

| 指标 | 结果 |
| --- | --- |
| BLEU | 21.12 |
| 测试损失（非填充 token 的平均交叉熵） | 4.2915 |
| 评估耗时 | 约 1 小时 36 分钟 |


结果其实不理想，经过分析
* 数据集有问题，单单训练集第一条就有语义错配，译文的原文不匹配，然后英文还存在一定的乱码
* 长句可能被 60 token 的上限截断
* 解码策略：当前是 贪心解码，可以尝试 束搜索
* 也有可能是训练轮数太少太少，只有五轮的原因，没办法时间太长了





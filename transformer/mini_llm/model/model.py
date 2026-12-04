import torch
import torch.nn as nn

from .config import ModelConfig
from .transformer import TransformerBlock
from .rotary_embedding import RotaryEmbedding


# 仅解码器语言模型：将 token ID 映射为逐位置的词表分数
class DecoderOnlyLLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.config = config

        # 词嵌入表：每个词表 ID 对应一个 hidden_size 维的可学习向量。
        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size
        )

        # 每层有独立参数；ModuleList 将它们注册为子模块，供优化器和 state_dict 使用。
        self.layers = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.num_hidden_layers)
        ])

        # 最后一层的残差输出先做 RMSNorm，再送入词表投影。
        self.norm = nn.RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps
        )

        # 无偏置的语言模型输出层：把每个位置的隐藏向量映射成 vocab_size 个分数。
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False
        )

        # 权重绑定：两个模块引用同一个参数，反向传播时梯度汇入该参数。
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # 旋转位置编码
        self.rotary_emb = RotaryEmbedding(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:

        # input_ids 形状为 [批大小, 序列长度]，每个元素是一个词表索引。
        batch_size, seq_len = input_ids.shape

        if seq_len > self.config.max_seq_len:
            raise ValueError(
                "Sequence length exceeds max_seq_len"
            )

        # 未传位置编号时，每条序列都从 0 开始编号；由一行编号扩展到整个批次。
        if position_ids is None:
            position_ids = torch.arange(
                seq_len,
                device=input_ids.device
            ).unsqueeze(0).expand(batch_size, -1)

        # 查表后得到 [批大小, 序列长度, 隐藏维度]。
        x = self.embed_tokens(input_ids)

        # 所有 Transformer 层共享旋转参数
        position_embeddings = self.rotary_emb(
            x, position_ids
        )

        # 各层顺序更新隐藏状态
        for layer in self.layers:
            x = layer(
                x,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask
            )

        # 在最后一个维度上归一化，保留批次和序列维度。
        x = self.norm(x)

        # 预期输出形状为 [批大小, 序列长度, 词表大小]，返回未做 softmax 的 logits。
        return self.lm_head(x)
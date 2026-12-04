# Transformer Block
import torch
import torch.nn as nn

from .config import ModelConfig
from .attention import Attention
from .feed_forward import FeedForward


# 使用预归一化（Pre-Norm）的解码器块：注意力和前馈子层各有一条残差连接。
class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        # 注意力只读取归一化后的输入；原始输入沿残差支路直接传递。
        self.input_norm = nn.RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps
        )

        self.attention = Attention(config)

        # 这里的归一化用在前馈子层之前，处理的是注意力残差相加后的结果。
        self.post_attention_norm = nn.RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps
        )

        self.ffn = FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor], # 位置编码
        attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:

        # 注意力负责在 token 之间交换信息；旋转参数和掩码仅传给注意力子层。
        # 子层输出须与 x 同为 [批大小, 序列长度, 隐藏维度]，才能按元素相加。
        x = x + self.attention(
            self.input_norm(x),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask
        )

        # 前馈网络独立变换每个 token 的特征，再加回上一子层留下的残差状态。
        x = x + self.ffn(
            self.post_attention_norm(x)
        )

        return x
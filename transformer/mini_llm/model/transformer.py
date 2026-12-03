# Transformer Block
import torch
import torch.nn as nn

from .config import ModelConfig
from .attention import Attention
from .feed_forward import FeedForward


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.input_norm = nn.RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps
        )

        self.attention = Attention(config)

        self.post_attention_norm = nn.RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps
        )

        self.ffn = FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:

        # Attention Sublayer
        x = x + self.attention(
            self.input_norm(x),
            position_ids=position_ids,
            attention_mask=attention_mask
        )

        # FFN Sublayer
        x = x + self.ffn(
            self.post_attention_norm(x)
        )

        return x
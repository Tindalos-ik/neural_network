import torch
import torch.nn as nn

from .config import ModelConfig
from .transformer import TransformerBlock


class DecoderOnlyLLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.config = config

        # Token Embedding
        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size
        )

        # Transformer Blocks
        self.layers = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.num_hidden_layers)
        ])

        # Final RMSNorm
        self.norm = nn.RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps
        )

        # Language Modeling Head
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False
        )

        # Weight Tying
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:

        batch_size, seq_len = input_ids.shape

        if seq_len > self.config.max_seq_len:
            raise ValueError(
                "Sequence length exceeds max_seq_len"
            )

        if position_ids is None:
            position_ids = torch.arange(
                seq_len,
                device=input_ids.device
            ).unsqueeze(0).expand(batch_size, -1)

        # Token Embedding
        x = self.embed_tokens(input_ids)

        # Transformer Blocks
        for layer in self.layers:
            x = layer(
                x,
                position_ids=position_ids,
                attention_mask=attention_mask
            )

        # Final RMSNorm
        x = self.norm(x)

        # LM Head
        return self.lm_head(x)
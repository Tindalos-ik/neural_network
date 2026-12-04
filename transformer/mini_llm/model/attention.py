import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .rotary_embedding import apply_rotary_pos_emb


# 分组查询注意力（GQA）：同一组内的多个查询头共享对应的 K 和 V。
class Attention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = config.num_key_value_groups

        self.head_dim = config.head_dim

        # Q 投影为每个查询头生成 head_dim 个特征；K、V 的输出宽度按 K/V 头数计算。
        self.q_proj = nn.Linear(
            config.hidden_size,
            self.num_heads * self.head_dim,
            bias=False
        )

        self.k_proj = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=False
        )

        self.v_proj = nn.Linear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=False
        )

        # 拼接查询头的注意力结果后，投影回隐藏维度，以便 Transformer 块做残差相加。
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            bias=False
        )

    # attention_mask 使用 SDPA 语义：布尔 True 表示可见，浮点值作为分数偏置。
    # 形状需能广播到 [B, H_q, T, T]，如逐批次的键掩码使用 [B, 1, 1, T]。
    def forward(
        self,
        x: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:

        batch_size, seq_len, _ = x.shape

        # QKV 投影
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 拆分头维并转置
        q = q.view(
            batch_size,
            seq_len,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        k = k.view(
            batch_size,
            seq_len,
            self.num_key_value_heads,
            self.head_dim
        ).transpose(1, 2)

        v = v.view(
            batch_size,
            seq_len,
            self.num_key_value_heads,
            self.head_dim
        ).transpose(1, 2)

        # RoPE
        cos, sin = position_embeddings

        q, k = apply_rotary_pos_emb(
            q, k, cos, sin
        )

        # 无额外掩码时直接走 SDPA 的因果路径；否则先把两种约束合并。
        if attention_mask is not None:
            causal_mask = torch.ones(
                (seq_len, seq_len), dtype=torch.bool, device=q.device
            ).tril_()
            if attention_mask.dtype == torch.bool:
                attention_mask = attention_mask & causal_mask
            else:
                attention_mask = attention_mask.masked_fill(~causal_mask, float("-inf"))

        attended = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            is_causal=attention_mask is None,
            enable_gqa=self.num_key_value_groups > 1,
        )

        # [B, H_q, T, D] → [B, T, H_q * D]，再投影回残差流的隐藏维度。
        attended = attended.transpose(1, 2).reshape(
            batch_size, seq_len, self.num_heads * self.head_dim
        )
        return self.o_proj(attended)
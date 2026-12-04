import torch
import torch.nn as nn

from .config import ModelConfig


# 旋转位置编码（RoPE）：先由位置编号计算旋转角度，再将旋转应用到 Q 和 K。
class RotaryEmbedding(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        # 头内每对特征共用一个角频率。第 i 对的频率为 theta ** (-2i / head_dim)，
        # 因此这里只生成 head_dim / 2 个频率；theta 越大，靠后的频率衰减越快。
        inv_freq = 1.0 / (
            config.rope_theta ** (
                torch.arange(
                    0,
                    config.head_dim,
                    2,
                    dtype=torch.float32
                ) / config.head_dim
            )
        )

        # 注册为缓冲区而不是参数，使其随模块迁移设备；由配置可重算，无须写入 checkpoint。
        self.register_buffer(
            "inv_freq",
            inv_freq,
            persistent=False
        )

    # 这里只生成由固定频率和位置编号确定的三角函数值，不记录梯度。
    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:

        # 位置编号 [B, T] 扩为 [B, T, 1]，与频率向量广播相乘，
        # 得到每个 token、每个特征对的旋转角度 [B, T, head_dim / 2]。
        freqs = (
            position_ids.float().unsqueeze(-1)
            * self.inv_freq.float()
        )

        # rotate_half 将头内前后两半的同索引特征配对，所以把角度向量复制到两半。
        emb = torch.cat((freqs, freqs), dim=-1)

        # 角度和三角函数使用 float32 计算，最后把结果转换成 x 的 dtype。
        cos = emb.cos()
        sin = emb.sin()

        return cos.to(x.dtype), sin.to(x.dtype) # 使用 FP32 计算 sin 和 cos


# 对二维配对 (x1, x2) 施加 90° 旋转，得到 (-x2, x1)。
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)

    return torch.cat((-x2, x1), dim=-1)


# 把同一位置的旋转施加到 Q、K；值向量 V 不参与位置旋转。
def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:

    # 转成 Q/K 投影的 dtype，避免 autocast 下 FP32 的三角函数值提升 Q/K 精度。
    # 将 [B, T, D] 变为 [B, 1, T, D]，沿头维广播；Q、K 的头数可以不同。
    cos = cos.unsqueeze(1).to(q.dtype)
    sin = sin.unsqueeze(1).to(q.dtype)

    # 二维旋转等于原向量乘以 cos，再加上 90° 旋转后的向量乘以 sin。
    q_embed = q * cos + rotate_half(q) * sin
    k_embed = k * cos + rotate_half(k) * sin

    return q_embed, k_embed
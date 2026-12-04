import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig

# SwiGLU 前馈网络
class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        # 门控分支：先升维，再用 SiLU 生成逐特征的调制系数
        self.gate_proj = nn.Linear(
            config.hidden_size,
            config.intermediate_size,
            bias=False
        )

        # 内容分支：独立升维到相同宽度
        self.up_proj = nn.Linear(
            config.hidden_size,
            config.intermediate_size,
            bias=False
        )

        # 将门控后的中间特征投影回隐藏维度，保持输入与输出形状一致。
        self.down_proj = nn.Linear(
            config.intermediate_size,
            config.hidden_size,
            bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [批大小, 序列长度, 隐藏维度]。
        # 两条升维分支都只作用在最后一维；分支结果按元素相乘后再降维。
        return self.down_proj(
            F.silu(self.gate_proj(x))
            * self.up_proj(x)
        )
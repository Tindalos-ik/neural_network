from dataclasses import dataclass


# 集中定义模型各层共享的尺寸和超参数，并在实例化时检查它们是否兼容。
@dataclass
class ModelConfig:
    # 词表大小：同时决定词嵌入表的行数和输出 logits 的最后一维。
    vocab_size: int = 32000

    # hidden_size 是层间传递的隐藏维度；intermediate_size 是前馈网络的内部宽度。
    # num_hidden_layers 决定堆叠多少个相互独立的 Transformer 块。
    hidden_size: int = 512
    intermediate_size: int = 1536
    num_hidden_layers: int = 6

    # 分组查询注意力（GQA）：多个查询头共享一个键头和一个值头。
    num_attention_heads: int = 8
    num_key_value_heads: int = 2

    # max_seq_len 限制单次输入的 token 数；rope_theta 是旋转位置编码的频率基数。
    max_seq_len: int = 2048
    rope_theta: float = 10000.0 

    # RMSNorm 分母中的数值稳定项，避免均方根接近零时除以零。
    rms_norm_eps: float = 1e-6

    # 是否让输入词嵌入与输出词表投影共用同一个权重参数。
    tie_word_embeddings: bool = False

    # 每个注意力头的特征维度；Q、K、V 使用相同的头维度。
    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    # 每个 K/V 头服务的查询头数量；默认 8 个查询头分给 2 个 K/V 头，每组 4 个。
    @property
    def num_key_value_groups(self) -> int:
        return (
            self.num_attention_heads
            // self.num_key_value_heads
        )

    def __post_init__(self):
        # 先检查尺寸为正，再执行取模和整除，避免以零作为除数。
        dimensions = (
            self.vocab_size,
            self.hidden_size,
            self.intermediate_size,
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.max_seq_len
        )

        if any(value <= 0 for value in dimensions):
            raise ValueError("Model dimensions must be positive")

        # 隐藏维度必须能完整拆成等宽的查询头，不能靠整数除法截断。
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                "hidden_size must be divisible by "
                "num_attention_heads"
            )

        # 查询头数必须能被 K/V 头数整除，保证每组分配到相同数量的查询头。
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by "
                "num_key_value_heads"
            )

        # RoPE 在头内对成对的特征做二维旋转，因此头维度必须为偶数。
        if self.head_dim % 2 != 0:
            raise ValueError(
                "head_dim must be even for RoPE"
            )

        if self.rms_norm_eps <= 0 or self.rope_theta <= 0:
            raise ValueError(
                "rms_norm_eps and rope_theta must be positive"
            )
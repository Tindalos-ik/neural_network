from dataclasses import dataclass


@dataclass
class ModelConfig:
    # Vocabulary
    vocab_size: int = 32000

    # Transformer
    hidden_size: int = 512
    intermediate_size: int = 1536
    num_hidden_layers: int = 6

    # Attention
    num_attention_heads: int = 8
    num_key_value_heads: int = 2

    # Position Encoding
    max_seq_len: int = 2048
    rope_theta: float = 10000.0 

    # Normalization
    rms_norm_eps: float = 1e-6

    # Weight Tying
    tie_word_embeddings: bool = False

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_key_value_groups(self) -> int:
        return (
            self.num_attention_heads
            // self.num_key_value_heads
        )

    def __post_init__(self):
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

        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                "hidden_size must be divisible by "
                "num_attention_heads"
            )

        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by "
                "num_key_value_heads"
            )

        if self.head_dim % 2 != 0:
            raise ValueError(
                "head_dim must be even for RoPE"
            )

        if self.rms_norm_eps <= 0 or self.rope_theta <= 0:
            raise ValueError(
                "rms_norm_eps and rope_theta must be positive"
            )
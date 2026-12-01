import math

import torch
from torch import nn


class TorchTranslationModel(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, pad_idx, d_model=512, nhead=8,
                 num_layers=6, d_ff=2048, dropout=0.1, max_len=256):
        super().__init__()
        self.pad_idx = pad_idx
        self.max_len = max_len
        self.embedding_scale = math.sqrt(d_model) # 缩放词嵌入，避免 softmax 过大
        self.src_embed = nn.Embedding(src_vocab, d_model)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model)
        self.embedding_dropout = nn.Dropout(dropout)

        # 固定的 sin/cos 位置编码
        positions = torch.arange(max_len).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        angles = positions * frequencies
        position = torch.empty(max_len, d_model)
        position[:, 0::2] = angles.sin()
        position[:, 1::2] = angles[:, :d_model // 2].cos()
        self.register_buffer('position', position, persistent=False)

        # Pre-LN：先归一化，再执行注意力或前馈子层，最后与原输入相加。
        self.transformer = nn.Transformer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff, dropout=dropout,
            num_encoder_layers=num_layers, num_decoder_layers=num_layers,
            batch_first=True, norm_first=True, layer_norm_eps=1e-6,
        )
        self.output = nn.Linear(d_model, tgt_vocab)

        # 内置 Transformer 已做 Xavier 初始化。补上外围权重，并把合并存储的
        # Q/K/V 各自按独立矩阵初始化
        for layer in (self.src_embed, self.tgt_embed, self.output):
            nn.init.xavier_uniform_(layer.weight)
        with torch.no_grad():
            for layer in self.transformer.modules():
                if isinstance(layer, nn.MultiheadAttention):
                    for weight in layer.in_proj_weight.chunk(3, dim=0):
                        nn.init.xavier_uniform_(weight)

    def _with_position(self, embeddings, tokens):
        # [seq_len, d_model] 在批次维广播；与参考实现一样先缩放词嵌入再相加。
        x = embeddings(tokens) * self.embedding_scale
        return self.embedding_dropout(x + self.position[:tokens.size(1)])

    def _encode(self, src):
        # True 表示 PAD，编码器自注意力和解码器交叉注意力都跳过这些位置。
        src_padding = src.eq(self.pad_idx)
        memory = self.transformer.encoder(
            self._with_position(self.src_embed, src), src_key_padding_mask=src_padding,
        )
        return memory, src_padding

    def _decode(self, tgt, memory, src_padding):
        # 上三角的 True 屏蔽未来 token；目标端自注意力也要跳过 PAD。
        length = tgt.size(1)
        causal = torch.ones((length, length), dtype=torch.bool, device=tgt.device).triu_(1)
        return self.transformer.decoder(
            self._with_position(self.tgt_embed, tgt), memory, tgt_mask=causal,
            tgt_key_padding_mask=tgt.eq(self.pad_idx),
            memory_key_padding_mask=src_padding,
        )

    def forward(self, src, tgt):
        """返回 [batch, tgt_len, tgt_vocab] 的 logits，供交叉熵使用。"""
        memory, src_padding = self._encode(src)
        return self.output(self._decode(tgt, memory, src_padding))

    @torch.inference_mode()
    def greedy(self, src, bos_id, eos_id, max_new_tokens):
        """英文只编码一次，中文从 BOS 开始逐步选择分数最高的 token。"""
        memory, src_padding = self._encode(src)
        steps = min(max_new_tokens, self.max_len)
        tokens = src.new_full((src.size(0), steps + 1), bos_id)
        finished = src.new_zeros(src.size(0), dtype=torch.bool)
        for step in range(steps):
            hidden = self._decode(tokens[:, :step + 1], memory, src_padding)
            # 只投影最后一个位置，不生成 PAD 或 BOS；取 argmax 不需要 softmax。
            logits = self.output(hidden[:, -1])
            logits[:, self.pad_idx] = logits[:, bos_id] = -torch.inf
            next_token = logits.argmax(dim=-1)
            tokens[:, step + 1] = next_token.masked_fill(finished, eos_id)
            finished |= next_token.eq(eos_id)
            if finished.all():
                return tokens[:, 1:step + 2]
        return tokens[:, 1:]

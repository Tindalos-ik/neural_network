"""英译中实验配置。默认路径以本文件所在目录为准。"""

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
# 训练、验证和测试分别读取 data/json 下的 train.json、dev.json 和 test.json。
DATA_DIR = ROOT / 'data' / 'json'
TOKENIZER_DIR = ROOT / 'tokenizer'
# 评估和翻译加载最佳权重；训练从同名的 .last.pth 恢复进度。
CHECKPOINT = ROOT / 'weights' / 'torch_transformer.pth'
# CUDA 可用时使用默认 GPU，否则在 CPU 上运行同一套代码。
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 词表大小和特殊标记 ID 由分词器提供，不在这里硬编码。
MODEL_OPTIONS = {
    # 注意力头平分特征维度，因此 d_model 必须能被 nhead 整除。
    'd_model': 512,
    'nhead': 8,
    # num_layers 分别用于编码器和解码器；d_ff 是各层内部前馈网络的宽度。
    'num_layers': 6,
    'd_ff': 2048,
    # Dropout 仅在训练时生效，验证和翻译时由 eval() 关闭。
    'dropout': 0.1,
    'max_len': 256,  # 编码后的句长a上限，包含 BOS 和 EOS。
}

# 批量大小、总轮数和学习率预热步数。
BATCH_SIZE = 16
EPOCHS = 8  # 目标总轮数；续训到第 10 轮就改为 10
RESUME_TRAINING = True  # 如果有上一轮的训练状态就接着跑；设为 False 则从头训练。
NOAM_WARMUP_STEPS = 10_000  # 按参数更新次数计数，不是按轮数。
MAX_NEW_TOKENS = 60  # 贪心解码最多生成多少个 token（不含 BOS）

"""将 JSON 英中句对编码并组批为 [batch, seq_len]。"""

import json

import sentencepiece as spm
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


def load_tokenizers(directory):
    """加载参考项目的 SentencePiece 模型，不需要 .vocab 文件。"""
    # 由 Python 读取文件，避免 Windows 上原生接口无法打开含中文的路径。
    english = spm.SentencePieceProcessor(model_proto=(directory / 'eng.model').read_bytes())
    chinese = spm.SentencePieceProcessor(model_proto=(directory / 'chn.model').read_bytes())
    # 两种语言可使用不同词表，但模型用同一个 PAD ID 构造源端和目标端掩码。
    if english.pad_id() < 0 or english.pad_id() != chinese.pad_id():
        raise ValueError('英、中分词模型必须使用相同的 PAD ID')
    return english, chinese


def encode_sentence(tokenizer, text, max_length):
    """返回一维 LongTensor，内容是 [BOS, 正文子词 ID, EOS]。"""
    # max_length 包含两个边界标记；只截断正文，避免把 EOS 截掉。
    pieces = tokenizer.encode(text, out_type=int)[:max_length - 2]
    return torch.tensor([tokenizer.bos_id(), *pieces, tokenizer.eos_id()], dtype=torch.long)


class TranslationDataset(Dataset):
    """一个样本是一对英文和中文；取样时才分词，不提前填充整个数据集。"""

    def __init__(self, path, english, chinese, max_length):
        # 每条记录为 [英文句子, 中文句子]；BLEU 使用未截断的中文原文。
        with path.open(encoding='utf-8') as file:
            self.pairs = json.load(file)
        self.english = english
        self.chinese = chinese
        self.max_length = max_length

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        # 英中使用各自的分词模型。额外返回原中文，给评估阶段作为参考译文。
        source, target = self.pairs[index]
        return (encode_sentence(self.english, source, self.max_length),
                encode_sentence(self.chinese, target, self.max_length), target)

    def collate(self, samples):
        """将若干样本合并为两个 [batch, seq_len] 张量和一组中文参考译文。"""
        # 英文和中文各自对齐到批内最长句，两个 seq_len 不必相同。
        # 只在序列右侧补 PAD，模型根据这些位置构造注意力掩码。
        source, target, references = zip(*samples)
        pad = self.english.pad_id()
        return (pad_sequence(source, batch_first=True, padding_value=pad),
                pad_sequence(target, batch_first=True, padding_value=pad), references)

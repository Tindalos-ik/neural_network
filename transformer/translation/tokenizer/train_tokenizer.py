"""用 SentencePiece 为英译中项目分别训练英文和中文 BPE 分词器。"""

import json
import os
from pathlib import Path

import sentencepiece as spm

TOKENIZER_DIR = Path(__file__).resolve().parent
TRAIN_DATA = TOKENIZER_DIR.parent / 'data' / 'json' / 'train.json'
OUTPUT_DIR = TOKENIZER_DIR


def train_tokenizer(sentences, name, character_coverage):
    # BPE 将常见的相邻片段合并成子词。SentencePiece 会同时生成 .model 和 .vocab。
    spm.SentencePieceTrainer.train(
        sentence_iterator=sentences,
        model_prefix=name,
        model_type='bpe',
        vocab_size=32_000,
        character_coverage=character_coverage,
        pad_id=0,  # 补齐
        unk_id=1,  # 未知
        bos_id=2,  # 句首
        eos_id=3,  # 句尾
    )


def main():
    # 只用训练集建词表，避免将验证集或测试集的信息带进分词器。
    with TRAIN_DATA.open(encoding='utf-8') as source:
        pairs = json.load(source)

    # 用相对前缀确保 SentencePiece 在 Windows 中文路径下也能写文件。
    OUTPUT_DIR.mkdir(exist_ok=True)
    os.chdir(OUTPUT_DIR)
    train_tokenizer((en for en, _ in pairs), 'eng', character_coverage=1.0)
    train_tokenizer((zh for _, zh in pairs), 'chn', character_coverage=0.9995)
    print(f'分词模型和词表已保存到：{OUTPUT_DIR}')


if __name__ == '__main__':
    main()

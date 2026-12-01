"""加载训练权重，进行单句或交互式英译中。"""

import argparse
from pathlib import Path

import torch

import config
from model.tf_model import TorchTranslationModel
from tools.data_loader import encode_sentence, load_tokenizers


def load_checkpoint(path, english, chinese, device):
    """用训练时保存的结构参数恢复模型，再切换到指定设备的推理模式。"""
    # 先把权重读到 CPU，避免训练时所用的 GPU 在当前机器不可用。
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = TorchTranslationModel(
        english.get_piece_size(), chinese.get_piece_size(), english.pad_id(),
        **checkpoint['model_options'],
    )
    model.load_state_dict(checkpoint['state_dict'])
    # eval() 关闭 Dropout；greedy() 内部负责关闭梯度记录。
    return model.to(device).eval()


def greedy_translate(model, source, chinese, max_new_tokens):
    """训练验证和交互翻译共用解码逻辑，返回与输入顺序相同的中文字符串。"""
    eos_id = chinese.eos_id()
    generated = model.greedy(source, chinese.bos_id(), eos_id, max_new_tokens)
    sentences = []
    # 批内句子结束时间可能不同：只保留每句第一个 EOS 之前的子词 ID，再还原为文字。
    for tokens in generated.tolist():
        if eos_id in tokens:
            tokens = tokens[:tokens.index(eos_id)]
        sentences.append(chinese.decode(tokens))
    return sentences


def main():
    parser = argparse.ArgumentParser(description='用训练好的 Transformer 英译中')
    parser.add_argument('text', nargs='?', help='不提供文本时进入交互模式')
    parser.add_argument('--checkpoint', type=Path, default=config.CHECKPOINT, help='训练保存的权重文件')
    parser.add_argument('--tokenizer-dir', type=Path, default=config.TOKENIZER_DIR, help='SentencePiece 模型目录')
    args = parser.parse_args()

    english, chinese = load_tokenizers(args.tokenizer_dir)
    model = load_checkpoint(args.checkpoint, english, chinese, config.DEVICE)

    def translate(text):
        # 以已加载模型的位置表为句长上限；增加 batch 维后复用批量翻译接口。
        source = encode_sentence(english, text, model.max_len)
        return greedy_translate(model, source.unsqueeze(0).to(config.DEVICE),
                                chinese, config.MAX_NEW_TOKENS)[0]

    if args.text is not None:
        print(translate(args.text))
        return

    print('请输入英文句子，留空退出。')
    while True:
        try:
            text = input('English> ').strip()
        except EOFError:
            break
        if not text:
            break
        print(translate(text))


if __name__ == '__main__':
    main()

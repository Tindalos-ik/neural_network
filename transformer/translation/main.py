"""训练英译中模型，按验证集 BLEU 保存权重，或用测试集评估。"""

import argparse
from pathlib import Path

import torch
from sacrebleu.metrics import BLEU
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from model.tf_model import TorchTranslationModel
from tools.data_loader import TranslationDataset, load_tokenizers
from translate import greedy_translate, load_checkpoint


def make_loader(path, english, chinese, max_length, shuffle=False):
    """读取一个数据划分；仅训练集打乱，填充交给数据集的组批函数。"""
    dataset = TranslationDataset(path, english, chinese, max_length)
    return DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=shuffle,
                      collate_fn=dataset.collate)


def _noam_scheduler(optimizer, d_model):
    scale = d_model ** -0.5
    warmup_scale = config.NOAM_WARMUP_STEPS ** -1.5

    def multiplier(step):
        # LambdaLR 构造时传入 0；第一次参数更新用参考公式中的第 1 步。
        update = step + 1
        return scale * min(update ** -0.5, update * warmup_scale)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def run_epoch(loader, model, criterion, device, chinese, scheduler=None, *, desc):
    """跑完一个数据划分，返回按有效 token 平均的损失；仅评估时返回 BLEU。"""
    # 仅训练时传入调度器，并且每次参数更新才推进一次学习率。
    training = scheduler is not None
    optimizer = scheduler.optimizer if training else None
    model.train(training)
    total_loss = 0.0
    total_tokens = 0
    hypotheses, references = [], []
    with torch.set_grad_enabled(training), tqdm(loader, desc=desc, unit='批') as progress:
        for source, target, chinese_text in progress:
            source, target = source.to(device), target.to(device)
            # 例如 [BOS, 你, 好, EOS, PAD]：解码器输入去掉最后一列，
            # 标签去掉第一列，让每个位置学习预测下一个 token；PAD 不计入损失。
            decoder_input, labels = target[:, :-1], target[:, 1:]
            count = labels.ne(model.pad_idx).sum()
            if training:
                optimizer.zero_grad(set_to_none=True)
            # 模型给出 [B, T, V]，交叉熵要求类别 V 位于第 2 维，即 [B, V, T]。
            logits = model(source, decoder_input)
            loss = criterion(logits.transpose(1, 2), labels)
            if training:
                # 损失函数返回本批有效 token 的总和，先除以有效 token 数再反向传播。
                (loss / count).backward()
                # 记录本批实际使用的学习率；调度器随后准备下一批的学习率。
                batch_lr = optimizer.param_groups[0]['lr']
                optimizer.step()
                scheduler.step()
            else:
                # 上面的损失使用真实中文前缀；BLEU 则从 BOS 自回归生成，只输入英文。
                hypotheses.extend(greedy_translate(model, source, chinese, config.MAX_NEW_TOKENS))
                references.extend(chinese_text)
            total_loss += loss.item()
            total_tokens += count.item()
            # 用截至当前批次的有效 token 平均损失，跟本轮最终统计保持一致。
            stats = {'loss': f'{total_loss / total_tokens:.4f}'}
            if training:
                stats['lr'] = f'{batch_lr:.2e}'
            progress.set_postfix(stats, refresh=False)

    # 按有效 token 数加权，避免最后一个较小的批次获得同等权重。
    # BLEU 在全部译文上统一计算，不平均各批次 BLEU；zh 使用中文分词规则。
    bleu = None if training else BLEU(tokenize='zh').corpus_score(hypotheses, [references]).score
    return total_loss / total_tokens, bleu


def _save_checkpoint(path, state):
    # 先完整写入临时文件，再替换旧文件；写入中断不会损坏上一份检查点。
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description='训练或评估 PyTorch 英译中模型')
    parser.add_argument('--data-dir', type=Path, default=config.DATA_DIR, help='存放数据集 JSON 的目录')
    parser.add_argument('--tokenizer-dir', type=Path, default=config.TOKENIZER_DIR, help='SentencePiece 模型目录')
    parser.add_argument('--checkpoint', type=Path, default=config.CHECKPOINT, help='权重保存或加载路径')
    parser.add_argument('--epochs', type=int, default=config.EPOCHS, help='目标总轮数（包含已完成的轮数）')
    parser.add_argument('--evaluate', action='store_true', help='加载权重，在 test.json 上评估')
    args = parser.parse_args()

    device = config.DEVICE
    english, chinese = load_tokenizers(args.tokenizer_dir)
    pad = english.pad_id()
    # 先累加各批损失再统一求均值，同时让训练按该批的有效 token 数归一化。
    criterion = nn.CrossEntropyLoss(ignore_index=pad, reduction='sum')

    if args.evaluate:
        # 测试集不参与选权重；按已保存模型的位置表上限截断，避免与当前配置不一致。
        model = load_checkpoint(args.checkpoint, english, chinese, device)
        test = make_loader(args.data_dir / 'test.json', english, chinese, model.max_len)
        loss, bleu = run_epoch(test, model, criterion, device, chinese, desc='测试')
        print(f'测试损失: {loss:.4f} | BLEU: {bleu:.2f}')
        return

    # 最佳权重用于评估和翻译；.last 保留最新的训练进度，哪怕这轮 BLEU 没有提升。
    latest = args.checkpoint.with_name(f'{args.checkpoint.stem}.last{args.checkpoint.suffix}')
    checkpoint = None
    if config.RESUME_TRAINING and latest.is_file():
        checkpoint = torch.load(latest, map_location='cpu', weights_only=True)

    options = config.MODEL_OPTIONS if checkpoint is None else checkpoint['model_options']
    completed_epoch = 0 if checkpoint is None else checkpoint['epoch']
    if checkpoint is not None and completed_epoch >= args.epochs:
        print(f'已完成 {completed_epoch} 轮，达到目标 {args.epochs} 轮。提高 EPOCHS 后可继续训练。')
        return
    model = TorchTranslationModel(english.get_piece_size(), chinese.get_piece_size(), pad, **options).to(device)
    # LambdaLR 用公式乘以基准 lr；取 1.0 对应参考项目的 Noam factor=1。
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = _noam_scheduler(optimizer, options['d_model'])
    best_bleu = -1.0
    if checkpoint is not None:
        model.load_state_dict(checkpoint['state_dict'])
        # 同时恢复 Adam 动量和 Noam 步数，续训不会重新开始预热。
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        best_bleu = checkpoint['best_bleu']
        del checkpoint
        print(f'从第 {completed_epoch + 1} 轮继续训练，目标 {args.epochs} 轮。')

    train = make_loader(args.data_dir / 'train.json', english, chinese, options['max_len'], shuffle=True)
    dev = make_loader(args.data_dir / 'dev.json', english, chinese, options['max_len'])
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(completed_epoch + 1, args.epochs + 1):
        stage = f'第 {epoch}/{args.epochs} 轮'
        train_loss, _ = run_epoch(train, model, criterion, device, chinese, scheduler, desc=f'{stage} 训练')
        dev_loss, bleu = run_epoch(dev, model, criterion, device, chinese, desc=f'{stage} 验证')
        print(f'第 {epoch} 轮 | 训练损失: {train_loss:.4f} | 验证损失: {dev_loss:.4f} | BLEU: {bleu:.2f}')
        model_state = {'state_dict': model.state_dict(), 'model_options': options}
        if bleu > best_bleu:
            best_bleu = bleu
            _save_checkpoint(args.checkpoint, model_state)
            print(f'已保存最佳权重: {args.checkpoint}')
        _save_checkpoint(latest, {
            **model_state,
            'epoch': epoch,
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_bleu': best_bleu,
        })


if __name__ == '__main__':
    main()

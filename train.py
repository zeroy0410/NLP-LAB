"""
Transformer训练脚本
支持混合精度训练、梯度累积、学习率调度等
"""

import os
import sys
import argparse
import math
import time
from pathlib import Path
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter

from tqdm import tqdm

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from transformer import Transformer
from transformer.model import LabelSmoothingLoss
from data import (
    SimpleTokenizer, 
    TranslationDataset, 
    collate_fn, 
    get_toy_dataset,
    download_wmt_dataset
)


class WarmupCosineScheduler:
    """
    带Warmup的余弦退火学习率调度器
    
    lr = base_lr * warmup_factor  (during warmup)
    lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + cos(pi * progress))  (after warmup)
    """
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        base_lr: float,
        min_lr: float = 1e-6
    ):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.current_step = 0
    
    def step(self):
        self.current_step += 1
        lr = self._get_lr()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr
    
    def _get_lr(self) -> float:
        if self.current_step < self.warmup_steps:
            # Linear warmup
            return self.base_lr * self.current_step / self.warmup_steps
        else:
            # Cosine annealing
            progress = (self.current_step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            progress = min(progress, 1.0)
            return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))


class TransformerScheduler:
    """
    原始Transformer论文中的学习率调度
    
    lr = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))
    """
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        d_model: int,
        warmup_steps: int = 4000,
        factor: float = 1.0
    ):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.factor = factor
        self.current_step = 0
    
    def step(self):
        self.current_step += 1
        lr = self._get_lr()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr
    
    def _get_lr(self) -> float:
        step = max(self.current_step, 1)
        return self.factor * (self.d_model ** -0.5) * min(step ** -0.5, step * self.warmup_steps ** -1.5)


class Trainer:
    """
    Transformer训练器
    """
    
    def __init__(
        self,
        model: Transformer,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        optimizer: torch.optim.Optimizer,
        scheduler,
        criterion: nn.Module,
        config: Dict[str, Any],
        device: torch.device,
        output_dir: str = 'checkpoints'
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.config = config
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 混合精度训练
        self.use_amp = config.get('use_amp', True) and device.type == 'cuda'
        self.scaler = GradScaler() if self.use_amp else None
        
        # 梯度累积
        self.grad_accum_steps = config.get('grad_accum_steps', 1)
        
        # TensorBoard
        self.writer = SummaryWriter(log_dir=str(self.output_dir / 'logs'))
        
        # 训练状态
        self.global_step = 0
        self.best_val_loss = float('inf')
    
    def train_epoch(self, epoch: int) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        self.optimizer.zero_grad()
        
        for batch_idx, batch in enumerate(pbar):
            src_ids = batch['src_ids'].to(self.device)
            tgt_ids = batch['tgt_ids'].to(self.device)
            
            # Teacher forcing: 输入是target[:-1], 标签是target[1:]
            tgt_input = tgt_ids[:, :-1]
            tgt_label = tgt_ids[:, 1:]
            
            # 前向传播
            with autocast(enabled=self.use_amp):
                logits = self.model(src_ids, tgt_input)
                loss = self.criterion(logits, tgt_label)
                loss = loss / self.grad_accum_steps
            
            # 反向传播
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # 梯度累积
            if (batch_idx + 1) % self.grad_accum_steps == 0:
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                
                # 梯度裁剪
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.get('max_grad_norm', 1.0))
                
                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                
                # 学习率调度
                lr = self.scheduler.step()
                
                self.global_step += 1
                
                # 记录
                self.writer.add_scalar('train/loss', loss.item() * self.grad_accum_steps, self.global_step)
                self.writer.add_scalar('train/lr', lr, self.global_step)
            
            total_loss += loss.item() * self.grad_accum_steps
            num_batches += 1
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f'{loss.item() * self.grad_accum_steps:.4f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.2e}'
            })
        
        return total_loss / num_batches
    
    @torch.no_grad()
    def validate(self) -> float:
        """验证"""
        if self.val_loader is None:
            return 0.0
        
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        for batch in tqdm(self.val_loader, desc='Validating'):
            src_ids = batch['src_ids'].to(self.device)
            tgt_ids = batch['tgt_ids'].to(self.device)
            
            tgt_input = tgt_ids[:, :-1]
            tgt_label = tgt_ids[:, 1:]
            
            with autocast(enabled=self.use_amp):
                logits = self.model(src_ids, tgt_input)
                loss = self.criterion(logits, tgt_label)
            
            total_loss += loss.item()
            num_batches += 1
        
        val_loss = total_loss / num_batches
        self.writer.add_scalar('val/loss', val_loss, self.global_step)
        
        return val_loss
    
    def save_checkpoint(self, epoch: int, val_loss: float, is_best: bool = False):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'config': self.config
        }
        
        # 保存最新检查点
        torch.save(checkpoint, self.output_dir / 'checkpoint_latest.pt')
        
        # 保存最佳检查点
        if is_best:
            torch.save(checkpoint, self.output_dir / 'checkpoint_best.pt')
            print(f"  New best model saved (val_loss: {val_loss:.4f})")
        
        # 定期保存
        if epoch % self.config.get('save_every', 5) == 0:
            torch.save(checkpoint, self.output_dir / f'checkpoint_epoch{epoch}.pt')
    
    def train(self, num_epochs: int):
        """完整训练流程"""
        print(f"Starting training for {num_epochs} epochs")
        print(f"Model parameters: {self.model.count_parameters():,}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"Validation samples: {len(self.val_loader.dataset)}")
        print(f"Device: {self.device}")
        print(f"Mixed precision: {self.use_amp}")
        print()
        
        for epoch in range(1, num_epochs + 1):
            # 训练
            train_loss = self.train_epoch(epoch)
            print(f"Epoch {epoch} - Train loss: {train_loss:.4f}")
            
            # 验证
            val_loss = self.validate()
            if val_loss > 0:
                print(f"Epoch {epoch} - Val loss: {val_loss:.4f}")
            
            # 保存检查点
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            self.save_checkpoint(epoch, val_loss, is_best)
            
            print()
        
        self.writer.close()
        print("Training completed!")


def main():
    parser = argparse.ArgumentParser(description='Train Transformer for Machine Translation')
    
    # 数据参数
    parser.add_argument('--dataset', type=str, default='toy', 
                        choices=['toy', 'opus100', 'news_commentary', 'wmt19', 'local'],
                        help='Dataset to use (toy/opus100/news_commentary/wmt19/local)')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Maximum number of training samples')
    parser.add_argument('--max_src_len', type=int, default=128,
                        help='Maximum source sequence length')
    parser.add_argument('--max_tgt_len', type=int, default=128,
                        help='Maximum target sequence length')
    
    # 模型参数
    parser.add_argument('--d_model', type=int, default=512,
                        help='Model dimension')
    parser.add_argument('--num_heads', type=int, default=8,
                        help='Number of attention heads')
    parser.add_argument('--num_layers', type=int, default=6,
                        help='Number of encoder/decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048,
                        help='Feed-forward dimension')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate')
    parser.add_argument('--use_triton', action='store_true', default=True,
                        help='Use Triton attention')
    parser.add_argument('--no_triton', action='store_false', dest='use_triton',
                        help='Disable Triton attention')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--warmup_steps', type=int, default=4000,
                        help='Warmup steps')
    parser.add_argument('--grad_accum_steps', type=int, default=1,
                        help='Gradient accumulation steps')
    parser.add_argument('--max_grad_norm', type=float, default=1.0,
                        help='Max gradient norm for clipping')
    parser.add_argument('--label_smoothing', type=float, default=0.1,
                        help='Label smoothing factor')
    parser.add_argument('--use_amp', action='store_true', default=True,
                        help='Use mixed precision training')
    parser.add_argument('--no_amp', action='store_false', dest='use_amp',
                        help='Disable mixed precision')
    
    # 其他参数
    parser.add_argument('--output_dir', type=str, default='checkpoints',
                        help='Output directory')
    parser.add_argument('--cache_dir', type=str, default=None,
                        help='Dataset cache directory (default: HF_DATASETS_CACHE or ~/.cache)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='DataLoader workers')
    
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 加载数据
    print("Loading dataset...")
    if args.dataset == 'toy':
        # 中英玩具数据集
        src_texts, tgt_texts = get_toy_dataset('zh-en')
    elif args.dataset == 'local':
        # 从本地文件加载
        from data import load_local_parallel_corpus
        zh_path = 'data/train.zh'
        en_path = 'data/train.en'
        print(f"从本地加载: {zh_path}, {en_path}")
        src_texts, tgt_texts = load_local_parallel_corpus(
            zh_path, en_path, args.max_samples
        )
    else:
        # 下载在线数据集
        from data import download_translation_dataset
        src_texts, tgt_texts = download_translation_dataset(
            args.dataset, args.max_samples, cache_dir=args.cache_dir
        )
    
    # 划分训练集和验证集
    split_idx = int(len(src_texts) * 0.95)
    train_src, val_src = src_texts[:split_idx], src_texts[split_idx:]
    train_tgt, val_tgt = tgt_texts[:split_idx], tgt_texts[split_idx:]
    
    print(f"Train samples: {len(train_src)}")
    print(f"Val samples: {len(val_src)}")
    print(f"Example: '{train_src[0]}' -> '{train_tgt[0]}'")
    
    # 创建tokenizer
    # 中文使用字符级tokenizer，英文使用词级
    print("Building tokenizers...")
    src_tokenizer = SimpleTokenizer(train_src, level='char')  # 中文用字符级
    tgt_tokenizer = SimpleTokenizer(train_tgt, level='word')  # 英文用词级
    print(f"Source vocab size: {src_tokenizer.vocab_size}")
    print(f"Target vocab size: {tgt_tokenizer.vocab_size}")
    
    # 保存tokenizer
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    src_tokenizer.save(str(output_dir / 'src_tokenizer.json'))
    tgt_tokenizer.save(str(output_dir / 'tgt_tokenizer.json'))
    
    # 创建数据集
    train_dataset = TranslationDataset(
        train_src, train_tgt, src_tokenizer, tgt_tokenizer,
        args.max_src_len, args.max_tgt_len
    )
    val_dataset = TranslationDataset(
        val_src, val_tgt, src_tokenizer, tgt_tokenizer,
        args.max_src_len, args.max_tgt_len
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=args.num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=args.num_workers, pin_memory=True
    )
    
    # 创建模型
    print("Creating model...")
    model = Transformer(
        src_vocab_size=src_tokenizer.vocab_size,
        tgt_vocab_size=tgt_tokenizer.vocab_size,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_encoder_layers=args.num_layers,
        num_decoder_layers=args.num_layers,
        d_ff=args.d_ff,
        max_seq_len=max(args.max_src_len, args.max_tgt_len),
        dropout=args.dropout,
        use_triton=args.use_triton and torch.cuda.is_available(),
        pad_idx=src_tokenizer.pad_id
    )
    model = model.to(device)
    print(model)
    
    # 优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.98),
        eps=1e-9,
        weight_decay=0.01
    )
    
    # 学习率调度器
    total_steps = len(train_loader) * args.epochs // args.grad_accum_steps
    scheduler = TransformerScheduler(
        optimizer, args.d_model, args.warmup_steps
    )
    
    # 损失函数
    criterion = LabelSmoothingLoss(
        tgt_tokenizer.vocab_size,
        smoothing=args.label_smoothing,
        pad_idx=tgt_tokenizer.pad_id
    )
    
    # 配置
    config = vars(args)
    
    # 训练器
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        config=config,
        device=device,
        output_dir=args.output_dir
    )
    
    # 开始训练
    trainer.train(args.epochs)


if __name__ == '__main__':
    main()


#!/usr/bin/env python
"""
完整模型训练性能对比
对比使用 Standard Attention vs Triton Flash Attention 的训练效率
"""

import os
import sys
import time
import json
import argparse
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.cuda.amp import autocast, GradScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformer import Transformer
from transformer.model import LabelSmoothingLoss


def get_memory_stats():
    """获取显存统计"""
    torch.cuda.synchronize()
    return {
        'allocated_mb': torch.cuda.memory_allocated() / 1024 / 1024,
        'reserved_mb': torch.cuda.memory_reserved() / 1024 / 1024,
        'peak_mb': torch.cuda.max_memory_allocated() / 1024 / 1024
    }


def create_dummy_data(
    num_samples: int,
    src_vocab_size: int,
    tgt_vocab_size: int,
    src_len: int,
    tgt_len: int
):
    """创建随机数据用于benchmark"""
    src = torch.randint(1, src_vocab_size, (num_samples, src_len))
    tgt = torch.randint(1, tgt_vocab_size, (num_samples, tgt_len))
    return TensorDataset(src, tgt)


def benchmark_training(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_steps: int = 100,
    use_amp: bool = True
) -> dict:
    """
    Benchmark训练性能
    
    Returns:
        dict: 包含时间、显存等指标
    """
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = GradScaler() if use_amp else None
    
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    
    # Warmup
    print("  Warming up...")
    data_iter = iter(dataloader)
    for _ in range(min(10, len(dataloader))):
        try:
            src, tgt = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            src, tgt = next(data_iter)
        
        src, tgt = src.to(device), tgt.to(device)
        tgt_input = tgt[:, :-1]
        tgt_label = tgt[:, 1:]
        
        optimizer.zero_grad()
        with autocast(enabled=use_amp):
            logits = model(src, tgt_input)
            loss = criterion(logits, tgt_label)
        
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
    
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    
    # Benchmark
    print(f"  Running {num_steps} training steps...")
    data_iter = iter(dataloader)
    total_samples = 0
    
    start_time = time.perf_counter()
    
    for step in range(num_steps):
        try:
            src, tgt = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            src, tgt = next(data_iter)
        
        src, tgt = src.to(device), tgt.to(device)
        tgt_input = tgt[:, :-1]
        tgt_label = tgt[:, 1:]
        
        optimizer.zero_grad()
        with autocast(enabled=use_amp):
            logits = model(src, tgt_input)
            loss = criterion(logits, tgt_label)
        
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        
        total_samples += src.size(0)
    
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time
    
    mem_stats = get_memory_stats()
    
    return {
        'total_time_sec': elapsed,
        'time_per_step_ms': elapsed / num_steps * 1000,
        'samples_per_sec': total_samples / elapsed,
        'peak_memory_mb': mem_stats['peak_mb'],
        'num_steps': num_steps,
        'total_samples': total_samples
    }


def benchmark_inference(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_steps: int = 100,
    use_amp: bool = True
) -> dict:
    """Benchmark推理性能"""
    model.eval()
    
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    
    # Warmup
    data_iter = iter(dataloader)
    with torch.no_grad():
        for _ in range(10):
            try:
                src, tgt = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                src, tgt = next(data_iter)
            
            src, tgt = src.to(device), tgt.to(device)
            with autocast(enabled=use_amp):
                _ = model(src, tgt[:, :-1])
    
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    
    # Benchmark
    data_iter = iter(dataloader)
    total_samples = 0
    
    start_time = time.perf_counter()
    
    with torch.no_grad():
        for _ in range(num_steps):
            try:
                src, tgt = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                src, tgt = next(data_iter)
            
            src, tgt = src.to(device), tgt.to(device)
            with autocast(enabled=use_amp):
                _ = model(src, tgt[:, :-1])
            
            total_samples += src.size(0)
    
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time
    
    mem_stats = get_memory_stats()
    
    return {
        'total_time_sec': elapsed,
        'time_per_step_ms': elapsed / num_steps * 1000,
        'samples_per_sec': total_samples / elapsed,
        'peak_memory_mb': mem_stats['peak_mb'],
        'num_steps': num_steps,
        'total_samples': total_samples
    }


def run_experiment(
    d_model: int = 512,
    num_heads: int = 8,
    num_layers: int = 6,
    d_ff: int = 2048,
    src_vocab_size: int = 5000,
    tgt_vocab_size: int = 5000,
    src_len: int = 128,
    tgt_len: int = 128,
    batch_size: int = 32,
    num_steps: int = 100
) -> dict:
    """运行完整实验"""
    
    device = torch.device('cuda')
    
    print(f"\n{'='*70}")
    print(f"Experiment Config:")
    print(f"  Model: d_model={d_model}, heads={num_heads}, layers={num_layers}")
    print(f"  Sequence: src_len={src_len}, tgt_len={tgt_len}")
    print(f"  Batch size: {batch_size}")
    print(f"{'='*70}")
    
    # 创建数据
    dataset = create_dummy_data(
        num_samples=batch_size * (num_steps + 20),
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        src_len=src_len,
        tgt_len=tgt_len
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    results = {
        'config': {
            'd_model': d_model,
            'num_heads': num_heads,
            'num_layers': num_layers,
            'd_ff': d_ff,
            'src_len': src_len,
            'tgt_len': tgt_len,
            'batch_size': batch_size,
            'num_steps': num_steps
        }
    }
    
    # ========== Standard Attention ==========
    print("\n[Standard Attention]")
    try:
        model_std = Transformer(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            d_ff=d_ff,
            use_triton=False  # 使用标准attention
        ).to(device)
        
        criterion = LabelSmoothingLoss(tgt_vocab_size, smoothing=0.1)
        
        print(f"  Model parameters: {model_std.count_parameters():,}")
        
        # Training benchmark
        print("  Training benchmark...")
        train_results = benchmark_training(model_std, dataloader, criterion, device, num_steps)
        print(f"    Time/step: {train_results['time_per_step_ms']:.2f} ms")
        print(f"    Throughput: {train_results['samples_per_sec']:.1f} samples/sec")
        print(f"    Peak Memory: {train_results['peak_memory_mb']:.1f} MB")
        
        # Inference benchmark
        print("  Inference benchmark...")
        infer_results = benchmark_inference(model_std, dataloader, device, num_steps)
        print(f"    Time/step: {infer_results['time_per_step_ms']:.2f} ms")
        print(f"    Throughput: {infer_results['samples_per_sec']:.1f} samples/sec")
        print(f"    Peak Memory: {infer_results['peak_memory_mb']:.1f} MB")
        
        results['standard'] = {
            'training': train_results,
            'inference': infer_results
        }
        
        del model_std
        torch.cuda.empty_cache()
        
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            print(f"  OOM - Cannot run standard attention")
            results['standard'] = {'error': 'OOM'}
        else:
            raise
    
    # ========== Triton Flash Attention ==========
    print("\n[Triton Flash Attention]")
    try:
        model_tri = Transformer(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            d_ff=d_ff,
            use_triton=True  # 使用Triton Flash Attention
        ).to(device)
        
        criterion = LabelSmoothingLoss(tgt_vocab_size, smoothing=0.1)
        
        print(f"  Model parameters: {model_tri.count_parameters():,}")
        
        # Training benchmark
        print("  Training benchmark...")
        train_results = benchmark_training(model_tri, dataloader, criterion, device, num_steps)
        print(f"    Time/step: {train_results['time_per_step_ms']:.2f} ms")
        print(f"    Throughput: {train_results['samples_per_sec']:.1f} samples/sec")
        print(f"    Peak Memory: {train_results['peak_memory_mb']:.1f} MB")
        
        # Inference benchmark
        print("  Inference benchmark...")
        infer_results = benchmark_inference(model_tri, dataloader, device, num_steps)
        print(f"    Time/step: {infer_results['time_per_step_ms']:.2f} ms")
        print(f"    Throughput: {infer_results['samples_per_sec']:.1f} samples/sec")
        print(f"    Peak Memory: {infer_results['peak_memory_mb']:.1f} MB")
        
        results['triton'] = {
            'training': train_results,
            'inference': infer_results
        }
        
        del model_tri
        torch.cuda.empty_cache()
        
    except Exception as e:
        print(f"  Error: {e}")
        results['triton'] = {'error': str(e)}
    
    # ========== 计算对比 ==========
    if 'error' not in results.get('standard', {}) and 'error' not in results.get('triton', {}):
        std = results['standard']
        tri = results['triton']
        
        train_speedup = std['training']['samples_per_sec'] / tri['training']['samples_per_sec']
        train_speedup = 1 / train_speedup if train_speedup < 1 else train_speedup
        train_mem_save = (std['training']['peak_memory_mb'] - tri['training']['peak_memory_mb']) / std['training']['peak_memory_mb'] * 100
        
        infer_speedup = std['inference']['samples_per_sec'] / tri['inference']['samples_per_sec']
        infer_speedup = 1 / infer_speedup if infer_speedup < 1 else infer_speedup
        
        print(f"\n[Comparison]")
        print(f"  Training Speedup:  {tri['training']['samples_per_sec']/std['training']['samples_per_sec']:.2f}x")
        print(f"  Training Memory:   {train_mem_save:.1f}% saved")
        print(f"  Inference Speedup: {tri['inference']['samples_per_sec']/std['inference']['samples_per_sec']:.2f}x")
        
        results['comparison'] = {
            'training_speedup': tri['training']['samples_per_sec'] / std['training']['samples_per_sec'],
            'training_memory_saving_percent': train_mem_save,
            'inference_speedup': tri['inference']['samples_per_sec'] / std['inference']['samples_per_sec']
        }
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Model Training Benchmark')
    parser.add_argument('--output', type=str, default='training_benchmark_results.json')
    parser.add_argument('--num_steps', type=int, default=50)
    args = parser.parse_args()
    
    if not torch.cuda.is_available():
        print("CUDA not available!")
        return
    
    print("="*70)
    print("Model Training Benchmark: Standard vs Triton Flash Attention")
    print("="*70)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    all_results = {
        'metadata': {
            'gpu': torch.cuda.get_device_name(0),
            'gpu_memory_gb': torch.cuda.get_device_properties(0).total_memory / 1024**3,
            'timestamp': datetime.now().isoformat()
        },
        'experiments': []
    }
    
    # 实验配置列表
    experiments = [
        # 小模型，短序列
        {'d_model': 256, 'num_heads': 4, 'num_layers': 3, 'd_ff': 1024,
         'src_len': 64, 'tgt_len': 64, 'batch_size': 64},
        
        # 中等模型
        {'d_model': 512, 'num_heads': 8, 'num_layers': 6, 'd_ff': 2048,
         'src_len': 128, 'tgt_len': 128, 'batch_size': 32},
        
        # 较长序列
        {'d_model': 512, 'num_heads': 8, 'num_layers': 6, 'd_ff': 2048,
         'src_len': 256, 'tgt_len': 256, 'batch_size': 16},
        
        # 长序列 (可能导致标准attention OOM)
        {'d_model': 512, 'num_heads': 8, 'num_layers': 6, 'd_ff': 2048,
         'src_len': 512, 'tgt_len': 512, 'batch_size': 8},
    ]
    
    for exp_config in experiments:
        try:
            result = run_experiment(
                num_steps=args.num_steps,
                **exp_config
            )
            all_results['experiments'].append(result)
        except Exception as e:
            print(f"Error in experiment: {e}")
            all_results['experiments'].append({
                'config': exp_config,
                'error': str(e)
            })
        
        torch.cuda.empty_cache()
    
    # 打印汇总
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"\n{'Config':<40} {'Std Train':<15} {'Tri Train':<15} {'Speedup':<10}")
    print("-"*80)
    
    for exp in all_results['experiments']:
        cfg = exp.get('config', {})
        config_str = f"d={cfg.get('d_model')},h={cfg.get('num_heads')},seq={cfg.get('src_len')},bs={cfg.get('batch_size')}"
        
        std = exp.get('standard', {})
        tri = exp.get('triton', {})
        comp = exp.get('comparison', {})
        
        std_train = f"{std.get('training', {}).get('samples_per_sec', 0):.1f}/s" if 'error' not in std else "OOM"
        tri_train = f"{tri.get('training', {}).get('samples_per_sec', 0):.1f}/s" if 'error' not in tri else "Error"
        speedup = f"{comp.get('training_speedup', 0):.2f}x" if comp else "N/A"
        
        print(f"{config_str:<40} {std_train:<15} {tri_train:<15} {speedup:<10}")
    
    # 保存结果
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(results_dir, exist_ok=True)
    output_path = os.path.join(results_dir, args.output)
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {output_path}")


if __name__ == '__main__':
    main()


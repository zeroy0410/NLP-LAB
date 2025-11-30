#!/usr/bin/env python
"""
Attention性能对比实验
对比 Standard Attention vs Triton Flash Attention

指标:
1. 前向传播时间
2. 反向传播时间  
3. 显存占用
4. 训练吞吐量 (samples/sec)
5. 推理吞吐量 (samples/sec)
"""

import os
import sys
import time
import json
import argparse
from datetime import datetime
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformer.triton_attention import triton_flash_attention, standard_attention


def get_gpu_memory_mb():
    """获取当前GPU显存使用量 (MB)"""
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated() / 1024 / 1024


def get_gpu_memory_peak_mb():
    """获取GPU显存峰值 (MB)"""
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 1024 / 1024


def reset_memory_stats():
    """重置显存统计"""
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()


def benchmark_attention_forward(
    attention_fn,
    q: torch.Tensor,
    k: torch.Tensor, 
    v: torch.Tensor,
    causal: bool,
    num_warmup: int = 10,
    num_runs: int = 100
) -> Tuple[float, float]:
    """
    测试attention前向传播性能
    
    Returns:
        (平均时间ms, 显存峰值MB)
    """
    reset_memory_stats()
    
    # Warmup
    for _ in range(num_warmup):
        _ = attention_fn(q, k, v, causal=causal)
    torch.cuda.synchronize()
    
    # 记录显存
    reset_memory_stats()
    _ = attention_fn(q, k, v, causal=causal)
    peak_memory = get_gpu_memory_peak_mb()
    
    # Benchmark
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(num_runs):
        _ = attention_fn(q, k, v, causal=causal)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / num_runs * 1000  # ms
    
    return elapsed, peak_memory


def benchmark_attention_backward(
    attention_fn,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
    num_warmup: int = 5,
    num_runs: int = 50
) -> Tuple[float, float]:
    """
    测试attention反向传播性能
    """
    reset_memory_stats()
    
    # Warmup
    for _ in range(num_warmup):
        q_tmp = q.clone().requires_grad_(True)
        k_tmp = k.clone().requires_grad_(True)
        v_tmp = v.clone().requires_grad_(True)
        out = attention_fn(q_tmp, k_tmp, v_tmp, causal=causal)
        loss = out.sum()
        loss.backward()
    torch.cuda.synchronize()
    
    # 记录显存
    reset_memory_stats()
    q_tmp = q.clone().requires_grad_(True)
    k_tmp = k.clone().requires_grad_(True)
    v_tmp = v.clone().requires_grad_(True)
    out = attention_fn(q_tmp, k_tmp, v_tmp, causal=causal)
    loss = out.sum()
    loss.backward()
    torch.cuda.synchronize()
    peak_memory = get_gpu_memory_peak_mb()
    
    # Benchmark
    times = []
    for _ in range(num_runs):
        q_tmp = q.clone().requires_grad_(True)
        k_tmp = k.clone().requires_grad_(True)
        v_tmp = v.clone().requires_grad_(True)
        
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        out = attention_fn(q_tmp, k_tmp, v_tmp, causal=causal)
        loss = out.sum()
        loss.backward()
        
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    
    return sum(times) / len(times), peak_memory


def run_single_config(
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool,
    dtype: torch.dtype
) -> Dict:
    """运行单个配置的benchmark"""
    
    print(f"\n{'='*60}")
    print(f"Config: batch={batch_size}, heads={num_heads}, seq_len={seq_len}, head_dim={head_dim}")
    print(f"Causal: {causal}, dtype: {dtype}")
    print('='*60)
    
    # 创建输入
    q = torch.randn(batch_size, num_heads, seq_len, head_dim, device='cuda', dtype=dtype)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim, device='cuda', dtype=dtype)
    v = torch.randn(batch_size, num_heads, seq_len, head_dim, device='cuda', dtype=dtype)
    
    results = {
        'config': {
            'batch_size': batch_size,
            'num_heads': num_heads,
            'seq_len': seq_len,
            'head_dim': head_dim,
            'causal': causal,
            'dtype': str(dtype)
        }
    }
    
    # ========== Standard Attention ==========
    print("\n[Standard Attention]")
    try:
        # 检查是否会OOM
        reset_memory_stats()
        test_out = standard_attention(q, k, v, causal=causal)
        del test_out
        torch.cuda.empty_cache()
        
        # Forward
        fwd_time, fwd_mem = benchmark_attention_forward(
            standard_attention, q, k, v, causal, num_warmup=5, num_runs=50
        )
        print(f"  Forward:  {fwd_time:.3f} ms, Peak Memory: {fwd_mem:.1f} MB")
        
        # Backward (需要float32)
        q_f32 = q.float()
        k_f32 = k.float()
        v_f32 = v.float()
        bwd_time, bwd_mem = benchmark_attention_backward(
            standard_attention, q_f32, k_f32, v_f32, causal, num_warmup=3, num_runs=20
        )
        print(f"  Backward: {bwd_time:.3f} ms, Peak Memory: {bwd_mem:.1f} MB")
        
        results['standard'] = {
            'forward_ms': fwd_time,
            'forward_memory_mb': fwd_mem,
            'backward_ms': bwd_time,
            'backward_memory_mb': bwd_mem,
            'total_ms': fwd_time + bwd_time
        }
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            print(f"  OOM - Standard attention cannot handle this config")
            results['standard'] = {'error': 'OOM'}
        else:
            raise
    
    torch.cuda.empty_cache()
    
    # ========== Triton Flash Attention ==========
    print("\n[Triton Flash Attention]")
    try:
        # Forward
        fwd_time, fwd_mem = benchmark_attention_forward(
            triton_flash_attention, q, k, v, causal, num_warmup=10, num_runs=100
        )
        print(f"  Forward:  {fwd_time:.3f} ms, Peak Memory: {fwd_mem:.1f} MB")
        
        # Backward
        bwd_time, bwd_mem = benchmark_attention_backward(
            triton_flash_attention, q.float(), k.float(), v.float(), causal, num_warmup=5, num_runs=30
        )
        print(f"  Backward: {bwd_time:.3f} ms, Peak Memory: {bwd_mem:.1f} MB")
        
        results['triton'] = {
            'forward_ms': fwd_time,
            'forward_memory_mb': fwd_mem,
            'backward_ms': bwd_time,
            'backward_memory_mb': bwd_mem,
            'total_ms': fwd_time + bwd_time
        }
    except Exception as e:
        print(f"  Error: {e}")
        results['triton'] = {'error': str(e)}
    
    # ========== 计算加速比 ==========
    if 'error' not in results.get('standard', {}) and 'error' not in results.get('triton', {}):
        std = results['standard']
        tri = results['triton']
        
        fwd_speedup = std['forward_ms'] / tri['forward_ms']
        bwd_speedup = std['backward_ms'] / tri['backward_ms']
        mem_saving = (std['backward_memory_mb'] - tri['backward_memory_mb']) / std['backward_memory_mb'] * 100
        
        print(f"\n[Comparison]")
        print(f"  Forward Speedup:  {fwd_speedup:.2f}x")
        print(f"  Backward Speedup: {bwd_speedup:.2f}x")
        print(f"  Memory Saving:    {mem_saving:.1f}%")
        
        results['comparison'] = {
            'forward_speedup': fwd_speedup,
            'backward_speedup': bwd_speedup,
            'memory_saving_percent': mem_saving
        }
    
    return results


def run_full_benchmark():
    """运行完整benchmark"""
    
    print("="*60)
    print("Attention Benchmark: Standard vs Triton Flash Attention")
    print("="*60)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"PyTorch: {torch.__version__}")
    print(f"BF16 Support: {torch.cuda.is_bf16_supported()}")
    
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    
    # 测试配置 (确保标准attention也能跑)
    configs = [
        # (batch, heads, seq_len, head_dim)
        # 小规模 - 基准测试
        (8, 8, 128, 64),
        (8, 8, 256, 64),
        (8, 8, 512, 64),
        
        # 中等规模
        (4, 8, 1024, 64),
        (2, 8, 2048, 64),
        
        # 长序列 (可能导致标准attention OOM)
        (1, 8, 4096, 64),
        (1, 8, 8192, 64),
        
        # 不同head_dim
        (8, 8, 512, 32),
        (8, 8, 512, 128),
        
        # 更多heads
        (4, 16, 512, 64),
        (4, 32, 256, 64),
    ]
    
    all_results = {
        'metadata': {
            'gpu': torch.cuda.get_device_name(0),
            'cuda_version': torch.version.cuda,
            'pytorch_version': torch.__version__,
            'dtype': str(dtype),
            'timestamp': datetime.now().isoformat()
        },
        'results': []
    }
    
    for batch, heads, seq_len, head_dim in configs:
        try:
            result = run_single_config(
                batch_size=batch,
                num_heads=heads,
                seq_len=seq_len,
                head_dim=head_dim,
                causal=True,  # 使用causal attention
                dtype=dtype
            )
            all_results['results'].append(result)
        except Exception as e:
            print(f"Error in config ({batch}, {heads}, {seq_len}, {head_dim}): {e}")
            all_results['results'].append({
                'config': {'batch': batch, 'heads': heads, 'seq_len': seq_len, 'head_dim': head_dim},
                'error': str(e)
            })
        
        torch.cuda.empty_cache()
    
    return all_results


def print_summary(results: Dict):
    """打印结果摘要"""
    print("\n" + "="*80)
    print("BENCHMARK SUMMARY")
    print("="*80)
    
    print(f"\n{'Config':<35} {'Std Fwd':<12} {'Tri Fwd':<12} {'Speedup':<10} {'Mem Save':<10}")
    print("-"*80)
    
    for r in results['results']:
        if 'error' in r:
            continue
            
        cfg = r['config']
        config_str = f"({cfg['batch_size']},{cfg['num_heads']},{cfg['seq_len']},{cfg['head_dim']})"
        
        std = r.get('standard', {})
        tri = r.get('triton', {})
        comp = r.get('comparison', {})
        
        std_fwd = f"{std.get('forward_ms', 0):.2f}ms" if 'error' not in std else "OOM"
        tri_fwd = f"{tri.get('forward_ms', 0):.2f}ms" if 'error' not in tri else "Error"
        speedup = f"{comp.get('forward_speedup', 0):.2f}x" if comp else "N/A"
        mem_save = f"{comp.get('memory_saving_percent', 0):.1f}%" if comp else "N/A"
        
        print(f"{config_str:<35} {std_fwd:<12} {tri_fwd:<12} {speedup:<10} {mem_save:<10}")


def main():
    parser = argparse.ArgumentParser(description='Attention Benchmark')
    parser.add_argument('--output', type=str, default='benchmark_results.json',
                        help='Output file for results')
    args = parser.parse_args()
    
    if not torch.cuda.is_available():
        print("CUDA not available!")
        return
    
    results = run_full_benchmark()
    print_summary(results)
    
    # 保存结果
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(results_dir, exist_ok=True)
    output_path = os.path.join(results_dir, args.output)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")


if __name__ == '__main__':
    main()


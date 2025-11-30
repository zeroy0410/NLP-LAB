#!/usr/bin/env python
"""
可视化Benchmark结果
从 JSON 文件读取数据
"""

import matplotlib.pyplot as plt
import numpy as np
import os
import json

# 设置字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_attention_benchmark(json_path):
    """从JSON文件加载attention benchmark数据"""
    with open(json_path, 'r') as f:
        raw_data = json.load(f)
    
    data = {
        'seq_len': [],
        'std_forward_ms': [],
        'tri_forward_ms': [],
        'std_backward_ms': [],
        'tri_backward_ms': [],
        'std_memory_mb': [],
        'tri_memory_mb': [],
    }
    
    seen_seq_lens = set()
    
    # 只提取 head_dim=64, num_heads=8 的结果用于主图（保证唯一序列长度）
    for result in raw_data['results']:
        cfg = result['config']
        if cfg.get('head_dim') != 64 or cfg.get('num_heads') != 8:
            continue
        if 'error' in result.get('standard', {}) or 'error' in result.get('triton', {}):
            continue
        if cfg['seq_len'] in seen_seq_lens:
            continue
        
        seen_seq_lens.add(cfg['seq_len'])
        data['seq_len'].append(cfg['seq_len'])
        data['std_forward_ms'].append(result['standard']['forward_ms'])
        data['tri_forward_ms'].append(result['triton']['forward_ms'])
        data['std_backward_ms'].append(result['standard']['backward_ms'])
        data['tri_backward_ms'].append(result['triton']['backward_ms'])
        data['std_memory_mb'].append(result['standard']['backward_memory_mb'])
        data['tri_memory_mb'].append(result['triton']['backward_memory_mb'])
    
    # 按序列长度排序
    sorted_indices = np.argsort(data['seq_len'])
    for key in data:
        data[key] = [data[key][i] for i in sorted_indices]
    
    return data, raw_data['metadata']


def load_training_benchmark(json_path):
    """从JSON文件加载training benchmark数据"""
    with open(json_path, 'r') as f:
        raw_data = json.load(f)
    
    data = {
        'configs': [],
        'std_throughput': [],
        'tri_throughput': [],
        'std_memory': [],
        'tri_memory': [],
        'speedup': [],
    }
    
    for exp in raw_data['experiments']:
        if 'error' in exp.get('standard', {}) or 'error' in exp.get('triton', {}):
            continue
        
        cfg = exp['config']
        config_str = f"d={cfg['d_model']},h={cfg['num_heads']}\nseq={cfg['src_len']},bs={cfg['batch_size']}"
        
        data['configs'].append(config_str)
        data['std_throughput'].append(exp['standard']['training']['samples_per_sec'])
        data['tri_throughput'].append(exp['triton']['training']['samples_per_sec'])
        data['std_memory'].append(exp['standard']['training']['peak_memory_mb'])
        data['tri_memory'].append(exp['triton']['training']['peak_memory_mb'])
        data['speedup'].append(exp.get('comparison', {}).get('training_speedup', 1.0))
    
    return data, raw_data['metadata']


def create_attention_visualization(data, metadata, output_dir):
    """创建Attention算子对比图"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Standard Attention vs Triton Flash Attention\n{metadata["gpu"]} | {metadata["dtype"]}', 
                 fontsize=14, fontweight='bold')
    
    seq_lens = data['seq_len']
    x = np.arange(len(seq_lens))
    width = 0.35
    
    # 1. Forward Time
    ax1 = axes[0, 0]
    ax1.bar(x - width/2, data['std_forward_ms'], width, label='Standard', color='#ff6b6b', alpha=0.8)
    ax1.bar(x + width/2, data['tri_forward_ms'], width, label='Triton Flash', color='#4ecdc4', alpha=0.8)
    ax1.set_ylabel('Time (ms)')
    ax1.set_xlabel('Sequence Length')
    ax1.set_title('Forward Pass Time')
    ax1.set_xticks(x)
    ax1.set_xticklabels(seq_lens)
    ax1.legend()
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)
    
    # 2. Backward Time
    ax2 = axes[0, 1]
    ax2.bar(x - width/2, data['std_backward_ms'], width, label='Standard', color='#ff6b6b', alpha=0.8)
    ax2.bar(x + width/2, data['tri_backward_ms'], width, label='Triton Flash', color='#4ecdc4', alpha=0.8)
    ax2.set_ylabel('Time (ms)')
    ax2.set_xlabel('Sequence Length')
    ax2.set_title('Backward Pass Time')
    ax2.set_xticks(x)
    ax2.set_xticklabels(seq_lens)
    ax2.legend()
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3)
    
    # 3. Memory Usage
    ax3 = axes[1, 0]
    ax3.bar(x - width/2, np.array(data['std_memory_mb'])/1024, width, label='Standard', color='#ff6b6b', alpha=0.8)
    ax3.bar(x + width/2, np.array(data['tri_memory_mb'])/1024, width, label='Triton Flash', color='#4ecdc4', alpha=0.8)
    ax3.set_ylabel('Memory (GB)')
    ax3.set_xlabel('Sequence Length')
    ax3.set_title('Peak Memory Usage (Backward)')
    ax3.set_xticks(x)
    ax3.set_xticklabels(seq_lens)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Speedup & Memory Saving
    ax4 = axes[1, 1]
    speedup = [s/t for s, t in zip(data['std_forward_ms'], data['tri_forward_ms'])]
    memory_saving = [(s-t)/s*100 for s, t in zip(data['std_memory_mb'], data['tri_memory_mb'])]
    
    ax4_twin = ax4.twinx()
    line1, = ax4.plot(seq_lens, speedup, 'o-', color='#e74c3c', linewidth=2, markersize=8, label='Speedup')
    line2, = ax4_twin.plot(seq_lens, memory_saving, 's--', color='#3498db', linewidth=2, markersize=8, label='Memory Saving')
    
    ax4.set_xlabel('Sequence Length')
    ax4.set_ylabel('Speedup (x)', color='#e74c3c')
    ax4_twin.set_ylabel('Memory Saving (%)', color='#3498db')
    ax4.set_title('Speedup & Memory Saving vs Sequence Length')
    ax4.set_xscale('log', base=2)
    ax4.tick_params(axis='y', labelcolor='#e74c3c')
    ax4_twin.tick_params(axis='y', labelcolor='#3498db')
    ax4.grid(True, alpha=0.3)
    
    # 合并图例
    lines = [line1, line2]
    labels = [l.get_label() for l in lines]
    ax4.legend(lines, labels, loc='upper left')
    
    # 添加关键数据标注
    if speedup:
        ax4.annotate(f'{speedup[-1]:.1f}x', xy=(seq_lens[-1], speedup[-1]), 
                     xytext=(5, 5), textcoords='offset points', fontsize=10, color='#e74c3c')
    if memory_saving:
        ax4_twin.annotate(f'{memory_saving[-1]:.1f}%', xy=(seq_lens[-1], memory_saving[-1]),
                          xytext=(5, -15), textcoords='offset points', fontsize=10, color='#3498db')
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'attention_benchmark.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Attention visualization saved to: {output_path}")
    plt.close()


def create_training_visualization(data, metadata, output_dir):
    """创建模型训练对比图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Model Training Benchmark\n{metadata["gpu"]} | {metadata["gpu_memory_gb"]:.1f} GB', 
                 fontsize=14, fontweight='bold')
    
    x = np.arange(len(data['configs']))
    width = 0.35
    
    # 1. Throughput
    ax1 = axes[0]
    ax1.bar(x - width/2, data['std_throughput'], width, label='Standard', color='#ff6b6b', alpha=0.8)
    ax1.bar(x + width/2, data['tri_throughput'], width, label='Triton Flash', color='#4ecdc4', alpha=0.8)
    ax1.set_ylabel('Throughput (samples/sec)')
    ax1.set_xlabel('Configuration')
    ax1.set_title('Training Throughput')
    ax1.set_xticks(x)
    ax1.set_xticklabels(data['configs'], fontsize=8)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 2. Memory
    ax2 = axes[1]
    ax2.bar(x - width/2, np.array(data['std_memory'])/1024, width, label='Standard', color='#ff6b6b', alpha=0.8)
    ax2.bar(x + width/2, np.array(data['tri_memory'])/1024, width, label='Triton Flash', color='#4ecdc4', alpha=0.8)
    ax2.set_ylabel('Peak Memory (GB)')
    ax2.set_xlabel('Configuration')
    ax2.set_title('Training Peak Memory')
    ax2.set_xticks(x)
    ax2.set_xticklabels(data['configs'], fontsize=8)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'training_benchmark.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Training visualization saved to: {output_path}")
    plt.close()


def print_attention_summary(data, metadata):
    """打印Attention benchmark摘要"""
    print(f"\n## Attention Benchmark Summary")
    print(f"GPU: {metadata['gpu']} | CUDA: {metadata.get('cuda_version', 'N/A')} | dtype: {metadata['dtype']}\n")
    print("| Seq Len | Std Fwd | Tri Fwd | Speedup | Std Mem | Tri Mem | Mem Save |")
    print("|---------|---------|---------|---------|---------|---------|----------|")
    
    for i, seq_len in enumerate(data['seq_len']):
        std_fwd = data['std_forward_ms'][i]
        tri_fwd = data['tri_forward_ms'][i]
        speedup = std_fwd / tri_fwd
        std_mem = data['std_memory_mb'][i]
        tri_mem = data['tri_memory_mb'][i]
        mem_save = (std_mem - tri_mem) / std_mem * 100
        
        print(f"| {seq_len:>7} | {std_fwd:>6.2f}ms | {tri_fwd:>6.2f}ms | {speedup:>6.2f}x | {std_mem:>6.1f}MB | {tri_mem:>6.1f}MB | {mem_save:>7.1f}% |")


def print_training_summary(data, metadata):
    """打印Training benchmark摘要"""
    print(f"\n## Training Benchmark Summary")
    print(f"GPU: {metadata['gpu']} | Memory: {metadata['gpu_memory_gb']:.1f} GB\n")
    print("| Config | Std Throughput | Tri Throughput | Speedup |")
    print("|--------|----------------|----------------|---------|")
    
    for i, cfg in enumerate(data['configs']):
        cfg_short = cfg.replace('\n', ', ')
        std_tp = data['std_throughput'][i]
        tri_tp = data['tri_throughput'][i]
        speedup = tri_tp / std_tp
        
        print(f"| {cfg_short:<20} | {std_tp:>12.1f}/s | {tri_tp:>12.1f}/s | {speedup:>6.2f}x |")


def main():
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    
    # 加载 attention benchmark
    attention_json = os.path.join(results_dir, 'attention_benchmark.json')
    if os.path.exists(attention_json):
        attn_data, attn_meta = load_attention_benchmark(attention_json)
        print_attention_summary(attn_data, attn_meta)
        try:
            create_attention_visualization(attn_data, attn_meta, results_dir)
        except Exception as e:
            print(f"Attention visualization failed: {e}")
    else:
        print(f"Warning: {attention_json} not found")
    
    # 加载 training benchmark
    training_json = os.path.join(results_dir, 'training_benchmark.json')
    if os.path.exists(training_json):
        train_data, train_meta = load_training_benchmark(training_json)
        print_training_summary(train_data, train_meta)
        try:
            create_training_visualization(train_data, train_meta, results_dir)
        except Exception as e:
            print(f"Training visualization failed: {e}")
    else:
        print(f"Warning: {training_json} not found")
    
    print("\n### Key Findings\n")
    print("1. **Long sequences benefit most**: Flash Attention shows increasing speedup with longer sequences")
    print("2. **Memory efficiency**: Flash Attention memory usage stays nearly constant (O(N) vs O(N²))")
    print("3. **Full model impact**: Limited speedup in full model due to FFN/Embedding overhead")


if __name__ == '__main__':
    main()

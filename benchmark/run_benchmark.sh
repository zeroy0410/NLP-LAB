#!/bin/bash
# 运行完整的性能对比实验

cd /root/NLP-LAB

echo "============================================================"
echo "  Attention Performance Benchmark"
echo "  Standard Attention vs Triton Flash Attention"
echo "============================================================"
echo ""
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Date: $(date)"
echo ""

# 创建结果目录
mkdir -p benchmark/results

# 1. 运行算子级别benchmark
echo ""
echo ">>> Part 1: Attention Operator Benchmark"
echo "============================================================"
python benchmark/attention_benchmark.py --output attention_benchmark.json

# 2. 运行模型训练benchmark
echo ""
echo ">>> Part 2: Model Training Benchmark"  
echo "============================================================"
python benchmark/training_benchmark.py --output training_benchmark.json --num_steps 50

echo ""
echo "============================================================"
echo "  Benchmark Complete!"
echo "  Results saved to: benchmark/results/"
echo "============================================================"


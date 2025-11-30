#!/bin/bash
# 中英翻译 - News Commentary 数据集 (190K条真实新闻数据)
# 模型和检查点保存到数据盘

echo "=== 中英翻译训练 (News Commentary) ==="
echo "数据量: ~190K 条真实新闻语料"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo ""

cd /root/NLP-LAB

python train.py \
    --dataset local \
    --max_src_len 128 \
    --max_tgt_len 128 \
    --d_model 512 \
    --num_heads 8 \
    --num_layers 6 \
    --d_ff 2048 \
    --dropout 0.1 \
    --epochs 30 \
    --batch_size 64 \
    --lr 1e-4 \
    --warmup_steps 4000 \
    --grad_accum_steps 2 \
    --label_smoothing 0.1 \
    --use_amp \
    --use_triton \
    --output_dir /root/autodl-tmp/checkpoints/zh_en_news \
    --num_workers 8


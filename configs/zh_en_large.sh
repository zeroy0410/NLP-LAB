#!/bin/bash
# 中英翻译 - 大规模数据集训练
# 数据缓存在数据盘 /root/autodl-tmp

# 设置缓存目录到数据盘
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_DATASETS_CACHE=/root/autodl-tmp/datasets
export TRANSFORMERS_CACHE=/root/autodl-tmp/hf_cache

# 设置HuggingFace镜像（如果直连有问题）
# export HF_ENDPOINT=https://hf-mirror.com

echo "=== 中英翻译大规模训练 ==="
echo "数据缓存目录: /root/autodl-tmp"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo ""

python train.py \
    --dataset opus100 \
    --max_samples 500000 \
    --max_src_len 128 \
    --max_tgt_len 128 \
    --d_model 512 \
    --num_heads 8 \
    --num_layers 6 \
    --d_ff 2048 \
    --dropout 0.1 \
    --epochs 20 \
    --batch_size 128 \
    --lr 1e-4 \
    --warmup_steps 4000 \
    --grad_accum_steps 1 \
    --label_smoothing 0.1 \
    --use_amp \
    --use_triton \
    --output_dir /root/autodl-tmp/checkpoints/zh_en_large \
    --num_workers 8


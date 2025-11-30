#!/bin/bash
# RTX 4090 快速测试配置 (Toy Dataset)
# 用于验证模型和训练流程

python train.py \
    --dataset toy \
    --max_src_len 64 \
    --max_tgt_len 64 \
    --d_model 256 \
    --num_heads 4 \
    --num_layers 3 \
    --d_ff 1024 \
    --dropout 0.1 \
    --epochs 20 \
    --batch_size 64 \
    --lr 3e-4 \
    --warmup_steps 500 \
    --label_smoothing 0.1 \
    --use_amp \
    --use_triton \
    --output_dir checkpoints/toy_rtx4090 \
    --num_workers 4

